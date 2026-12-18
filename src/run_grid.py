"""Runs a whole stage of the study. Re-running it skips finished runs and resumes unfinished ones.

  python src\run_grid.py --stage main          # 4 backbones x 5 variants x 5 folds = 100 runs
  python src\run_grid.py --stage smoke         # tiny end-to-end check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import PREP, RESULTS, RUNS  # noqa: E402
from models import BACKBONES, VARIANTS  # noqa: E402
from train import Cfg, run  # noqa: E402

LOG = RESULTS / "train.log"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def configs(stage: str) -> list[Cfg]:
    if stage == "main":
        # fold-major so complete fold-0 results across the grid arrive first
        return [Cfg(b, v, f) for f in range(5) for b in BACKBONES if b != "resnet50tv" for v in VARIANTS]
    if stage == "curves":
        # learning curves on fold 0: V0 vs the best LBP variant (set BEST_VARIANT), 3 seeds each
        import os
        best = os.environ["BEST_VARIANT"]
        return [Cfg(b, v, 0, seed=s, frac=p, stage="curves")
                for p in (0.1, 0.25, 0.5, 1.0) for b in ("resnet50", "effb0", "convnext_t") for v in ("V0", best)
                for s in range(3)]
    if stage in ("review", "review_smoke"):
        # follow-up experiments, in priority order:
        #  1. capacity control V4S (shuffled histograms) on the main folds
        #  2. ResNet-50 with torchvision-recipe weights, V0 and V4
        #  3. leaky protocols (image-level split; oversampling before an image-level split)
        #  4. a second lesion-grouped CV repeat for V0 and V4 (equivalence tests)
        bbs = ("resnet50", "effb0", "convnext_t", "thesiscnn")
        c = [Cfg(b, "V4S", f, stage="review") for f in range(5) for b in bbs]
        c += [Cfg("resnet50tv", v, f, stage="review") for f in range(5) for v in ("V0", "V4")]
        for prot in ("image", "image_os", "rep1"):
            c += [Cfg(b, v, f, stage="review", protocol=prot) for f in range(5) for b in bbs for v in ("V0", "V4")]
        if stage == "review_smoke":
            seen, out = set(), []
            for x in c:
                key = (x.variant, x.protocol, x.backbone == "resnet50tv")
                if key not in seen:
                    seen.add(key)
                    out.append(Cfg(x.backbone, x.variant, 0, epochs=1, warmup=1, max_steps=10,
                                   stage="review_smoke", protocol=x.protocol))
            return out
        return c
    if stage == "smoke":
        return [Cfg(b, v, 0, epochs=2, warmup=1, max_steps=15, stage="smoke")
                for b in BACKBONES for v in VARIANTS]
    raise SystemExit(f"unknown stage {stage}")


def write_ledger() -> pd.DataFrame:
    rows = []
    for mf in RUNS.glob("*/*/metrics.json"):
        if not (mf.parent / "DONE").exists():
            continue
        m = json.loads(mf.read_text())
        r = {**{k: m["cfg"].get(k, "grouped") for k in ("stage", "backbone", "variant", "fold", "seed", "frac",
                                                         "protocol")},
             "best_epoch": m["best_epoch"], "val_bacc": m["val_bacc"], "n_train": m["n_train"]}
        for split in ("cv", "test2018", "bcn"):
            for k in ("bacc", "macro_f1", "macro_auc", "acc", "mel_auc", "bin_auc", "ece"):
                r[f"{split}_{k}"] = m[split].get(k)
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["stage", "protocol", "backbone", "variant", "frac", "fold", "seed"])
        tmp = RESULTS / "ledger.csv.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(RESULTS / "ledger.csv")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    ap.add_argument("--only", default="", help="substring filter on run id")
    a = ap.parse_args()
    cfgs = [c for c in configs(a.stage) if a.only in c.run_id]
    todo = [c for c in cfgs if not (RUNS / c.run_id / "DONE").exists()]
    log(f"stage {a.stage}: {len(cfgs) - len(todo)}/{len(cfgs)} runs already done, {len(todo)} to go")
    failed, pending = 0, {}
    for i, c in enumerate(todo, 1):
        # finish evaluation of earlier runs once the external data has become ready
        if pending and (PREP / "bcn.ready").exists():
            for rid, p in sorted(pending.items()):
                if run(p, log=log) is not None:
                    pending.pop(rid)
        log(f"--- run {i}/{len(todo)}: {c.run_id}")
        try:
            if run(c, log=log) is None:
                pending[c.run_id] = c
        except Exception:
            failed += 1
            log(f"[{c.run_id}] FAILED\n{traceback.format_exc()}")
            import torch
            torch.cuda.empty_cache()
        write_ledger()
    log(f"stage {a.stage} finished: {failed} failed, {len(pending)} waiting for external data")
    if failed:
        return 1
    return 3 if pending else 0


if __name__ == "__main__":
    sys.exit(main())
