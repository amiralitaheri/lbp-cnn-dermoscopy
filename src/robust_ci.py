"""Confidence intervals for the V4 - V0 robustness differences.

Saves the 5-fold ensemble probabilities of V0 and V4 for every corruption (once, resumable), then a
paired bootstrap over test images of drop(V4) - drop(V0) per corruption type (averaged over the three
severities) and overall.   python src\\robust_ci.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")
from common import PREP, RESULTS, RUNS  # noqa: E402
from models import Net  # noqa: E402
from robustness import CORRUPTIONS, OUT  # noqa: E402
from train import predict  # noqa: E402

PROB = RESULTS / "review" / "robust_probs"
BBS = ["resnet50", "effb0", "convnext_t", "thesiscnn"]
CONDS = ["clean"] + [f"{k}{i}" for k, v in CORRUPTIONS.items() for i in range(1, len(v) + 1)]
N_BOOT = 2000


def save_probs():
    PROB.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PREP / "test2018.csv")
    keep = np.where(~df.is_dup.values)[0]
    dev = torch.device("cuda")
    for b in BBS:
        for v in ("V0", "V4"):
            f = PROB / f"{b}_{v}.npz"
            if f.exists():
                continue
            probs = {c: [] for c in CONDS}
            for k in range(5):
                r = RUNS / "main" / f"{b}_{v}_f{k}_s0"
                m = Net(b, v, 7, pretrained=False).to(dev).to(memory_format=torch.channels_last)
                m.load_state_dict(torch.load(r / "best.pt", map_location=dev, weights_only=True))
                for c in CONDS:
                    rgb, lbp = ((np.load(PREP / "test2018_rgb.npy", mmap_mode="r"), np.load(PREP / "test2018_lbp.npy", mmap_mode="r"))
                                if c == "clean" else
                                (np.load(OUT / f"{c}_rgb.npy", mmap_mode="r"), np.load(OUT / f"{c}_lbp.npy", mmap_mode="r")))
                    probs[c].append(predict(m, v, np.asarray(rgb), np.asarray(lbp), keep, dev))
            tmp = PROB / f"{b}_{v}.tmp.npz"
            np.savez_compressed(tmp, y=df.y.values[keep], **{c: np.mean(p, 0) for c, p in probs.items()})
            tmp.replace(f)
            print("saved", b, v, flush=True)


def bacc_idx(y, p, idx):
    return balanced_accuracy_score(y[idx], p[idx].argmax(1))


def bootstrap():
    rng = np.random.default_rng(0)
    rows = []
    for b in BBS:
        z0, z4 = np.load(PROB / f"{b}_V0.npz"), np.load(PROB / f"{b}_V4.npz")
        y = z0["y"]; n = len(y)
        boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        kinds = list(CORRUPTIONS) + ["all"]
        stats = {k: [] for k in kinds}
        point = {}
        for idx in [np.arange(n)] + boots:
            drop = {}
            for v, z in (("V0", z0), ("V4", z4)):
                clean = bacc_idx(y, z["clean"], idx)
                drop[v] = {c: clean - bacc_idx(y, z[c], idx) for c in CONDS[1:]}
            res = {}
            for k in CORRUPTIONS:
                cs = [c for c in CONDS[1:] if c.startswith(k)]
                res[k] = np.mean([drop["V4"][c] - drop["V0"][c] for c in cs])
            res["all"] = np.mean([drop["V4"][c] - drop["V0"][c] for c in CONDS[1:]])
            if not point:
                point = res
            else:
                for k in kinds:
                    stats[k].append(res[k])
        for k in kinds:
            d = np.array(stats[k])
            rows.append({"backbone": b, "corruption": k, "extra_drop_V4_minus_V0": point[k],
                         "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5),
                         "p_boot": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
        print("bootstrap", b, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "review" / "robustness_ci.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    save_probs()
    bootstrap()
