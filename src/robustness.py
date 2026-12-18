"""Corruption robustness on the ISIC 2018 test set.

Corrupted copies of the 256 px test images are built once (CPU), with LBP maps recomputed on the
corrupted image, and cached in data/prepared/robust/. Every finished main-grid model is then scored on
every corruption; the 5 fold models of a configuration are ensembled. Re-running skips finished parts.
"""
from __future__ import annotations

import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import LBP_SCALES, PREP, RESULTS, RUNS, atomic_write_json  # noqa: E402
from metrics import compute  # noqa: E402
from models import BACKBONES, VARIANTS, Net  # noqa: E402
from train import predict  # noqa: E402

CORRUPTIONS = {
    "brightness": [0.7, 0.5, 0.3],      # multiply intensities (darker lighting)
    "gamma": [1.5, 2.0, 2.5],
    "contrast": [0.7, 0.5, 0.3],
    "blur": [1.0, 2.0, 3.0],            # Gaussian sigma, px
    "jpeg": [30, 15, 5],                # quality
}
OUT = PREP / "robust"


def corrupt(img: np.ndarray, kind: str, s) -> np.ndarray:
    from PIL import Image, ImageFilter
    x = img.astype(np.float32) / 255
    if kind == "brightness":
        x = x * s
    elif kind == "gamma":
        x = x ** s
    elif kind == "contrast":
        x = (x - x.mean()) * s + x.mean()
    elif kind == "blur":
        return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(s)))
    elif kind == "jpeg":
        b = io.BytesIO(); Image.fromarray(img).save(b, "JPEG", quality=int(s))
        return np.asarray(Image.open(b).convert("RGB"))
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _job(args):
    from PIL import Image
    from skimage.feature import local_binary_pattern
    img, kind, s = args
    c = corrupt(img, kind, s)
    g = np.asarray(Image.fromarray(c).convert("L"))
    return c, np.stack([local_binary_pattern(g, P, R, method="uniform").astype(np.uint8) for P, R in LBP_SCALES])


def build(workers: int = 16):
    OUT.mkdir(exist_ok=True)
    rgb = np.load(PREP / "test2018_rgb.npy")
    for kind, sev in CORRUPTIONS.items():
        for lvl, s in enumerate(sev, 1):
            tag = f"{kind}{lvl}"
            if (OUT / f"{tag}.done").exists():
                continue
            with ProcessPoolExecutor(workers) as ex:
                res = list(ex.map(_job, [(im, kind, s) for im in rgb], chunksize=32))
            np.save(OUT / f"{tag}_rgb.npy", np.stack([r[0] for r in res]))
            np.save(OUT / f"{tag}_lbp.npy", np.stack([r[1] for r in res]))
            (OUT / f"{tag}.done").write_text("ok")
            print("built", tag, flush=True)


def evaluate(stage: str = "main"):
    df = pd.read_csv(PREP / "test2018.csv")
    keep = np.where(~df.is_dup.values)[0]
    y = df.y.values[keep]
    conds = [("clean", None)] + [(f"{k}{i}", None) for k, v in CORRUPTIONS.items() for i in range(1, len(v) + 1)]
    out_f = RESULTS / f"robustness_{stage}.csv"
    done = pd.read_csv(out_f) if out_f.exists() else pd.DataFrame(columns=["backbone", "variant", "condition"])
    have = set(zip(done.backbone, done.variant, done.condition))
    rows = done.to_dict("records")
    dev = torch.device("cuda")
    data = {}
    for b in BACKBONES:
        for v in VARIANTS:
            runs = [RUNS / stage / f"{b}_{v}_f{k}_s0" for k in range(5)]
            if not all((r / "DONE").exists() for r in runs):
                continue
            todo = [c for c, _ in conds if (b, v, c) not in have]
            if not todo:
                continue
            probs = {c: [] for c in todo}
            for r in runs:
                m = Net(b, v, 7, pretrained=False).to(dev).to(memory_format=torch.channels_last)
                m.load_state_dict(torch.load(r / "best.pt", map_location=dev, weights_only=True))
                for c in todo:
                    if c not in data:
                        data[c] = ((np.load(PREP / "test2018_rgb.npy"), np.load(PREP / "test2018_lbp.npy"))
                                   if c == "clean" else
                                   (np.load(OUT / f"{c}_rgb.npy"), np.load(OUT / f"{c}_lbp.npy")))
                    probs[c].append(predict(m, v, *data[c], keep, dev))
            for c in todo:
                met = compute(np.mean(probs[c], 0), y)
                rows.append({"backbone": b, "variant": v, "condition": c, "bacc": met["bacc"],
                             "macro_f1": met["macro_f1"], "macro_auc": met["macro_auc"]})
            pd.DataFrame(rows).to_csv(out_f, index=False)
            print("robustness", b, v, flush=True)
    res = pd.DataFrame(rows)
    clean = res[res.condition == "clean"].set_index(["backbone", "variant"]).bacc
    res["drop_bacc"] = res.apply(lambda r: clean.get((r.backbone, r.variant), np.nan) - r.bacc, axis=1)
    res.to_csv(out_f, index=False)


if __name__ == "__main__":
    build()
    evaluate(*sys.argv[1:])
