"""Classical references: 4x4-grid multi-scale LBP histogram (864-d) + SVM, and + LightGBM.
Same outer folds; results saved per fold, skipped if present."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CROP, IMG_SIZE, RUNS, atomic_write_json  # noqa: E402
from data import load_split  # noqa: E402
from metrics import compute  # noqa: E402
from models import lbp_histograms  # noqa: E402
from train import Cfg, split_indices  # noqa: E402


def feats(lbp: np.ndarray, bs: int = 512) -> np.ndarray:
    o = (IMG_SIZE - CROP) // 2
    out = []
    for i in range(0, len(lbp), bs):
        x = torch.from_numpy(lbp[i:i + bs, :, o:o + CROP, o:o + CROP]).cuda()
        out.append(lbp_histograms(x).cpu().numpy())
    return np.concatenate(out)


def main():
    from lightgbm import LGBMClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    ham, _, lbp = load_split("ham")
    X, y = feats(lbp), ham.y.values
    ext = {}
    for s in ("test2018", "bcn"):
        df, _, l2 = load_split(s)
        keep = ~df.is_dup.values
        ext[s] = (feats(l2)[keep], df.y.values[keep])
    models = {
        "svm": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced",
                                                            probability=True, random_state=0)),
        "lgbm": lambda: LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                                       class_weight="balanced", subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.5, random_state=0, verbose=-1),
    }
    for name, mk in models.items():
        for k in range(5):
            rd = RUNS / "classical" / f"{name}_f{k}"
            if (rd / "DONE").exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            tr, va, te = split_indices(Cfg("classical", name, k))
            tr = np.concatenate([tr, va])   # no early stopping needed
            m = mk().fit(X[tr], y[tr])
            res = {"cfg": {"stage": "classical", "backbone": name, "variant": "LBPhist", "fold": k,
                           "seed": 0, "frac": 1.0},
                   "best_epoch": -1, "val_bacc": float("nan"), "n_train": int(len(tr)),
                   "cv": compute(m.predict_proba(X[te]), y[te])}
            np.savez_compressed(rd / "pred_cv.npz", prob=m.predict_proba(X[te]), idx=te, y=y[te])
            for s, (Xs, ys) in ext.items():
                p = m.predict_proba(Xs)
                np.savez_compressed(rd / f"pred_{s}.npz", prob=p, y=ys)
                res[s] = compute(p, ys)
            atomic_write_json(rd / "metrics.json", res)
            (rd / "DONE").write_text("ok")
            print(name, k, {s: round(res[s]["bacc"], 4) for s in ("cv", "test2018", "bcn")}, flush=True)


if __name__ == "__main__":
    main()
