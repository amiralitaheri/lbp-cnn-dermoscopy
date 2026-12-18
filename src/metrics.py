from __future__ import annotations

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)

from common import CLASSES, MALIGNANT

MAL_IDX = [CLASSES.index(c) for c in MALIGNANT]


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def sens_at_spec(y_bin: np.ndarray, score: np.ndarray, spec: float = 0.8) -> float:
    fpr, tpr, _ = roc_curve(y_bin, score)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def compute(prob: np.ndarray, y: np.ndarray) -> dict:
    k = len(CLASSES)
    pred = prob.argmax(1)
    present = [c for c in range(k) if (y == c).any()]
    out = {
        "n": int(len(y)),
        "bacc": float(balanced_accuracy_score(y, pred)),
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "ece": ece(prob, y),
    }
    try:
        out["macro_auc"] = float(roc_auc_score(np.eye(k)[y][:, present], prob[:, present], average="macro"))
    except ValueError:
        out["macro_auc"] = float("nan")
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    out["confusion"] = cm.tolist()
    for c in present:
        tp = cm[c, c]; fn = cm[c].sum() - tp; fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
        out[f"sens_{CLASSES[c]}"] = float(tp / max(tp + fn, 1))
        out[f"spec_{CLASSES[c]}"] = float(tn / max(tn + fp, 1))
    mel = CLASSES.index("MEL")
    if (y == mel).any():
        out["mel_auc"] = float(roc_auc_score(y == mel, prob[:, mel]))
        out["mel_sens_at_spec80"] = sens_at_spec(y == mel, prob[:, mel])
    # binary malignant vs benign
    yb = np.isin(y, MAL_IDX)
    sb = prob[:, MAL_IDX].sum(1)
    if 0 < yb.sum() < len(yb):
        out["bin_auc"] = float(roc_auc_score(yb, sb))
        out["bin_bacc"] = float(balanced_accuracy_score(yb, sb >= 0.5))
    return out
