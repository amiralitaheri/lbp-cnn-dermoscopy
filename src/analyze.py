"""Summary tables and statistics from finished runs.

- CV: mean ± SD over folds; each LBP variant vs V0 on the same folds with the Nadeau-Bengio corrected
  resampled t-test, Holm-corrected across the 4 variants of each backbone.
- Held-out / external: the 5 fold models are ensembled (mean probability), with 95% bootstrap CIs
  (2,000 resamples; by lesion for BCN20000) and a paired bootstrap of the balanced-accuracy gap vs V0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from common import PREP, RESULTS, RUNS  # noqa: E402
from metrics import compute  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

N_BOOT = 2000


def corrected_t(diff: np.ndarray, n_train: int, n_test: int) -> float:
    k = len(diff)
    var = diff.var(ddof=1)
    if var == 0:
        return 1.0
    t = diff.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return float(2 * stats.t.sf(abs(t), k - 1))


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m, adj, run = len(p), [0.0] * len(p), 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def ensemble(stage: str, backbone: str, variant: str, split: str):
    ps, y = [], None
    for k in range(5):
        f = RUNS / stage / f"{backbone}_{variant}_f{k}_s0" / f"pred_{split}.npz"
        if not f.exists():
            return None, None
        z = np.load(f)
        ps.append(z["prob"]); y = z["y"]
    return np.mean(ps, 0), y


def boot_ci(prob, y, groups, rng, other=None):
    ug = np.unique(groups)
    gi = {g: np.where(groups == g)[0] for g in ug}
    vals, diffs = [], []
    for _ in range(N_BOOT):
        idx = np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])
        a = balanced_accuracy_score(y[idx], prob[idx].argmax(1))
        vals.append(a)
        if other is not None:
            diffs.append(a - balanced_accuracy_score(y[idx], other[idx].argmax(1)))
    out = {"ci_lo": np.percentile(vals, 2.5), "ci_hi": np.percentile(vals, 97.5)}
    if other is not None:
        d = np.array(diffs)
        out.update(diff_ci_lo=np.percentile(d, 2.5), diff_ci_hi=np.percentile(d, 97.5),
                   p_boot=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    return out


def main(stage: str = "main") -> None:
    led = pd.read_csv(RESULTS / "ledger.csv")
    led = led[(led.stage == stage) & (led.frac == 1.0)]
    rows = []
    for (b, v), g in led.groupby(["backbone", "variant"]):
        r = {"backbone": b, "variant": v, "folds": len(g)}
        for c in ("cv_bacc", "cv_macro_f1", "cv_macro_auc", "cv_mel_auc"):
            r[c] = f"{g[c].mean():.4f} ± {g[c].std(ddof=1):.4f}"
        rows.append(r)
    cv = pd.DataFrame(rows)

    # corrected resampled t-test vs V0
    tests = []
    for b, g in led.groupby("backbone"):
        base = g[g.variant == "V0"].set_index("fold")
        ps, recs = [], []
        for v in ("V1", "V2", "V3", "V4"):
            o = g[g.variant == v].set_index("fold")
            common = base.index.intersection(o.index)
            if len(common) < 2:
                continue
            d = (o.loc[common, "cv_bacc"] - base.loc[common, "cv_bacc"]).values
            n_tr = int(o.loc[common, "n_train"].mean()); n_te = int(10015 / 5)
            p = corrected_t(d, n_tr, n_te)
            recs.append({"backbone": b, "variant": v, "mean_gain_bacc": d.mean(), "p": p}); ps.append(p)
        for r, pa in zip(recs, holm(ps) if ps else []):
            r["p_holm"] = pa
            r["meaningful"] = bool(r["mean_gain_bacc"] >= 0.01 and pa < 0.05)
        tests += recs

    # ensembles on held-out and external sets
    rng = np.random.default_rng(0)
    bcn = pd.read_csv(PREP / "bcn.csv")
    ens = []
    for b in led.backbone.unique():
        for split in ("test2018", "bcn"):
            p0, y0 = ensemble(stage, b, "V0", split)
            for v in ("V0", "V1", "V2", "V3", "V4"):
                p, y = ensemble(stage, b, v, split)
                if p is None:
                    continue
                if split == "bcn":
                    keep = np.load(RUNS / stage / f"{b}_{v}_f0_s0" / "pred_bcn.npz")["idx"]
                    groups = bcn.lesion_id.values[keep]
                else:
                    groups = np.arange(len(y))
                m = compute(p, y)
                r = {"backbone": b, "variant": v, "split": split, "bacc": m["bacc"],
                     "macro_f1": m["macro_f1"], "macro_auc": m["macro_auc"], "mel_auc": m.get("mel_auc")}
                r.update(boot_ci(p, y, groups, rng, other=p0 if (v != "V0" and p0 is not None) else None))
                if split == "bcn":   # lesion-level score: mean prediction per lesion
                    dfp = pd.DataFrame(p).assign(g=groups, y=y).groupby("g").mean()
                    r["bacc_lesion"] = balanced_accuracy_score(dfp.y.astype(int), dfp.drop(columns="y").values.argmax(1))
                ens.append(r)
    with pd.ExcelWriter(RESULTS / f"summary_{stage}.xlsx") as xw:
        cv.to_excel(xw, sheet_name="cv", index=False)
        pd.DataFrame(tests).to_excel(xw, sheet_name="tests_vs_V0", index=False)
        pd.DataFrame(ens).to_excel(xw, sheet_name="ensembles", index=False)
    cv.to_csv(RESULTS / f"cv_{stage}.csv", index=False)
    pd.DataFrame(tests).to_csv(RESULTS / f"tests_{stage}.csv", index=False)
    pd.DataFrame(ens).to_csv(RESULTS / f"ensembles_{stage}.csv", index=False)
    print(cv.to_string()); print(pd.DataFrame(tests).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
