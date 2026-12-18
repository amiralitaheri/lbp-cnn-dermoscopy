r"""Follow-up analyses (equivalence tests, control experiments, leaky protocols). Uses only saved predictions (no GPU).

  python src\review_stats.py

Writes results\review\*.csv and results\review_summary.xlsx:
  equivalence.csv   TOST (corrected resampled t, margin +-1 point) and Bayesian correlated t-test
                    (ROPE +-1 point) of every variant vs V0, and V4 vs V4S; pools the second CV repeat
                    when it exists (10 fold pairs instead of 5)
  control.csv       capacity control: V4 vs V4S (shuffled histograms) vs V0, per backbone
  resnet_tv.csv     ResNet-50 with torchvision weights, V0 vs V4
  leaky.csv         CV scores under the lesion-grouped protocol vs the two leaky protocols
  ensembles.csv     5-fold ensembles on ISIC 2018 / BCN20000: accuracy, balanced accuracy, macro AUC,
                    melanoma AUC and sensitivity, per-class recall, binary malignant-vs-benign
  test_holm.csv     paired-bootstrap p-values vs V0 on both test sets with Holm correction
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")
from analyze import holm  # noqa: E402
from common import CLASSES, PREP, RESULTS, RUNS  # noqa: E402
from metrics import MAL_IDX, compute  # noqa: E402

OUT = RESULTS / "review"
MARGIN = 0.01
N_TE, N_TR = 2003, 7210          # outer test fold and training-set size (sizes ratio for the correction)
BBS = ["resnet50", "effb0", "convnext_t", "thesiscnn"]
N_BOOT = 10000


def run_dir(stage, b, v, k, protocol="grouped"):
    s = f"{b}_{v}_f{k}_s0" + ("" if protocol == "grouped" else f"_{protocol}")
    return RUNS / stage / s


def fold_scores(stage, b, v, protocol="grouped", metric="bacc"):
    """Per-fold CV score, or None for folds not finished."""
    out = {}
    for k in range(5):
        d = run_dir(stage, b, v, k, protocol)
        if (d / "DONE").exists():
            z = np.load(d / "pred_cv.npz")
            pred = z["prob"].argmax(1)
            out[k] = balanced_accuracy_score(z["y"], pred) if metric == "bacc" else (pred == z["y"]).mean()
    return out


def paired_diffs(a_src, b_src):
    """a_src, b_src: lists of (stage, backbone, variant, protocol); returns diffs a - b over common folds."""
    d = []
    for (sa, ba, va, pa), (sb, bb, vb, pb) in zip(a_src, b_src):
        fa, fb = fold_scores(sa, ba, va, pa), fold_scores(sb, bb, vb, pb)
        d += [fa[k] - fb[k] for k in sorted(set(fa) & set(fb))]
    return np.array(d)


def nb_scale(d):
    k = len(d)
    return np.sqrt((1 / k + N_TE / N_TR) * d.var(ddof=1))


def tost(d, margin=MARGIN):
    """Two one-sided corrected resampled t-tests; equivalence if p_tost < 0.05. Also the 90% CI."""
    k, m, se = len(d), d.mean(), nb_scale(d)
    p_lo = stats.t.sf((m + margin) / se, k - 1)       # H0: diff <= -margin
    p_hi = stats.t.cdf((m - margin) / se, k - 1)      # H0: diff >= +margin
    p_diff = 2 * stats.t.sf(abs(m) / se, k - 1)
    h = stats.t.ppf(0.95, k - 1) * se
    h95 = stats.t.ppf(0.975, k - 1) * se
    return dict(n_pairs=k, mean_diff=m, ci90_lo=m - h, ci90_hi=m + h, ci95_lo=m - h95, ci95_hi=m + h95,
                p_diff=p_diff, p_tost=max(p_lo, p_hi))


def bayes_corr_t(d, rope=MARGIN):
    """Bayesian correlated t-test (Corani & Benavoli 2015): posterior of the mean difference is a
    Student t with k-1 df, location mean(d), scale sqrt((1/k + rho/(1-rho)) var), rho = n_te/n."""
    k, m, se = len(d), d.mean(), nb_scale(d)
    post = stats.t(k - 1, loc=m, scale=se)
    return dict(p_worse=post.cdf(-rope), p_rope=post.cdf(rope) - post.cdf(-rope), p_better=1 - post.cdf(rope))


def verdict(r):
    if r["p_tost"] < 0.05:
        return "equivalent (within ±1 pt)"
    if r["p_diff"] < 0.05:
        return "better" if r["mean_diff"] > 0 else "worse"
    return "inconclusive"


def equivalence():
    rows = []
    for b in BBS:
        for v in ("V1", "V2", "V3", "V4", "V4S"):
            st = "review" if v == "V4S" else "main"
            pairs = [(("%s" % st, b, v, "grouped"), ("main", b, "V0", "grouped"))]
            reps = "main"
            if v == "V4" and (run_dir("review", b, "V4", 0, "rep1") / "DONE").exists():
                pairs.append((("review", b, "V4", "rep1"), ("review", b, "V0", "rep1")))
                reps = "main+rep1"
            d = paired_diffs([p[0] for p in pairs], [p[1] for p in pairs])
            if len(d) < 3:
                continue
            r = {"backbone": b, "comparison": f"{v} - V0", "cv": reps, **tost(d), **bayes_corr_t(d)}
            r["verdict"] = verdict(r); rows.append(r)
        d = paired_diffs([("main", b, "V4", "grouped")], [("review", b, "V4S", "grouped")])
        if len(d) >= 3:
            r = {"backbone": b, "comparison": "V4 - V4S (real vs shuffled histograms)", "cv": "main",
                 **tost(d), **bayes_corr_t(d)}
            r["verdict"] = verdict(r); rows.append(r)
    d = paired_diffs([("review", "resnet50tv", "V4", "grouped")], [("review", "resnet50tv", "V0", "grouped")])
    if len(d) >= 3:
        r = {"backbone": "resnet50tv", "comparison": "V4 - V0", "cv": "main", **tost(d), **bayes_corr_t(d)}
        r["verdict"] = verdict(r); rows.append(r)
    return pd.DataFrame(rows)


def cv_table(specs):
    rows = []
    for name, st, b, v, prot in specs:
        fb, fa = fold_scores(st, b, v, prot, "bacc"), fold_scores(st, b, v, prot, "acc")
        if not fb:
            continue
        x, y = np.array(list(fb.values())), np.array(list(fa.values()))
        rows.append({"setting": name, "backbone": b, "variant": v, "protocol": prot, "folds": len(x),
                     "cv_acc_mean": y.mean(), "cv_acc_sd": y.std(ddof=1) if len(y) > 1 else np.nan,
                     "cv_bacc_mean": x.mean(), "cv_bacc_sd": x.std(ddof=1) if len(x) > 1 else np.nan})
    return pd.DataFrame(rows)


def ensemble(st, b, v, split, prot="grouped"):
    ps = []
    for k in range(5):
        f = run_dir(st, b, v, k, prot) / f"pred_{split}.npz"
        if not (f.parent / "DONE").exists():
            return None, None, None
        z = np.load(f); ps.append(z["prob"]); y, idx = z["y"], z["idx"]
    return np.mean(ps, 0), y, idx


def boot_p(p, p0, y, groups, rng):
    """Paired cluster bootstrap of the balanced-accuracy gap (resampling groups), via per-group class counts."""
    _, g = np.unique(groups, return_inverse=True)
    G, K = g.max() + 1, len(CLASSES)
    n, c1, c0 = (np.zeros((G, K)) for _ in range(3))
    np.add.at(n, (g, y), 1)
    np.add.at(c1, (g, y), p.argmax(1) == y)
    np.add.at(c0, (g, y), p0.argmax(1) == y)
    d = []
    for _ in range(N_BOOT // 200):
        w = rng.multinomial(G, np.full(G, 1 / G), size=200).astype(float)
        tot = w @ n
        with np.errstate(invalid="ignore", divide="ignore"):
            d.append(np.nanmean((w @ (c1 - c0)) / tot, 1))
    d = np.concatenate(d)
    return np.percentile(d, 2.5), np.percentile(d, 97.5), float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def ensembles():
    bcn = pd.read_csv(PREP / "bcn.csv")
    rng = np.random.default_rng(0)
    specs = [("main", b, v, "grouped") for b in BBS for v in ("V0", "V1", "V2", "V3", "V4")]
    specs += [("review", b, "V4S", "grouped") for b in BBS]
    specs += [("review", "resnet50tv", v, "grouped") for v in ("V0", "V4")]
    specs += [("review", b, v, p) for p in ("image", "image_os") for b in BBS for v in ("V0", "V4")]
    rows = []
    for st, b, v, prot in specs:
        for split in ("test2018", "bcn"):
            p, y, idx = ensemble(st, b, v, split, prot)
            if p is None:
                continue
            m = compute(p, y)
            yb, sb = np.isin(y, MAL_IDX), p[:, MAL_IDX].sum(1)
            pred_b = np.isin(p.argmax(1), MAL_IDX)      # malignant if the top class is malignant
            r = {"stage": st, "backbone": b, "variant": v, "protocol": prot, "split": split, "n": len(y),
                 "acc": m["acc"], "bacc": m["bacc"], "macro_f1": m["macro_f1"], "macro_auc": m["macro_auc"],
                 "mel_auc": m.get("mel_auc"), "mel_sens": m.get("sens_MEL"),
                 "mel_sens_at_spec80": m.get("mel_sens_at_spec80"), "ece": m["ece"],
                 "bin_auc": roc_auc_score(yb, sb), "bin_acc": (pred_b == yb).mean(),
                 "bin_sens": pred_b[yb].mean(), "bin_spec": (~pred_b[~yb]).mean()}
            for c in CLASSES:
                r[f"recall_{c}"] = m.get(f"sens_{c}")
            base_v = "V0"
            base_st = "main" if (prot == "grouped" and b != "resnet50tv") else "review"
            if v != base_v:
                p0, y0, _ = ensemble(base_st, b, base_v, split, prot)
                if p0 is not None:
                    groups = bcn.lesion_id.values[idx] if split == "bcn" else np.arange(len(y))
                    r["diff_ci_lo"], r["diff_ci_hi"], r["p_boot"] = boot_p(p, p0, y, groups, rng)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    eq = equivalence(); eq.to_csv(OUT / "equivalence.csv", index=False)
    specs = []
    for b in BBS:
        for v in ("V0", "V4"):
            specs.append(("lesion-grouped (main)", "main", b, v, "grouped"))
            specs.append(("lesion-grouped (repeat 2)", "review", b, v, "rep1"))
            specs.append(("leaky: image-level split", "review", b, v, "image"))
            specs.append(("leaky: oversample then image-level split", "review", b, v, "image_os"))
        specs.append(("lesion-grouped (main)", "review", b, "V4S", "grouped"))
    specs += [("lesion-grouped (main)", "review", "resnet50tv", v, "grouped") for v in ("V0", "V4")]
    cv = cv_table(specs); cv.to_csv(OUT / "cv_all.csv", index=False)
    ens = ensembles()
    t = ens[ens.p_boot.notna() & (ens.protocol == "grouped")].copy()
    for split in ("test2018", "bcn"):
        m = t.split == split
        t.loc[m, "p_holm_within_split"] = holm(t.loc[m, "p_boot"].tolist())
    t["p_holm_all"] = holm(t.p_boot.tolist())
    ens.to_csv(OUT / "ensembles.csv", index=False)
    t[["backbone", "variant", "split", "bacc", "diff_ci_lo", "diff_ci_hi", "p_boot", "p_holm_within_split",
       "p_holm_all"]].to_csv(OUT / "test_holm.csv", index=False)
    with pd.ExcelWriter(RESULTS / "review_summary.xlsx") as xw:
        for n, d in (("equivalence", eq), ("cv_all", cv), ("ensembles", ens), ("test_holm", t)):
            d.to_excel(xw, sheet_name=n, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(eq.round(4).to_string())
    print(cv.round(4).to_string())


if __name__ == "__main__":
    main()
