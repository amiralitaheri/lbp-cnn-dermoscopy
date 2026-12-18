"""Figures and numbers for the manuscript -> paper/figs/*.png and paper/numbers.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import balanced_accuracy_score as BA, f1_score, roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import CLASSES, PREP, RESULTS, ROOT, RUNS  # noqa: E402

OUT = ROOT / "paper"
FIG = OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
BB = ["resnet50", "effb0", "convnext_t", "thesiscnn"]
BBN = {"resnet50": "ResNet-50", "effb0": "EfficientNet-B0", "convnext_t": "ConvNeXt-Tiny", "thesiscnn": "Thesis CNN"}
VN = {"V0": "V0 RGB", "V1": "V1 LBP only", "V2": "V2 RGB+LBP", "V3": "V3 RGB+3×LBP", "V4": "V4 late fusion"}
COL = {"V0": "#4C72B0", "V1": "#B0B0B0", "V2": "#55A868", "V3": "#8172B3", "V4": "#DD8452"}
N = {}

led = pd.read_csv(RESULTS / "ledger.csv")
main = led[led.stage == "main"]

# ---- dataset numbers
dup = json.loads((PREP / "duplicates.json").read_text())
sel = json.loads((PREP / "bcn_selection.json").read_text())
N["data"] = {"dup": dup, "bcn_sel": sel}
for s in ("ham", "test2018", "bcn"):
    df = pd.read_csv(PREP / f"{s}.csv")
    if "is_dup" in df:
        df = df[~df.is_dup]
    N["data"][s] = {"n": int(len(df)), "lesions": int(df.lesion_id.nunique()),
                    "counts": df.label.value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()}

# ---- CV table
cv = []
for b in BB:
    for v in VN:
        g = main[(main.backbone == b) & (main.variant == v)]
        r = {"backbone": b, "variant": v}
        for c in ("cv_bacc", "cv_macro_f1", "cv_macro_auc", "cv_mel_auc", "cv_ece"):
            r[c] = [float(g[c].mean()), float(g[c].std(ddof=1))]
        cv.append(r)
N["cv"] = cv
N["tests"] = pd.read_csv(RESULTS / "tests_main.csv").to_dict("records")
N["ens"] = pd.read_csv(RESULTS / "ensembles_main.csv").to_dict("records")

# ---- classical baselines, decisions corrected for the class prior (balanced decision rule)
pri = np.bincount(pd.read_csv(PREP / "ham.csv").y, minlength=7) / 10015
cl = {}
for m in ("svm", "lgbm"):
    cl[m] = {}
    for s in ("cv", "test2018", "bcn"):
        ba, f1, auc = [], [], []
        for k in range(5):
            z = np.load(RUNS / "classical" / f"{m}_f{k}" / f"pred_{s}.npz")
            p = z["prob"] / pri
            ba.append(BA(z["y"], p.argmax(1)))
            f1.append(f1_score(z["y"], p.argmax(1), average="macro"))
            auc.append(roc_auc_score(np.eye(7)[z["y"]], z["prob"], average="macro"))
        cl[m][s] = {"bacc": [np.mean(ba), np.std(ba, ddof=1)], "f1": [np.mean(f1), np.std(f1, ddof=1)],
                    "auc": [np.mean(auc), np.std(auc, ddof=1)]}
N["classical"] = cl

# ---- learning curves
cur = led[led.stage == "curves"]
lc = cur.groupby(["backbone", "variant", "frac"]).agg(
    t=("test2018_bacc", "mean"), ts=("test2018_bacc", "std"), c=("cv_bacc", "mean"), cs=("cv_bacc", "std"),
    b=("bcn_bacc", "mean"), bs=("bcn_bacc", "std")).reset_index()
N["curves"] = lc.to_dict("records")

# ---- robustness, cost
rob = pd.read_csv(RESULTS / "robustness_main.csv")
rob["kind"] = rob.condition.str.rstrip("0123456789")
N["rob"] = rob.to_dict("records")
N["cost"] = pd.read_csv(RESULTS / "cost.csv").to_dict("records")
(OUT / "numbers.json").write_text(json.dumps(N, indent=1, default=float))

# ================= figures
# Fig 1: example image and its LBP maps
rgb = np.load(PREP / "ham_rgb.npy", mmap_mode="r")
lbp = np.load(PREP / "ham_lbp.npy", mmap_mode="r")
ham = pd.read_csv(PREP / "ham.csv")
ex = [int(ham.index[ham.label == c][3]) for c in ("MEL", "NV", "BCC")]
fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6))
for i, j in enumerate(ex):
    ax[i, 0].imshow(rgb[j]); ax[i, 0].set_ylabel(ham.label[j], fontsize=10)
    for s, (t, cm) in enumerate([("LBP (8,1)", "gray"), ("LBP (16,2)", "gray"), ("LBP (24,3)", "gray")]):
        ax[i, s + 1].imshow(lbp[j, s], cmap=cm)
        if i == 0:
            ax[i, s + 1].set_title(t)
    if i == 0:
        ax[i, 0].set_title("RGB (256 px)")
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(FIG / "fig1_lbp_examples.png", dpi=300); plt.close(fig)

# Fig 2: CV balanced accuracy, grouped bars with SD
fig, ax = plt.subplots(figsize=(7.2, 3.2))
w = 0.16
for k, v in enumerate(VN):
    m = [next(r for r in cv if r["backbone"] == b and r["variant"] == v)["cv_bacc"] for b in BB]
    ax.bar(np.arange(4) + (k - 2) * w, [x[0] for x in m], w, yerr=[x[1] for x in m], capsize=2,
           color=COL[v], label=VN[v], error_kw={"lw": 0.8})
ax.set_xticks(range(4)); ax.set_xticklabels([BBN[b] for b in BB])
ax.set_ylabel("Balanced accuracy (5-fold CV)"); ax.set_ylim(0.3, 0.85)
ax.legend(ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout(); fig.savefig(FIG / "fig2_cv_bacc.png", dpi=300); plt.close(fig)

# Fig 3: learning curves on ISIC 2018 test
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for i, b in enumerate(["resnet50", "effb0", "convnext_t"]):
    for v in ("V0", "V4"):
        g = lc[(lc.backbone == b) & (lc.variant == v)].sort_values("frac")
        ax[i].errorbar(g.frac * 100, g.t, yerr=g.ts, marker="o", ms=3, capsize=2, color=COL[v], label=VN[v])
    ax[i].set_xscale("log"); ax[i].set_xticks([10, 25, 50, 100]); ax[i].set_xticklabels(["10", "25", "50", "100"])
    ax[i].set_title(BBN[b]); ax[i].set_xlabel("Training lesions (%)")
ax[0].set_ylabel("Balanced accuracy\n(ISIC 2018 test)"); ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig3_learning_curves.png", dpi=300); plt.close(fig)

# Fig 4: robustness drop by corruption type
kinds = ["brightness", "gamma", "contrast", "blur", "jpeg"]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
for i, b in enumerate(BB):
    for k, v in enumerate(("V0", "V4")):
        g = rob[(rob.backbone == b) & (rob.variant == v) & (rob.condition != "clean")].groupby("kind").drop_bacc.mean()
        ax[i].bar(np.arange(5) + (k - 0.5) * 0.38, g.reindex(kinds), 0.38, color=COL[v], label=VN[v])
    ax[i].set_xticks(range(5)); ax[i].set_xticklabels(["bright.", "gamma", "contr.", "blur", "JPEG"], rotation=45, fontsize=7)
    ax[i].set_title(BBN[b], fontsize=8)
ax[0].set_ylabel("Drop in balanced accuracy"); ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig4_robustness.png", dpi=300); plt.close(fig)
print("assets written")
