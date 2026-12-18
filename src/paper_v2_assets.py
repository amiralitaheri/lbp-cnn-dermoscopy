"""Extra numbers and figures for manuscript version 2 -> paper/numbers_v2.json and paper/figs/v2_*.png.
Run after review_stats.py and robust_ci.py. Uses saved predictions, plus a short CPU timing and Grad-CAM pass."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as BA, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")
from common import CLASSES, PREP, RESULTS, ROOT, RUNS
from metrics import MAL_IDX
from protocols import fold_table
from review_stats import bayes_corr_t, paired_diffs, run_dir, tost

FIG = ROOT / "paper" / "figs"
REV = RESULTS / "review"
BB = ["resnet50", "effb0", "convnext_t", "thesiscnn"]
BBN = {"resnet50": "ResNet-50", "effb0": "EfficientNet-B0", "convnext_t": "ConvNeXt-Tiny", "thesiscnn": "Scratch CNN"}
VN = {"V0": "V0 RGB", "V1": "V1 LBP only", "V2": "V2 early fusion", "V3": "V3 multi-scale early", "V4": "V4 late fusion"}
COL = {"V0": "#4C72B0", "V1": "#B0B0B0", "V2": "#55A868", "V3": "#8172B3", "V4": "#DD8452"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
N = {}
for k, f in (("eq", "equivalence"), ("cvall", "cv_all"), ("ens2", "ensembles"), ("holm", "test_holm"), ("robci", "robustness_ci")):
    N[k] = json.loads(pd.read_csv(REV / f"{f}.csv").to_json(orient="records"))

ham = pd.read_csv(PREP / "ham.csv")
led = pd.read_csv(RESULTS / "ledger.csv")

# fold-level values behind the SDs
N["folds"] = {f"{b}_{v}": [float(x) for x in led[(led.stage == "main") & (led.backbone == b) & (led.variant == v)]
                           .sort_values("fold").cv_bacc] for b in BB for v in VN}


def cv_probs(stage, b, v, prot):
    """Concatenated out-of-fold predictions: fold, HAM row, probabilities, labels."""
    parts = []
    for k in range(5):
        z = np.load(run_dir(stage, b, v, k, prot) / "pred_cv.npz")
        parts.append((np.full(len(z["y"]), k), z["idx"], z["prob"], z["y"]))
    return [np.concatenate(x) for x in zip(*parts)]


# ---- leakage seen on the same images: accuracy when a sibling image is / is not in the training folds
leak = []
t = fold_table("image")
fold_of = np.empty(len(ham), int); fold_of[t.src.values] = t.fold.values
sib = np.zeros(len(ham), bool)
for _, rows in ham.groupby("lesion_id").groups.items():
    r = np.array(list(rows))
    for i in r:
        # sibling must be in training proper (not in the test fold and not in the inner validation set)
        k = fold_of[i]
        inner = t[f"inner_val_{k}"].values
        sib[i] = any(fold_of[j] != k and not inner[j] for j in r if j != i)
assert (t.src.values == np.arange(len(ham))).all()
for b in BB:
    for v in ("V0", "V4"):
        _, i0, p0, y0 = cv_probs("main", b, v, "grouped")
        _, i1, p1, y1 = cv_probs("review", b, v, "image")
        c0 = np.empty(len(ham)); c0[i0] = p0.argmax(1) == y0
        c1 = np.empty(len(ham)); c1[i1] = p1.argmax(1) == y1
        leak.append({"backbone": b, "variant": v, "n_sib": int(sib.sum()), "n_nosib": int((~sib).sum()),
                     "sib_grouped": c0[sib].mean(), "sib_image": c1[sib].mean(),
                     "nosib_grouped": c0[~sib].mean(), "nosib_image": c1[~sib].mean()})
N["leak_same_images"] = leak

# ---- oversampled protocol: exact copies in training vs images not in training
tos = fold_table("image_os")
os_rows = []
for b in BB:
    for v in ("V0", "V4"):
        cop, cor, ys = [], [], []
        for k in range(5):
            z = np.load(run_dir("review", b, v, k, "image_os") / "pred_cv.npz")
            tr = set(tos.src[(tos.fold != k) & ~tos[f"inner_val_{k}"]])
            cop.append(np.isin(z["idx"], list(tr))); cor.append(z["prob"].argmax(1) == z["y"]); ys.append(z["y"])
        cop, cor = np.concatenate(cop), np.concatenate(cor)
        os_rows.append({"backbone": b, "variant": v, "share_copy": cop.mean(), "acc_copy": cor[cop].mean(),
                        "acc_nocopy": cor[~cop].mean()})
N["os_copies"] = os_rows
N["share"] = {"image_lesion": float(np.mean(sib)), "os_copy": float(os_rows[0]["share_copy"])}

# ---- binary malignant-vs-benign in cross-validation (top class malignant), per protocol
bi = []
for prot, st in (("grouped", "main"), ("image", "review"), ("image_os", "review")):
    for b in BB:
        for v in ("V0", "V1", "V2", "V3", "V4") if prot == "grouped" else ("V0", "V4"):
            acc, auc, sen, spe = [], [], [], []
            for k in range(5):
                z = np.load(run_dir(st, b, v, k, prot) / "pred_cv.npz")
                yb, pb = np.isin(z["y"], MAL_IDX), np.isin(z["prob"].argmax(1), MAL_IDX)
                acc.append((yb == pb).mean()); sen.append(pb[yb].mean()); spe.append((~pb[~yb]).mean())
                auc.append(roc_auc_score(yb, z["prob"][:, MAL_IDX].sum(1)))
            bi.append({"protocol": prot, "backbone": b, "variant": v, "acc": np.mean(acc), "acc_sd": np.std(acc, ddof=1),
                       "auc": np.mean(auc), "sens": np.mean(sen), "spec": np.mean(spe)})
N["binary_cv"] = bi
N["benign_share_ham"] = float(1 - np.isin(ham.y, MAL_IDX).mean())

# ---- BCN drop: how much would per-class decision offsets recover? (offsets fitted on half the lesions, scored on the rest)
bcn = pd.read_csv(PREP / "bcn.csv")
rec = []
for b in BB[:3]:
    z = [np.load(run_dir("main", b, "V0", k) / "pred_bcn.npz") for k in range(5)]
    p, y, idx = np.mean([q["prob"] for q in z], 0), z[0]["y"], z[0]["idx"]
    les = bcn.lesion_id.values[idx]
    vals, raw = [], []
    for seed in range(5):
        u = np.unique(les); rng = np.random.default_rng(seed); rng.shuffle(u)
        a = np.isin(les, u[: len(u) // 2])
        lp, off = np.log(p + 1e-9), np.zeros(7)
        for _ in range(4):                          # coordinate ascent on balanced accuracy
            for c in range(7):
                best = (-1, 0.0)
                for d in np.arange(-3, 3.01, 0.25):
                    o = off.copy(); o[c] = d
                    best = max(best, (BA(y[a], (lp[a] + o).argmax(1)), d))
                off[c] = best[1]
        vals.append(BA(y[~a], (lp[~a] + off).argmax(1))); raw.append(BA(y[~a], p[~a].argmax(1)))
    rec.append({"backbone": b, "raw": np.mean(raw), "offset": np.mean(vals)})
N["bcn_offsets"] = rec

# ---- V4 - V0: first repeat alone, second repeat alone, oversampled protocol
def _d(st, b, p):
    return paired_diffs([(st, b, "V4", p)], [(st, b, "V0", p)])
N["v4_first"] = {b: {**tost(_d("main", b, "grouped")), **bayes_corr_t(_d("main", b, "grouped"))} for b in BB}
N["rep1"] = {b: float(_d("review", b, "rep1").mean()) for b in BB}
N["os_lbp"] = {b: tost(_d("review", b, "image_os")) for b in BB}

# ---- Grad-CAM sample counts (fold-1 V0 models)
cnt = {}
for b in ("resnet50", "convnext_t"):
    z = np.load(run_dir("main", b, "V0", 0) / "pred_test2018.npz")
    ok = z["prob"].argmax(1) == z["y"]
    cnt[b] = {c: [int(min(20, (ok & (z["y"] == i)).sum())), int(min(20, (~ok & (z["y"] == i)).sum()))]
              for i, c in enumerate(CLASSES)}
N["cam_counts"] = cnt

# ---- CPU timing with equal thread counts
import torch
from cost import lbp_time, timeit
from common import CROP, LBP_SCALES
from models import Net
cpu = {"lbp1": lbp_time(LBP_SCALES[:1]), "lbp3": lbp_time(LBP_SCALES)}
for b in BB:
    m = Net(b, "V0", 7, pretrained=False).eval(); x = torch.randn(1, 3, CROP, CROP)
    for th in (1, 8):
        torch.set_num_threads(th)
        with torch.no_grad():
            cpu[f"{b}_{th}"] = timeit(lambda: m(x), 30)
torch.set_num_threads(8)
N["cpu"] = cpu
(ROOT / "paper" / "numbers_v2.json").write_text(json.dumps(N, indent=1, default=float), encoding="utf-8")

# ================= figures
cv = {(b, v): np.array(N["folds"][f"{b}_{v}"]) for b in BB for v in VN}
fig, ax = plt.subplots(figsize=(7.2, 3.2)); w = 0.16
for k, v in enumerate(VN):
    ax.bar(np.arange(4) + (k - 2) * w, [cv[b, v].mean() for b in BB], w, yerr=[cv[b, v].std(ddof=1) for b in BB],
           capsize=2, color=COL[v], label=VN[v], error_kw={"lw": 0.8})
    for i, b in enumerate(BB):
        ax.scatter(np.full(5, i + (k - 2) * w), cv[b, v], s=4, color="k", zorder=3, linewidths=0)
ax.set_xticks(range(4)); ax.set_xticklabels([BBN[b] for b in BB]); ax.set_ylim(0, 0.85)
ax.set_ylabel("Balanced accuracy (5-fold CV)")
ax.legend(ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14))
fig.tight_layout(); fig.savefig(FIG / "v2_cv_bacc.png", dpi=300); plt.close(fig)

ca = pd.DataFrame(N["cvall"]); en = pd.DataFrame(N["ens2"])
P3 = [("grouped", "Lesion-\ngrouped"), ("image", "Image-level\nsplit"), ("image_os", "Oversample,\nthen split")]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.9), sharey=True)
for i, b in enumerate(BB):
    for v, ls in (("V0", "-"), ("V4", "--")):
        g = [ca[(ca.backbone == b) & (ca.variant == v) & (ca.protocol == p)].iloc[0] for p, _ in P3]
        ax[i].errorbar(range(3), [r.cv_bacc_mean for r in g], yerr=[r.cv_bacc_sd for r in g], marker="o", ms=4, capsize=2,
                       ls=ls, color=COL[v], label=f"CV, {VN[v]}")
        h = [en[(en.backbone == b) & (en.variant == v) & (en.protocol == p) & (en.split == "bcn")].bacc.iloc[0] for p, _ in P3]
        ax[i].plot(range(3), h, marker="s", ms=3, ls=ls, color=COL[v], alpha=.45, label=f"BCN20000, {VN[v]}")
    ax[i].set_xticks(range(3)); ax[i].set_xticklabels([n for _, n in P3], fontsize=6, rotation=40)
    ax[i].set_title(BBN[b], fontsize=9); ax[i].set_ylim(0, 1.02)
ax[0].set_ylabel("Balanced accuracy")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, fontsize=7, frameon=False, loc="upper center")
fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(FIG / "v2_leaky.png", dpi=300); plt.close(fig)

rc = pd.DataFrame(N["robci"]); kinds = ["brightness", "gamma", "contrast", "blur", "jpeg", "all"]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
for i, b in enumerate(BB):
    g = rc[rc.backbone == b].set_index("corruption").loc[kinds] * 1
    m = g.extra_drop_V4_minus_V0.values * 100
    ax[i].bar(range(6), m, 0.65, color=[COL["V4"]] * 5 + ["#7F7F7F"],
              yerr=[m - g.ci_lo.values * 100, g.ci_hi.values * 100 - m], capsize=2, error_kw={"lw": .8})
    ax[i].axhline(0, color="k", lw=.6); ax[i].set_title(BBN[b], fontsize=9)
    ax[i].set_xticks(range(6)); ax[i].set_xticklabels(["bright.", "gamma", "contr.", "blur", "JPEG", "mean"], rotation=45, fontsize=7)
ax[0].set_ylabel("Extra drop of V4 vs V0 (points)")
fig.tight_layout(); fig.savefig(FIG / "v2_robustness.png", dpi=300); plt.close(fig)

# Grad-CAM figure: first six melanomas for which the recomputed V0 prediction is indeed MEL
from gradcam import cams
df = pd.read_csv(PREP / "test2018.csv")
rgb, lbp = np.load(PREP / "test2018_rgb.npy", mmap_mode="r"), np.load(PREP / "test2018_lbp.npy", mmap_mode="r")
z = np.load(run_dir("main", "resnet50", "V0", 0) / "pred_test2018.npz")
sel = z["idx"][(z["y"] == 0) & (z["prob"].argmax(1) == 0)]
sel = np.sort(np.random.default_rng(0).choice(sel, 20, replace=False))
dev = torch.device("cuda")
c0, p0 = cams("resnet50", "V0", sel, rgb, lbp, dev); c4, p4 = cams("resnet50", "V4", sel, rgb, lbp, dev)
keep = np.where(p0 == 0)[0][:6]
fig, ax = plt.subplots(3, 6, figsize=(7.2, 3.9))
for j, i in enumerate(keep):
    im = rgb[sel[i]][16:240, 16:240]
    ax[0, j].imshow(im); ax[0, j].set_title(df.image[sel[i]], fontsize=6)
    for r, (c, p, v) in enumerate(((c0, p0, "V0"), (c4, p4, "V4")), 1):
        ax[r, j].imshow(im); h = ax[r, j].imshow(c[i], cmap="jet", alpha=.45, vmin=0, vmax=1)
        ax[r, j].set_title(f"{v}: {CLASSES[p[i]]}", fontsize=6)
for a in ax.flat:
    a.axis("off")
fig.subplots_adjust(left=.01, right=.92, top=.95, bottom=.01, wspace=.05, hspace=.15)
cb = fig.colorbar(h, cax=fig.add_axes([.935, .1, .013, .5])); cb.set_label("Normalised Grad-CAM", fontsize=7); cb.ax.tick_params(labelsize=6)
fig.savefig(FIG / "v2_gradcam_mel.png", dpi=250); plt.close(fig)

for k in ("leak_same_images", "os_copies", "binary_cv"):
    print(k); print(pd.DataFrame(N[k]).round(3).to_string())
for k in ("share", "bcn_offsets", "cam_counts", "cpu", "benign_share_ham"):
    print(k, N[k])
for k in ("effb0_V2", "convnext_t_V3"):
    print(k, np.round(N["folds"][k], 4))
