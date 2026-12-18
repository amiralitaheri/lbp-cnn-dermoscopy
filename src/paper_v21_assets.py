"""Extra numbers and figures for manuscript version 2.1 -> paper/numbers_v21.json and paper/figs/v21_*.png.
Run after paper_v2_assets.py. Saved predictions only, plus one short Grad-CAM pass."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as BA

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")
from analyze import boot_ci
from common import CLASSES, PREP, RESULTS, ROOT
from review_stats import boot_p, ensemble, run_dir

FIG = ROOT / "paper" / "figs"
BB = ["resnet50", "effb0", "convnext_t", "thesiscnn"]
BBN = {"resnet50": "ResNet-50", "effb0": "EfficientNet-B0", "convnext_t": "ConvNeXt-Tiny", "thesiscnn": "Scratch CNN"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
N = {}
bcn = pd.read_csv(PREP / "bcn.csv")
groups = lambda s, idx: bcn.lesion_id.values[idx] if s == "bcn" else np.arange(len(idx))

# ---- CIs and lesion-level scores for the Table 7 rows missing in v2 (V4S and torchvision weights)
rng = np.random.default_rng(0)
ex = []
for b, v in [(b, "V4S") for b in BB] + [("resnet50tv", "V0"), ("resnet50tv", "V4")]:
    for s in ("test2018", "bcn"):
        p, y, idx = ensemble("review", b, v, s)
        g = groups(s, idx)
        r = {"backbone": b, "variant": v, "split": s, "bacc": BA(y, p.argmax(1)), **boot_ci(p, y, g, rng)}
        if s == "bcn":
            d = pd.DataFrame(p).assign(g=g, y=y).groupby("g").mean()
            r["bacc_lesion"] = BA(d.y.astype(int), d.drop(columns="y").values.argmax(1))
        ex.append(r)
N["ens_extra"] = ex

# ---- RGB models: leaky training (or other weights) minus lesion-grouped training, same test images
rng = np.random.default_rng(1)
lk = []
for b in BB:
    for s in ("test2018", "bcn"):
        p0, y, idx = ensemble("main", b, "V0", s)
        for prot in ("image", "image_os"):
            p, y1, i1 = ensemble("review", b, "V0", s, prot)
            assert (i1 == idx).all() and (y1 == y).all()
            lo, hi, pv = boot_p(p, p0, y, groups(s, idx), rng)
            lk.append({"backbone": b, "split": s, "protocol": prot, "bacc": BA(y, p.argmax(1)),
                       "diff": BA(y, p.argmax(1)) - BA(y, p0.argmax(1)), "lo": lo, "hi": hi, "p": pv})
N["leaky_vs_grouped"] = lk
tv = {}
for s in ("test2018", "bcn"):
    p0, y, idx = ensemble("main", "resnet50", "V0", s); p, *_ = ensemble("review", "resnet50tv", "V0", s)
    lo, hi, pv = boot_p(p, p0, y, groups(s, idx), rng)
    tv[s] = {"diff": BA(y, p.argmax(1)) - BA(y, p0.argmax(1)), "lo": lo, "hi": hi, "p": pv}
N["tv_vs_a1"] = tv

# ---- where the ResNet-50 V4 gain on ISIC 2018 comes from: correct images per class
p0, y, _ = ensemble("main", "resnet50", "V0", "test2018"); p4, *_ = ensemble("main", "resnet50", "V4", "test2018")
d = {c: int((p4[y == i].argmax(1) == i).sum() - (p0[y == i].argmax(1) == i).sum()) for i, c in enumerate(CLASSES)}
rec = lambda p: np.array([(p[y == i].argmax(1) == i).mean() for i in range(7)])
dr = rec(p4) - rec(p0)
small = [CLASSES.index(c) for c in ("AKIEC", "DF", "VASC")]; big = [i for i in range(7) if i not in small]
N["gain"] = {"correct": d, "small_part": float(dr[small].sum() / 7), "big_part": float(dr[big].sum() / 7),
             "big_recall_change": float(dr[big].mean())}
print(json.dumps(N, indent=0, default=float))

# ================= figures
ca = pd.read_csv(RESULTS / "review" / "cv_all.csv"); en = pd.read_csv(RESULTS / "review" / "ensembles.csv")
P3 = [("grouped", "Lesion-\ngrouped"), ("image", "Image-level\nsplit"), ("image_os", "Oversample,\nthen split")]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 3.2), sharey=True)
for i, b in enumerate(BB):
    for v, ls in (("V0", "-"), ("V4", "--")):
        n = "RGB (V0)" if v == "V0" else "late fusion (V4)"
        g = [ca[(ca.backbone == b) & (ca.variant == v) & (ca.protocol == p)].iloc[0] for p, _ in P3]
        ax[i].errorbar(range(3), [r.cv_bacc_mean for r in g], yerr=[r.cv_bacc_sd for r in g], marker="o", ms=4, capsize=2,
                       ls=ls, color="#4C72B0", label=f"Cross-validation, {n}")
        for s, sn, mk, col in (("test2018", "ISIC 2018 test", "^", "#DD8452"), ("bcn", "BCN20000", "s", "#7F7F7F")):
            h = [en[(en.backbone == b) & (en.variant == v) & (en.protocol == p) & (en.split == s)].bacc.iloc[0] for p, _ in P3]
            ax[i].plot(range(3), h, marker=mk, ms=3.5, ls=ls, color=col, label=f"{sn}, {n}")
    ax[i].set_xticks(range(3)); ax[i].set_xticklabels([n for _, n in P3], fontsize=6.5, rotation=40)
    ax[i].set_title(BBN[b], fontsize=9); ax[i].set_ylim(0, 1.02)
ax[0].set_ylabel("Balanced accuracy")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, fontsize=7, frameon=False, loc="upper center")
fig.tight_layout(rect=(0, 0, 1, .89)); fig.savefig(FIG / "v21_leaky.png", dpi=300); plt.close(fig)

# Fig 1 at full resolution (same three lesions as before)
rgb, lbp = np.load(PREP / "ham_rgb.npy", mmap_mode="r"), np.load(PREP / "ham_lbp.npy", mmap_mode="r")
ham = pd.read_csv(PREP / "ham.csv")
fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6))
for i, j in enumerate(int(ham.index[ham.label == c][3]) for c in ("MEL", "NV", "BCC")):
    ax[i, 0].imshow(rgb[j]); ax[i, 0].set_ylabel(ham.label[j], fontsize=10)
    for s in range(3):
        ax[i, s + 1].imshow(lbp[j, s], cmap="gray")
for k, t in enumerate(("RGB (256 px)", "LBP (8,1)", "LBP (16,2)", "LBP (24,3)")):
    ax[0, k].set_title(t)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(FIG / "v21_lbp_examples.png", dpi=300); plt.close(fig)

# Grad-CAM: random draw (seed 2026, drawn once) from all melanomas that the fold-1 V0 model classified correctly
import torch
from gradcam import cams
df = pd.read_csv(PREP / "test2018.csv")
rgb, lbp = np.load(PREP / "test2018_rgb.npy", mmap_mode="r"), np.load(PREP / "test2018_lbp.npy", mmap_mode="r")
z = np.load(run_dir("main", "resnet50", "V0", 0) / "pred_test2018.npz")
pool = np.sort(z["idx"][(z["y"] == 0) & (z["prob"].argmax(1) == 0)])
sel = np.random.default_rng(2026).permutation(pool)[:6]
dev = torch.device("cuda")
c0, q0 = cams("resnet50", "V0", sel, rgb, lbp, dev); c4, q4 = cams("resnet50", "V4", sel, rgb, lbp, dev)
print("pool", len(pool), "sel", list(df.image[sel]), "V0", q0, "V4", q4)
fig, ax = plt.subplots(3, 6, figsize=(7.2, 3.9))
for j in range(6):
    im = rgb[sel[j]][16:240, 16:240]
    ax[0, j].imshow(im); ax[0, j].set_title(df.image[sel[j]], fontsize=6)
    for r, (c, p, v) in enumerate(((c0, q0, "V0"), (c4, q4, "V4")), 1):
        ax[r, j].imshow(im); h = ax[r, j].imshow(c[j], cmap="jet", alpha=.45, vmin=0, vmax=1)
        ax[r, j].set_title(f"{v}: {CLASSES[p[j]]}", fontsize=6)
for a in ax.flat:
    a.axis("off")
fig.subplots_adjust(left=.01, right=.92, top=.95, bottom=.01, wspace=.05, hspace=.15)
cb = fig.colorbar(h, cax=fig.add_axes([.935, .1, .013, .5])); cb.set_label("Normalised Grad-CAM", fontsize=7); cb.ax.tick_params(labelsize=6)
fig.savefig(FIG / "v21_gradcam_mel.png", dpi=300); plt.close(fig)
N["cam"] = {"pool": len(pool), "ids": list(df.image[sel]), "v0": [CLASSES[k] for k in q0], "v4": [CLASSES[k] for k in q4]}
(ROOT / "paper" / "numbers_v21.json").write_text(json.dumps(N, indent=1, default=float), encoding="utf-8")
