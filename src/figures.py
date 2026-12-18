"""All manuscript figures -> paper/figures_v2.3/ (Figure_1..4, Figure_S1, Figure_S2).

  python src/figures.py            # all figures (Figure_1 and Figure_S2 need the prepared images, S2 also the GPU)
  python src/figures.py --line     # line art only, from the tables in results/

Line art: vector PDF and EPS, plus a 600 dpi PNG. Photographic figures: PDF with vector labels, plus a 600 dpi PNG
and TIFF.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import CLASSES, PREP, RESULTS, ROOT

OUT = ROOT / "paper" / "figures_v2.3"
OUT.mkdir(parents=True, exist_ok=True)
BB = ["resnet50", "effb0", "convnext_t", "thesiscnn"]
BBN = {"resnet50": "ResNet-50", "effb0": "EfficientNet-B0", "convnext_t": "ConvNeXt-Tiny", "thesiscnn": "Scratch CNN"}
VN = {"V0": "V0 RGB", "V1": "V1 LBP only", "V2": "V2 early fusion", "V3": "V3 multi-scale early fusion", "V4": "V4 late fusion"}
COL = {"V0": "#4C72B0", "V1": "#B0B0B0", "V2": "#55A868", "V3": "#8172B3", "V4": "#DD8452"}
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})


def save_line(fig, name):
    for ext in ("pdf", "eps"):
        fig.savefig(OUT / f"{name}.{ext}")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    plt.close(fig)


def save_photo(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=600)
    fig.savefig(OUT / f"{name}.png", dpi=600)
    with Image.open(OUT / f"{name}.png") as im:
        im.convert("RGB").save(OUT / f"{name}.tif", compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)


led = pd.read_csv(RESULTS / "ledger.csv")
REV = RESULTS / "review"


def figure_2():
    """Cross-validated balanced accuracy, first repeat."""
    fig, ax = plt.subplots(figsize=(7.2, 3.1)); w = 0.16
    for k, v in enumerate(VN):
        d = [led[(led.stage == "main") & (led.backbone == b) & (led.variant == v)].cv_bacc.values for b in BB]
        assert all(len(x) == 5 for x in d)
        x0 = np.arange(4) + (k - 2) * w
        ax.bar(x0, [x.mean() for x in d], w, yerr=[x.std(ddof=1) for x in d], capsize=2, color=COL[v], label=VN[v],
               error_kw={"lw": 0.8})
        for x, y in zip(x0, d):
            ax.scatter(np.full(5, x), y, s=4, color="k", zorder=3, linewidths=0)
    ax.set_xticks(range(4)); ax.set_xticklabels([BBN[b] for b in BB], fontsize=8); ax.set_ylim(0, 0.85)
    ax.set_ylabel("Balanced accuracy (5-fold CV)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), columnspacing=1.2)
    fig.tight_layout(); save_line(fig, "Figure_2")


def figure_3():
    """Three training protocols: cross-validation and both test sets."""
    ca, en = pd.read_csv(REV / "cv_all.csv"), pd.read_csv(REV / "ensembles.csv")
    P3 = [("grouped", "Lesion-\ngrouped"), ("image", "Image-level\nsplit"), ("image_os", "Oversample,\nthen split")]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 3.2), sharey=True)
    for i, b in enumerate(BB):
        for v, ls in (("V0", "-"), ("V4", "--")):
            g = [ca[(ca.backbone == b) & (ca.variant == v) & (ca.protocol == p)].iloc[0] for p, _ in P3]
            ax[i].errorbar(range(3), [r.cv_bacc_mean for r in g], yerr=[r.cv_bacc_sd for r in g], marker="o", ms=4,
                           capsize=2, ls=ls, color="#4C72B0", label=f"Cross-validation, {VN[v]}")
            for s, sn, mk, col in (("test2018", "ISIC 2018 test", "^", "#DD8452"), ("bcn", "BCN20000", "s", "#7F7F7F")):
                h = [en[(en.backbone == b) & (en.variant == v) & (en.protocol == p) & (en.split == s)].bacc.iloc[0] for p, _ in P3]
                ax[i].plot(range(3), h, marker=mk, ms=3.5, ls=ls, color=col, label=f"{sn}, {VN[v]}")
        ax[i].set_xticks(range(3)); ax[i].set_xticklabels([n for _, n in P3], rotation=40)
        ax[i].set_title(BBN[b]); ax[i].set_ylim(0, 1.02)
    ax[0].set_ylabel("Balanced accuracy")
    hl = dict(zip(*reversed(ax[0].get_legend_handles_labels())))
    order = [f"{s}, {VN[v]}" for s in ("Cross-validation", "ISIC 2018 test", "BCN20000") for v in ("V0", "V4")]
    fig.legend([hl[o] for o in order], order, ncol=3, loc="upper center", handlelength=3.6)
    fig.tight_layout(rect=(0, 0, 1, .89)); save_line(fig, "Figure_3")


def figure_4():
    """Extra drop of V4 compared with V0 under corruption."""
    rc = pd.read_csv(REV / "robustness_ci.csv"); kinds = ["brightness", "gamma", "contrast", "blur", "jpeg", "all"]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    for i, b in enumerate(BB):
        g = rc[rc.backbone == b].set_index("corruption").loc[kinds]
        m = g.extra_drop_V4_minus_V0.values * 100
        ax[i].bar(range(6), m, 0.65, color=[COL["V4"]] * 5 + ["#7F7F7F"],
                  yerr=[m - g.ci_lo.values * 100, g.ci_hi.values * 100 - m], capsize=2, error_kw={"lw": .8})
        ax[i].axhline(0, color="k", lw=.6); ax[i].set_title(BBN[b]); ax[i].set_xticks(range(6))
        ax[i].set_xticklabels(["Brightness", "Gamma", "Contrast", "Blur", "JPEG", "Mean"], rotation=50, ha="right",
                              rotation_mode="anchor")
    ax[0].set_ylabel("Extra drop of V4 vs V0 (points)")
    fig.tight_layout(); save_line(fig, "Figure_4")


def figure_s1():
    """Learning curves on fold 1."""
    c = led[led.stage == "curves"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for i, b in enumerate(BB[:3]):
        for v, mk in (("V0", "o"), ("V4", "^")):
            g = c[(c.backbone == b) & (c.variant == v)].groupby("frac").test2018_bacc.agg(["mean", "std", "size"])
            assert (g["size"] == 3).all() and len(g) == 4
            ax[i].errorbar(g.index * 100, g["mean"], yerr=g["std"], marker=mk, ms=3.5, capsize=2, color=COL[v], label=VN[v])
        ax[i].set_xscale("log"); ax[i].set_xticks([10, 25, 50, 100]); ax[i].set_xticklabels(["10", "25", "50", "100"])
        ax[i].minorticks_off(); ax[i].set_title(BBN[b]); ax[i].set_xlabel("Training lesions (%)")
    ax[0].set_ylabel("Balanced accuracy\n(ISIC 2018 test)"); ax[0].legend()
    fig.tight_layout(); save_line(fig, "Figure_S1")


def figure_1():
    """Example lesions and their LBP maps."""
    rgb, lbp = np.load(PREP / "ham_rgb.npy", mmap_mode="r"), np.load(PREP / "ham_lbp.npy", mmap_mode="r")
    ham = pd.read_csv(PREP / "ham.csv")
    fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.6))
    for i, c in enumerate(("MEL", "NV", "BCC")):
        j = int(ham.index[ham.label == c][3])
        ax[i, 0].imshow(rgb[j], interpolation="none"); ax[i, 0].set_ylabel(c, fontsize=9)
        for s in range(3):
            ax[i, s + 1].imshow(lbp[j, s], cmap="gray", interpolation="none")
    for k, t in enumerate(("RGB (256 px)", "LBP (8, 1)", "LBP (16, 2)", "LBP (24, 3)")):
        ax[0, k].set_title(t)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
    fig.tight_layout(); save_photo(fig, "Figure_1")


def figure_s2():
    """Grad-CAM: six melanomas drawn once at random (seed 2026) from those the fold-1 V0 model classified correctly."""
    import torch
    from gradcam import cams
    from review_stats import run_dir
    df = pd.read_csv(PREP / "test2018.csv")
    rgb, lbp = np.load(PREP / "test2018_rgb.npy", mmap_mode="r"), np.load(PREP / "test2018_lbp.npy", mmap_mode="r")
    z = np.load(run_dir("main", "resnet50", "V0", 0) / "pred_test2018.npz")
    pool = np.sort(z["idx"][(z["y"] == 0) & (z["prob"].argmax(1) == 0)])
    sel = np.random.default_rng(2026).permutation(pool)[:6]
    dev = torch.device("cuda")
    maps = [(v, *cams("resnet50", v, sel, rgb, lbp, dev)) for v in ("V0", "V4")]
    print("S2 pool", len(pool), list(df.image[sel]), [[CLASSES[k] for k in p] for _, _, p in maps])
    fig, ax = plt.subplots(3, 6, figsize=(7.2, 4.0))
    cm = plt.get_cmap("jet")
    for j in range(6):
        im = rgb[sel[j]][16:240, 16:240] / 255.0
        ax[0, j].imshow(im, interpolation="none"); ax[0, j].set_title(df.image[sel[j]], fontsize=7)
        for r, (v, c, p) in enumerate(maps, 1):      # blended here, so no transparency is needed in the file
            ax[r, j].imshow(np.clip(.55 * im + .45 * cm(np.clip(c[j], 0, 1))[..., :3], 0, 1), interpolation="none")
            ax[r, j].set_title(f"{v}: {CLASSES[p[j]]}", fontsize=7)
    for a in ax.flat:
        a.axis("off")
    fig.subplots_adjust(left=.01, right=.905, top=.95, bottom=.01, wspace=.05, hspace=.15)
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), cm), cax=fig.add_axes([.92, .1, .013, .5]))
    cb.set_label("Normalised Grad-CAM", fontsize=7)
    save_photo(fig, "Figure_S2")


if __name__ == "__main__":
    for f in (figure_2, figure_3, figure_4, figure_s1) + (() if "--line" in sys.argv else (figure_1, figure_s2)):
        f(); print("wrote", f.__name__, flush=True)
