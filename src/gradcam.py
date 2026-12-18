"""Grad-CAM on the ISIC 2018 test set: 20 correct and 20 wrong cases per class (as judged by the V0
fold-0 model), shown for V0 and the chosen LBP variant side by side.
  python src/gradcam.py <backbone> <variant>"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import CLASSES, PREP, RESULTS, RUNS  # noqa: E402
from data import augment, make_input  # noqa: E402
from models import Net, lbp_histograms  # noqa: E402


def target_layer(net: Net, backbone: str):
    b = net.body
    return {"resnet50": lambda: b.layer4[-1], "effb0": lambda: b.conv_head,
            "convnext_t": lambda: b.stages[-1], "thesiscnn": lambda: b.features[-2]}[backbone]()


class Wrap(nn.Module):
    def __init__(self, net, hist):
        super().__init__(); self.net, self.hist = net, hist

    def forward(self, x):
        return self.net(x, self.hist)


def cams(backbone, variant, idx, rgb, lbp, dev):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    net = Net(backbone, variant, 7, pretrained=False).to(dev).eval()
    net.load_state_dict(torch.load(RUNS / "main" / f"{backbone}_{variant}_f0_s0" / "best.pt",
                                   map_location=dev, weights_only=True))
    out, preds = [], []
    for i in range(0, len(idx), 16):
        j = idx[i:i + 16]
        r = torch.from_numpy(rgb[j]).to(dev).permute(0, 3, 1, 2).float() / 255
        l = torch.from_numpy(lbp[j]).to(dev).float()
        r, l = augment(r, l, train=False)
        x = make_input(variant, r, l)
        h = lbp_histograms(l) if variant == "V4" else None
        w = Wrap(net, h)
        with torch.no_grad():
            p = w(x).argmax(1).cpu().numpy()
        with GradCAM(model=w, target_layers=[target_layer(net, backbone)]) as cam:
            out.append(cam(input_tensor=x, targets=[ClassifierOutputTarget(int(c)) for c in p]))
        preds.append(p)
    return np.concatenate(out), np.concatenate(preds)


def main(backbone: str, variant: str, n: int = 20):
    dev = torch.device("cuda")
    df = pd.read_csv(PREP / "test2018.csv")
    rgb, lbp = np.load(PREP / "test2018_rgb.npy"), np.load(PREP / "test2018_lbp.npy")
    z = np.load(RUNS / "main" / f"{backbone}_V0_f0_s0" / "pred_test2018.npz")
    pred = z["prob"].argmax(1)
    rng = np.random.default_rng(0)
    out = RESULTS / "gradcam" / f"{backbone}_V0_vs_{variant}"
    out.mkdir(parents=True, exist_ok=True)
    for c, name in enumerate(CLASSES):
        for kind, ok in (("correct", True), ("wrong", False)):
            m = (z["y"] == c) & ((pred == c) == ok)
            sel = z["idx"][m]
            if not len(sel):
                continue
            sel = np.sort(rng.choice(sel, min(n, len(sel)), replace=False))
            c0, p0 = cams(backbone, "V0", sel, rgb, lbp, dev)
            c1, p1 = cams(backbone, variant, sel, rgb, lbp, dev)
            k = len(sel)
            fig, ax = plt.subplots(3, k, figsize=(1.6 * k, 5.2), squeeze=False)
            for i in range(k):
                im = rgb[sel[i], 16:240, 16:240]
                ax[0, i].imshow(im); ax[0, i].set_title(df.image[sel[i]][-7:], fontsize=6)
                ax[1, i].imshow(im); ax[1, i].imshow(c0[i], cmap="jet", alpha=0.45)
                ax[1, i].set_title(f"V0: {CLASSES[p0[i]]}", fontsize=6)
                ax[2, i].imshow(im); ax[2, i].imshow(c1[i], cmap="jet", alpha=0.45)
                ax[2, i].set_title(f"{variant}: {CLASSES[p1[i]]}", fontsize=6)
            for a in ax.flat:
                a.axis("off")
            fig.suptitle(f"{backbone} | true {name} | V0 {kind}", fontsize=9)
            fig.tight_layout()
            fig.savefig(out / f"{name}_{kind}.png", dpi=150)
            plt.close(fig)
            print("saved", name, kind, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
