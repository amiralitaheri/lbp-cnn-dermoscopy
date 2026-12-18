"""Backbones and the five ways of adding LBP (V0..V4)."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from common import CROP, LBP_BINS

BACKBONES = {
    "resnet50": "resnet50.a1_in1k",
    "effb0": "efficientnet_b0.ra_in1k",
    "convnext_t": "convnext_tiny.fb_in1k",
    "resnet50tv": "resnet50.tv_in1k",   # baseline check: torchvision-recipe weights
    "thesiscnn": None,       # the thesis's 3-block CNN, trained from scratch
}
VARIANTS = ["V0", "V1", "V2", "V3", "V4"]
# V4S: capacity control, same branch as V4 but each image gets the histogram of another image in its batch
HIST_VARIANTS = ("V4", "V4S")
GRID = 4                                  # V4 histogram grid (4x4 cells)
HIST_DIM = GRID * GRID * sum(LBP_BINS)    # 864


def in_chans(variant: str) -> int:
    return {"V0": 3, "V1": 3, "V2": 4, "V3": 6, "V4": 3, "V4S": 3}[variant]


class ThesisCNN(nn.Module):
    """Three conv blocks (32-64-128), BN, ReLU, max-pool, then global average pooling."""

    def __init__(self, in_chans: int = 3, num_classes: int = 0):
        super().__init__()
        layers, c = [], in_chans
        for w in (32, 64, 128):
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_features = c
        self.head = nn.Linear(c, num_classes) if num_classes else nn.Identity()

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


def _expand_first_conv(model: nn.Module, n_in: int) -> None:
    """Add input channels to the first conv; each new filter starts as the mean of the RGB filters."""
    name = model.pretrained_cfg["first_conv"]
    parent = model
    *path, last = name.split(".")
    for p in path:
        parent = getattr(parent, p)
    old: nn.Conv2d = getattr(parent, last)
    new = nn.Conv2d(n_in, old.out_channels, old.kernel_size, old.stride, old.padding,
                    old.dilation, old.groups, old.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = old.weight
        new.weight[:, 3:] = old.weight.mean(1, keepdim=True)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    setattr(parent, last, new)


class Net(nn.Module):
    def __init__(self, backbone: str, variant: str, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.variant = variant
        n_in = in_chans(variant)
        if backbone == "thesiscnn":
            self.body = ThesisCNN(n_in)
        else:
            self.body = timm.create_model(BACKBONES[backbone], pretrained=pretrained, num_classes=0)
            if n_in != 3:
                _expand_first_conv(self.body, n_in)
        f = self.body.num_features
        if variant in HIST_VARIANTS:
            self.hist = nn.Sequential(nn.LayerNorm(HIST_DIM), nn.Linear(HIST_DIM, 256), nn.GELU())
            f += 256
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(f, num_classes)

    def new_parameters(self):
        """Layers created here (not pretrained): higher learning rate."""
        mods = [self.fc] + ([self.hist] if self.variant in HIST_VARIANTS else [])
        return [p for m in mods for p in m.parameters()]

    def forward(self, x, hist=None):
        z = self.body(x)
        if self.variant in HIST_VARIANTS:
            z = torch.cat([z, self.hist(hist)], 1)
        return self.fc(self.drop(z))


def lbp_histograms(codes: torch.Tensor) -> torch.Tensor:
    """codes: (B, 3, H, W) integer LBP codes for the 3 scales -> (B, 864) per-cell normalised histograms."""
    B, S, H, W = codes.shape
    ch, cw = H // GRID, W // GRID
    codes = codes[:, :, :ch * GRID, :cw * GRID].long()
    cell = (torch.arange(GRID, device=codes.device).repeat_interleave(ch)[:, None] * GRID
            + torch.arange(GRID, device=codes.device).repeat_interleave(cw)[None, :])   # (H', W')
    out = []
    for s, nb in enumerate(LBP_BINS):
        idx = cell[None] * nb + codes[:, s].clamp_(0, nb - 1)                       # (B, H', W')
        idx = idx + torch.arange(B, device=codes.device)[:, None, None] * (GRID * GRID * nb)
        h = torch.bincount(idx.flatten(), minlength=B * GRID * GRID * nb).float()
        out.append(h.view(B, GRID * GRID * nb) / (ch * cw))
    return torch.cat(out, 1)


assert CROP % GRID == 0
