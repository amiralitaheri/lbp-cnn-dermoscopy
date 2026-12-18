"""In-memory data and GPU augmentation. Geometric transforms are shared by the RGB image and its LBP
maps; photometric jitter touches RGB only (LBP is invariant to monotonic brightness changes)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import CROP, IMG_SIZE, LBP_BINS, PREP

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def load_split(name: str):
    """Returns (table, rgb uint8 (N,256,256,3), lbp uint8 (N,3,256,256)); arrays are cached in RAM."""
    df = pd.read_csv(PREP / f"{name}.csv")
    if name not in _CACHE:
        _CACHE[name] = (np.load(PREP / f"{name}_rgb.npy"), np.load(PREP / f"{name}_lbp.npy"))
    rgb, lbp = _CACHE[name]
    return df, rgb, lbp


def fetch(rgb: np.ndarray, lbp: np.ndarray, idx: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.from_numpy(rgb[idx]).pin_memory().to(device, non_blocking=True)
    l = torch.from_numpy(lbp[idx]).pin_memory().to(device, non_blocking=True)
    return r.permute(0, 3, 1, 2).float().div_(255), l.float()


def augment(rgb: torch.Tensor, lbp: torch.Tensor, train: bool, severity=None):
    """rgb (B,3,256,256) in [0,1], lbp (B,3,256,256) codes. Returns 224 px crops."""
    B, dev = rgb.shape[0], rgb.device
    if train:
        ang = torch.rand(B, device=dev) * 2 * math.pi
        scale = (0.8 + 0.4 * torch.rand(B, device=dev)) * (CROP / IMG_SIZE)
        flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        tx, ty = (torch.rand(2, B, device=dev) - 0.5) * 0.1
        cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
        theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                             torch.stack([sin * flip, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, (B, 3, CROP, CROP), align_corners=False)
        rgb = F.grid_sample(rgb, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        lbp = F.grid_sample(lbp, grid, mode="nearest", padding_mode="reflection", align_corners=False)
        # photometric jitter, RGB only
        b = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.4
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.4
        s = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.4
        rgb = rgb * b
        m = rgb.mean((1, 2, 3), keepdim=True)
        rgb = (rgb - m) * c + m
        g = rgb.mean(1, keepdim=True)
        rgb = ((rgb - g) * s + g).clamp_(0, 1)
    else:
        o = (IMG_SIZE - CROP) // 2
        rgb, lbp = rgb[..., o:o + CROP, o:o + CROP], lbp[..., o:o + CROP, o:o + CROP]
    return rgb, lbp


def make_input(variant: str, rgb: torch.Tensor, lbp: torch.Tensor) -> torch.Tensor:
    x = (rgb - MEAN.to(rgb.device)) / STD.to(rgb.device)
    lb = torch.stack([lbp[:, i] / (nb - 1) for i, nb in enumerate(LBP_BINS)], 1)   # [0,1]
    lb = (lb - 0.5) / 0.25
    if variant == "V1":
        return lb[:, :1].expand(-1, 3, -1, -1).contiguous()
    if variant == "V2":
        return torch.cat([x, lb[:, :1]], 1)
    if variant == "V3":
        return torch.cat([x, lb], 1)
    return x   # V0, V4


def balanced_epoch(y: np.ndarray, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
    """Class-balanced sampling with replacement; epoch length = number of training images."""
    counts = np.bincount(y, minlength=y.max() + 1)
    w = 1.0 / counts[y]
    return rng.choice(len(y), size=size or len(y), replace=True, p=w / w.sum())
