"""One training run, fully resumable.

A run folder holds:
  last.pt      full state after the latest finished epoch (model, optimizer, scheduler, AMP scaler,
               RNG states, epoch, best score, patience counter, history); written atomically
  best.pt      model weights of the best inner-validation epoch
  pred_*.npz   class probabilities of the best model on the outer fold, ISIC 2018 test and BCN20000
  metrics.json final metrics
  DONE         written last; a run with DONE is skipped on every later invocation
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import CLASSES, PREP, RUNS, atomic_write_json
from data import augment, balanced_epoch, fetch, load_split, make_input
from metrics import compute
from models import Net, lbp_histograms


@dataclass
class Cfg:
    backbone: str
    variant: str
    fold: int
    seed: int = 0
    frac: float = 1.0          # fraction of training lesions (learning curves)
    epochs: int = 30
    warmup: int = 2
    bs: int = 64
    lr_backbone: float = 1e-4
    lr_new: float = 1e-3
    wd: float = 0.05
    label_smoothing: float = 0.1
    patience: int = 10
    stage: str = "main"
    max_steps: int = 0         # >0 only for smoke tests
    protocol: str = "grouped"  # grouped | rep1 (second lesion-grouped CV) | image | image_os (leaky protocols)

    @property
    def run_id(self) -> str:
        s = f"{self.backbone}_{self.variant}_f{self.fold}_s{self.seed}"
        if self.frac < 1:
            s += f"_p{round(self.frac * 100):03d}"
        if self.protocol != "grouped":
            s += f"_{self.protocol}"
        return f"{self.stage}/{s}"


def _save_atomic(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state():
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def _set_rng_state(s):
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"].cpu())
    torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


def _seed_epoch(seed: int, epoch: int):
    s = seed * 10007 + epoch
    random.seed(s); np.random.seed(s % 2**32); torch.manual_seed(s)


def _batches(idx: np.ndarray, bs: int, rgb, lbp, dev):
    """Yields GPU batches, reading the next one from RAM in a background thread."""
    chunks = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(fetch, rgb, lbp, chunks[0], dev) if chunks else None
        for i, ch in enumerate(chunks):
            r, l = fut.result()
            if i + 1 < len(chunks):
                fut = ex.submit(fetch, rgb, lbp, chunks[i + 1], dev)
            yield ch, r, l


def _forward(model, variant, rgb, lbp):
    x = make_input(variant, rgb, lbp).contiguous(memory_format=torch.channels_last)
    hist = lbp_histograms(lbp) if variant in ("V4", "V4S") else None
    if variant == "V4S":   # break the image-histogram link, keep the histogram distribution
        hist = hist[torch.randperm(hist.shape[0], device=hist.device)]
    return model(x, hist)


@torch.no_grad()
def predict(model, variant, rgb, lbp, idx, dev, bs=128, corrupt=None) -> np.ndarray:
    model.eval()
    out = []
    for _, r, l in _batches(idx, bs, rgb, lbp, dev):
        if corrupt is not None:
            r, l = corrupt(r, l)
        r, l = augment(r, l, train=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(_forward(model, variant, r, l).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def split_indices(cfg: Cfg):
    k = cfg.fold
    if cfg.protocol != "grouped":
        from protocols import fold_table
        f = fold_table(cfg.protocol)        # rows may repeat HAM images (image_os); src = HAM row
        inner = f[f"inner_val_{k}"].values
        src = f.src.values
        return (src[(f.fold.values != k) & ~inner], src[inner], src[f.fold.values == k])
    folds = pd.read_csv(PREP / "ham_folds.csv")
    ham = pd.read_csv(PREP / "ham.csv")
    assert (folds.image.values == ham.image.values).all()
    inner = folds[f"inner_val_{k}"].values
    tr = np.where((folds.fold.values != k) & ~inner)[0]
    va = np.where(inner)[0]
    te = np.where(folds.fold.values == k)[0]
    if cfg.frac < 1:
        rng = np.random.default_rng([cfg.seed, k, round(cfg.frac * 1000)])
        les = folds.lesion_id.values[tr]
        # sample lesions per class so every class keeps roughly the same share
        keep = []
        for c in np.unique(folds.y.values[tr]):
            u = np.unique(les[folds.y.values[tr] == c])
            keep.extend(rng.choice(u, max(1, round(len(u) * cfg.frac)), replace=False))
        tr = tr[np.isin(les, keep)]
    return tr, va, te


def run(cfg: Cfg, log=print) -> dict:
    rd = RUNS / cfg.run_id
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "DONE").exists():
        return json.loads((rd / "metrics.json").read_text())
    atomic_write_json(rd / "config.json", asdict(cfg))
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ham, rgb, lbp = load_split("ham")
    y = ham.y.values
    tr, va, te = split_indices(cfg)

    torch.manual_seed(cfg.seed)
    model = Net(cfg.backbone, cfg.variant, len(CLASSES)).to(dev).to(memory_format=torch.channels_last)
    new = {id(p) for p in model.new_parameters()}
    lr_bb = cfg.lr_new if cfg.backbone == "thesiscnn" else cfg.lr_backbone
    groups = [{"params": [p for p in model.parameters() if id(p) not in new], "lr": lr_bb},
              {"params": model.new_parameters(), "lr": cfg.lr_new}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.wd)
    n_ep = len(np.unique(tr))                  # == len(tr) except for the oversampled protocol
    steps = math.ceil(n_ep / cfg.bs)
    total, warm = cfg.epochs * steps, cfg.warmup * steps

    def lam(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    scaler = torch.amp.GradScaler("cuda", enabled=False)   # bf16 autocast needs no loss scaling

    if (rd / "trained.json").exists():
        return finalize(cfg, model, log)
    state = {"epoch": -1, "best": -1.0, "best_epoch": -1, "since_best": 0, "history": []}
    if (rd / "last.pt").exists():
        ck = torch.load(rd / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        _set_rng_state(ck["rng"])
        state = ck["state"]
        log(f"[{cfg.run_id}] resumed after epoch {state['epoch']} (best {state['best']:.4f})")

    for ep in range(state["epoch"] + 1, cfg.epochs):
        if state["since_best"] >= cfg.patience:
            break
        t0 = time.time()
        _seed_epoch(cfg.seed, ep)
        order = tr[balanced_epoch(y[tr], np.random.default_rng([cfg.seed, ep]), n_ep)]
        model.train()
        tot, nb = 0.0, 0
        for ch, r, l in _batches(order, cfg.bs, rgb, lbp, dev):
            if len(ch) < 2:
                continue
            r, l = augment(r, l, train=True)
            yt = torch.from_numpy(y[ch]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(_forward(model, cfg.variant, r, l).float(), yt,
                                       label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); nb += 1
            if cfg.max_steps and nb >= cfg.max_steps:
                break
        pv = predict(model, cfg.variant, rgb, lbp, va, dev)
        m = compute(pv, y[va])
        improved = m["bacc"] > state["best"]
        if improved:
            state.update(best=m["bacc"], best_epoch=ep, since_best=0)
            _save_atomic(model.state_dict(), rd / "best.pt")
        else:
            state["since_best"] += 1
        state["epoch"] = ep
        state["history"].append({"epoch": ep, "loss": tot / max(nb, 1), "val_bacc": m["bacc"],
                                 "val_macro_f1": m["macro_f1"], "sec": time.time() - t0})
        _save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "scaler": scaler.state_dict(), "rng": _rng_state(), "state": state,
                      "cfg": asdict(cfg)}, rd / "last.pt")
        log(f"[{cfg.run_id}] ep {ep:02d} loss {tot / max(nb, 1):.4f} val_bacc {m['bacc']:.4f}"
            f"{' *' if improved else ''} {time.time() - t0:.0f}s")

    # ---- training finished: keep only the small part of the state needed for evaluation
    if not (rd / "trained.json").exists():
        atomic_write_json(rd / "trained.json", {"best_epoch": state["best_epoch"], "val_bacc": state["best"],
                                                "history": state["history"], "n_train": int(len(tr))})
        (rd / "last.pt").unlink(missing_ok=True)      # free disk; best.pt is kept
    return finalize(cfg, model, log)


def finalize(cfg: Cfg, model, log=print):
    """Evaluates the best weights on every split that is ready; each prediction file is written once.
    DONE is written only when all three splits are evaluated. Returns None while a split is pending."""
    rd = RUNS / cfg.run_id
    dev = torch.device("cuda")
    tr_info = json.loads((rd / "trained.json").read_text())
    loaded = False
    for split in ("cv", "test2018", "bcn"):
        f = rd / f"pred_{split}.npz"
        if f.exists():
            continue
        if split != "cv" and not (PREP / f"{split}.ready").exists():
            continue
        if not loaded:
            model.load_state_dict(torch.load(rd / "best.pt", map_location=dev, weights_only=True))
            loaded = True
        if split == "cv":
            df, r2, l2 = load_split("ham")
            keep = split_indices(cfg)[2]
        else:
            df, r2, l2 = load_split(split)
            keep = np.where(~df.is_dup.values)[0]
        p = predict(model, cfg.variant, r2, l2, keep, dev)
        tmp = rd / f"pred_{split}.tmp.npz"
        np.savez_compressed(tmp, prob=p, idx=keep, y=df.y.values[keep])
        os.replace(tmp, f)
    if not all((rd / f"pred_{s}.npz").exists() for s in ("cv", "test2018", "bcn")):
        log(f"[{cfg.run_id}] trained; waiting for external data before final evaluation")
        return None
    res = {"cfg": asdict(cfg), **tr_info}
    for split in ("cv", "test2018", "bcn"):
        z = np.load(rd / f"pred_{split}.npz")
        res[split] = compute(z["prob"], z["y"])
    atomic_write_json(rd / "metrics.json", res)
    (rd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return _done_log(cfg, res, log)


def _done_log(cfg, res, log):
    log(f"[{cfg.run_id}] DONE cv_bacc {res['cv']['bacc']:.4f} test2018 {res['test2018']['bacc']:.4f} "
        f"bcn {res['bcn']['bacc']:.4f}")
    return res
