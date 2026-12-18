"""Data preparation. Every step is skipped when its output already exists, so re-running resumes.

1. Unzip the official archives.
2. Build image tables: ham (development), test2018 (held-out), bcn (external, from ISIC 2019).
3. Resize to 256 px (short side, centre crop), compute rotation-invariant uniform LBP codes at
   3 scales and a perceptual hash, and store everything as .npy memmaps.
4. pHash duplicate audit: drop test/external images within 4 bits of a development image.
5. 5-fold StratifiedGroupKFold by lesion on HAM, plus a 10% lesion-grouped inner validation split.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import (CLASSES, EXTRACT, IMG_SIZE, LBP_SCALES, PREP, RAW,  # noqa: E402
                    atomic_write_json)

SEED = 42


# ---------------------------------------------------------------- 1. unzip
def unzip_all() -> None:
    for z in sorted(RAW.glob("*.zip")):
        dest = EXTRACT / z.stem
        done = dest / ".done"
        if done.exists():
            continue
        if not zipfile.is_zipfile(z):      # still downloading
            print(f"skip incomplete {z.name}", flush=True)
            continue
        print(f"unzip {z.name}", flush=True)
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)   # zipfile strips absolute paths and '..'
        done.write_text("ok")


def index_images(folder: Path) -> dict[str, Path]:
    return {p.stem: p for p in folder.rglob("*.jpg")}


# ---------------------------------------------------------------- 2. tables
def onehot_to_label(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].idxmax(axis=1)


def build_tables() -> dict[str, pd.DataFrame]:
    out = {}
    # HAM10000 = ISIC 2018 Task 3 training
    gt = pd.read_csv(next((EXTRACT / "ISIC2018_Task3_Training_GroundTruth").rglob("*.csv")))
    grp = pd.read_csv(RAW / "ISIC2018_Task3_Training_LesionGroupings.csv")
    ham = gt.assign(label=onehot_to_label(gt, CLASSES))[["image", "label"]]
    ham = ham.merge(grp[["image", "lesion_id"]], on="image", how="left")
    assert ham.lesion_id.notna().all(), "HAM image without lesion id"
    imgs = index_images(EXTRACT / "ISIC2018_Task3_Training_Input")
    ham["path"] = ham.image.map(lambda s: str(imgs[s]))
    out["ham"] = ham

    # ISIC 2018 Task 3 official test
    gt = pd.read_csv(next((EXTRACT / "ISIC2018_Task3_Test_GroundTruth").rglob("*.csv")))
    t = gt.assign(label=onehot_to_label(gt, CLASSES))[["image", "label"]]
    t["lesion_id"] = t.image            # no lesion ids published: each image its own group
    imgs = index_images(EXTRACT / "ISIC2018_Task3_Test_Input")
    t["path"] = t.image.map(lambda s: str(imgs[s]))
    out["test2018"] = t

    # BCN20000 part of ISIC 2019
    if not (EXTRACT / "ISIC_2019_Training_Input" / ".done").exists():
        print("ISIC 2019 not extracted yet: skipping bcn", flush=True)
        return _finish(out)
    gt = pd.read_csv(RAW / "ISIC_2019_Training_GroundTruth.csv")
    meta = pd.read_csv(RAW / "ISIC_2019_Training_Metadata.csv")
    cls19 = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]
    b = gt.assign(label=onehot_to_label(gt, cls19))[["image", "label"]]
    b = b.merge(meta[["image", "lesion_id"]], on="image", how="left")
    n_all = len(b)
    b = b[b.lesion_id.fillna("").str.startswith("BCN")]
    n_bcn = len(b)
    b = b[~b.image.isin(set(ham.image))]
    n_scc = int((b.label == "SCC").sum())
    b = b[~b.label.isin(["SCC", "UNK"])].copy()
    b["label"] = b.label.replace({"AK": "AKIEC"})
    imgs = index_images(EXTRACT / "ISIC_2019_Training_Input")
    b["path"] = b.image.map(lambda s: str(imgs[s]))
    out["bcn"] = b
    atomic_write_json(PREP / "bcn_selection.json",
                      {"isic2019_images": n_all, "bcn_lesion_prefix": n_bcn,
                       "scc_dropped": n_scc, "kept": len(b)})
    return _finish(out)


def _finish(out: dict) -> dict:
    for name, df in out.items():
        df = df.reset_index(drop=True)
        df["y"] = df.label.map(CLASSES.index).astype(int)
        out[name] = df
        print(name, len(df), df.label.value_counts().to_dict(), flush=True)
    return out


# ---------------------------------------------------------------- 3. images + LBP + hash
def _process(path: str):
    from PIL import Image
    import imagehash
    from skimage.feature import local_binary_pattern

    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = IMG_SIZE / min(w, h)
    im = im.resize((max(IMG_SIZE, round(w * s)), max(IMG_SIZE, round(h * s))), Image.LANCZOS)
    w, h = im.size
    l, t = (w - IMG_SIZE) // 2, (h - IMG_SIZE) // 2
    im = im.crop((l, t, l + IMG_SIZE, t + IMG_SIZE))
    rgb = np.asarray(im, dtype=np.uint8)
    gray = np.asarray(im.convert("L"), dtype=np.uint8)
    lbp = np.stack([local_binary_pattern(gray, P, R, method="uniform").astype(np.uint8)
                    for P, R in LBP_SCALES])
    ph = int(str(imagehash.phash(im)), 16)
    return rgb, lbp, ph


def build_arrays(name: str, df: pd.DataFrame, workers: int) -> None:
    done = PREP / f"{name}.done"
    if done.exists():
        return
    n = len(df)
    rgb = np.lib.format.open_memmap(PREP / f"{name}_rgb.npy", "w+", np.uint8, (n, IMG_SIZE, IMG_SIZE, 3))
    lbp = np.lib.format.open_memmap(PREP / f"{name}_lbp.npy", "w+", np.uint8, (n, 3, IMG_SIZE, IMG_SIZE))
    ph = np.zeros(n, dtype=np.uint64)
    with ProcessPoolExecutor(workers) as ex:
        for i, (r, l, h) in enumerate(ex.map(_process, df.path.tolist(), chunksize=32)):
            rgb[i], lbp[i], ph[i] = r, l, np.uint64(h)
            if i % 1000 == 0:
                print(f"{name}: {i}/{n}", flush=True)
    rgb.flush(); lbp.flush()
    del rgb, lbp
    np.save(PREP / f"{name}_phash.npy", ph)
    df.drop(columns=["path"]).to_csv(PREP / f"{name}.csv", index=False)
    done.write_text("ok")


# ---------------------------------------------------------------- 4. duplicate audit
def dedup(names, max_bits: int = 4) -> None:
    """Flags test/external images within max_bits of a HAM image. Writes <name>.ready when done:
    training runs evaluate on a split only once it is ready."""
    out = PREP / "duplicates.json"
    dev = np.load(PREP / "ham_phash.npy")
    report = json.loads(out.read_text()) if out.exists() else {}
    for name in names:
        if (PREP / f"{name}.ready").exists():
            continue
        q = np.load(PREP / f"{name}_phash.npy")
        mind = np.empty(len(q), dtype=np.int32)
        for s in range(0, len(q), 512):
            x = (q[s:s + 512, None] ^ dev[None, :])           # (b, n_dev) uint64
            d = np.unpackbits(x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8), axis=-1).sum(-1)
            mind[s:s + 512] = d.min(1)
        dup = mind <= max_bits
        df = pd.read_csv(PREP / f"{name}.csv")
        df["min_phash_dist_to_ham"] = mind
        df["is_dup"] = dup
        df.to_csv(PREP / f"{name}.csv", index=False)
        report[name] = {"n": int(len(q)), "removed": int(dup.sum()), "max_bits": max_bits}
        print(name, report[name], flush=True)
        atomic_write_json(out, report)
        (PREP / f"{name}.ready").write_text("ok")


# ---------------------------------------------------------------- 5. folds
def make_folds() -> None:
    out = PREP / "ham_folds.csv"
    if out.exists():
        return
    from sklearn.model_selection import StratifiedGroupKFold
    df = pd.read_csv(PREP / "ham.csv")
    df["fold"] = -1
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, te) in enumerate(sgk.split(df, df.y, df.lesion_id)):
        df.loc[te, "fold"] = k
    # inner validation: ~10% of the training lesions of each outer fold
    for k in range(5):
        col = f"inner_val_{k}"
        df[col] = False
        tr = df.index[df.fold != k]
        inner = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED + k)
        _, va = next(inner.split(df.loc[tr], df.y[tr], df.lesion_id[tr]))
        df.loc[tr[va], col] = True
    # check no lesion crosses folds
    assert df.groupby("lesion_id").fold.nunique().max() == 1
    df[["image", "lesion_id", "label", "y", "fold"] + [f"inner_val_{k}" for k in range(5)]].to_csv(out, index=False)
    print(df.groupby(["fold", "label"]).size().unstack(), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    unzip_all()
    tables = build_tables()
    for name, df in tables.items():
        build_arrays(name, df, a.workers)
    make_folds()
    dedup([n for n in tables if n != "ham"])
    if "bcn" in tables:
        print("PREPARE DONE", flush=True)


if __name__ == "__main__":
    main()
