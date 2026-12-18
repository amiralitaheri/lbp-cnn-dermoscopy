"""Shared paths and constants for the LBP + CNN study."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("ISI_ROOT", Path(__file__).resolve().parents[1]))
RAW = ROOT / "data" / "raw"
EXTRACT = ROOT / "data" / "extract"
PREP = ROOT / "data" / "prepared"      # 256 px images, LBP code maps, tables, folds
RUNS = ROOT / "runs"                   # one folder per training run (checkpoints, predictions)
RESULTS = ROOT / "results"             # ledger, summary tables, figures

CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
MALIGNANT = {"MEL", "BCC", "AKIEC"}
IMG_SIZE = 256        # stored size
CROP = 224            # network input
LBP_SCALES = [(8, 1), (16, 2), (24, 3)]   # (P, R); 'uniform' (riu2) codes are 0..P+1
LBP_BINS = [p + 2 for p, _ in LBP_SCALES]  # 10, 18, 26 -> 54 bins
SPLITS = ["ham", "test2018", "bcn"]

for _d in (RAW, EXTRACT, PREP, RUNS, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=float))
