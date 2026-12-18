"""Retrains fold 1 of two RGB models with the original seed and compares them with the main-grid runs.
Shows how far GPU nondeterminism moves the scores -> results/review/retrain_check.json

  python src/retrain_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, RUNS, atomic_write_json  # noqa: E402
from train import Cfg, run  # noqa: E402

out = {}
for b in ("resnet50", "thesiscnn"):
    new = run(Cfg(b, "V0", 0, stage="repro"))
    old = json.loads((RUNS / Cfg(b, "V0", 0, stage="main").run_id / "metrics.json").read_text())
    out[b] = {s: {"orig": old[s]["bacc"], "rerun": new[s]["bacc"], "diff": new[s]["bacc"] - old[s]["bacc"]}
              for s in ("cv", "test2018", "bcn")}
atomic_write_json(RESULTS / "review" / "retrain_check.json", out)
print(json.dumps(out, indent=1))
