"""Kill-and-resume check: python src/resume_test.py <epochs>; stops itself before the final evaluation
when RESUME_TEST_STOP_AFTER_TRAIN=1 so it can run before the external data exists."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train import Cfg, run  # noqa: E402

cfg = Cfg("effb0", "V4", 0, epochs=int(sys.argv[1]), warmup=1, max_steps=60, stage="resumetest")
run(cfg)
