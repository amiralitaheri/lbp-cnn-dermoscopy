"""Parameter count, FLOPs and per-image inference time (GPU batch 1 and 64, CPU batch 1),
including LBP extraction (3 scales, scikit-image, CPU) for the variants that use LBP."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import CROP, LBP_SCALES, PREP, RESULTS  # noqa: E402
from models import BACKBONES, VARIANTS, Net, in_chans, lbp_histograms  # noqa: E402


def lbp_time(scales, n: int = 200) -> float:
    from skimage.feature import local_binary_pattern
    g = np.load(PREP / "test2018_rgb.npy", mmap_mode="r")[:n].mean(-1).astype(np.uint8)
    t = time.perf_counter()
    for im in g:
        for P, R in scales:
            local_binary_pattern(im, P, R, method="uniform")
    return (time.perf_counter() - t) / n * 1000


def timeit(fn, reps):
    for _ in range(3):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def main():
    from fvcore.nn import FlopCountAnalysis
    lbp_ms = {"V0": 0.0, "V1": lbp_time(LBP_SCALES[:1]), "V3": lbp_time(LBP_SCALES)}
    lbp_ms["V2"], lbp_ms["V4"] = lbp_ms["V1"], lbp_ms["V3"]
    rows = []
    for b in BACKBONES:
        for v in VARIANTS:
            m = Net(b, v, 7, pretrained=False).eval()
            x1 = torch.randn(1, in_chans(v), CROP, CROP)
            codes = torch.randint(0, 10, (1, 3, CROP, CROP))
            h1 = lbp_histograms(codes) if v == "V4" else None
            fl = FlopCountAnalysis(m, (x1, h1) if h1 is not None else (x1,))
            fl.unsupported_ops_warnings(False); fl.uncalled_modules_warnings(False)
            r = {"backbone": b, "variant": v, "params_M": sum(p.numel() for p in m.parameters()) / 1e6,
                 "GFLOPs": fl.total() / 1e9}
            with torch.no_grad():
                torch.set_num_threads(8)
                r["cpu_ms_b1"] = timeit(lambda: m(x1, h1), 20)
                mg = m.cuda().to(memory_format=torch.channels_last)
                xg = x1.cuda().contiguous(memory_format=torch.channels_last)
                hg = h1.cuda() if h1 is not None else None
                x64 = torch.randn(64, in_chans(v), CROP, CROP, device="cuda").contiguous(memory_format=torch.channels_last)
                h64 = hg.expand(64, -1) if hg is not None else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    r["gpu_ms_b1"] = timeit(lambda: mg(xg, hg), 50)
                    r["gpu_ms_per_img_b64"] = timeit(lambda: mg(x64, h64), 20) / 64
            r["lbp_cpu_ms"] = lbp_ms[v]
            r["total_cpu_ms_b1"] = r["cpu_ms_b1"] + r["lbp_cpu_ms"]
            rows.append(r)
            print(r, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "cost.csv", index=False)


if __name__ == "__main__":
    main()
