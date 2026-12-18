# LBP texture and modern CNNs for dermoscopic images

Code for a leakage-controlled study of whether local binary pattern (LBP) texture helps CNNs classify
dermoscopic skin lesion images. Models are trained on HAM10000 with lesion-grouped cross-validation and
tested on the ISIC 2018 Task 3 test set and on BCN20000.

## Variants

| Code | Input |
|---|---|
| V0 | RGB |
| V1 | LBP map only |
| V2 | RGB + one LBP channel (8, 1) |
| V3 | RGB + three LBP channels (8, 1), (16, 2), (24, 3) |
| V4 | RGB, with LBP histograms fused before the classifier |
| V4S | V4 with the histograms shuffled within the batch (capacity control) |

Backbones: `resnet50`, `effb0`, `convnext_t`, `thesiscnn` (small CNN trained from scratch) and
`resnet50tv` (ResNet-50 with torchvision weights).

## Setup

Python 3.12 and an NVIDIA GPU. The scripts were written for Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

`requirements-lock.txt` lists the exact package versions used. Set the `ISI_ROOT` environment variable to
keep data and runs outside this folder.

## Running the study

Every step skips finished work, and training resumes from the last finished epoch.

```powershell
powershell -File scripts\download.ps1            # official ISIC files, to data\raw
python src\prepare.py                            # 256 px images, LBP maps, duplicate audit, folds
powershell -File run_all.ps1 -Stage main         # 100 runs
python src\analyze.py                            # CV table, corrected t-tests, test-set ensembles
powershell -File followups.ps1                   # classical baselines, cost, robustness, Grad-CAM, learning curves
powershell -File run_all.ps1 -Stage review       # 150 runs: V4S, torchvision weights, leaky protocols, second CV repeat
python src\review_stats.py                       # equivalence tests, Holm correction, test-set metrics
python src\robust_ci.py                          # robustness confidence intervals
python src\paper_assets.py                       # numbers and figures, to paper\
python src\paper_v2_assets.py
python src\paper_v21_assets.py
python src\figures.py                          # the manuscript figures, to paper\figures_v2.3\
python src\retrain_check.py                      # optional: same-seed retraining of two models
```

## What is included

- `data/prepared/`: fold assignments for the main folds (`ham_folds.csv`), the second repeat (`_rep1`) and the
  two leaky protocols (`_image`, `_image_os`), plus image lists with the duplicate audit. No images.
- `results/`: score tables. `ledger.csv` has one row per training run.

Images, trained weights and per-image predictions are not in this repository.

## Reproducibility

- Seeds: 42 for the main folds and leaky splits, 43 for the second repeat, 0 for training (0, 1 and 2 for the
  learning curves), 0 and 1 for the bootstrap.
- The folds, and the statistics computed from saved predictions, reproduce exactly.
- GPU training was not run in deterministic mode, so retraining gives slightly different models. In a check on one
  fold, balanced accuracy moved by up to 2.1 points (`results/review/retrain_check.json`).

## Data sources

HAM10000 (Tschandl et al., 2018), the ISIC 2018 challenge (Codella et al., 2019) and BCN20000
(Hernández-Pérez et al., 2024), all from the [ISIC archive](https://www.isic-archive.com). The image IDs, lesion
IDs and labels in `data/prepared/` come from these datasets and remain under their licences.

## Licence

The code is released under the [MIT License](LICENSE). It does not cover the image IDs, lesion IDs and labels in
`data/prepared/`, which remain under the licences of the original datasets.
