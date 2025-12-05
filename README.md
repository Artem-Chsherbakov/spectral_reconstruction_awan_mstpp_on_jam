# Deliverables Overview

This folder contains three main components:

- `new_awan` — AWAN-based HSI reconstruction and evaluation.
- `rgb_models` — RGB-only regression baselines.
- `mean_hsi` — HSI tabular baselines on masked/region means.
- `MST-plus-plus` — MST++-based HSI reconstruction.

## Environment Setup

1) Create environment and install dependencies:
```bash
pip install -r requirements.txt
# recommended to install matching torch/torchvision build for CUDA
```

2) Expected data layout (place your data/checkpoints locally):
```
deliverables/
  new_awan/
    checkpoints/            # AWAN .pth (not in repo, available at https://huggingface.co/Artem8841/rgb_to_hsi_reconstruction_awan/commits/main)
    logs/                   # JSON training logs, in repo
    mask_and_rgb_apple_cultivars/  # masks and RGBs, not in repo, available at https://huggingface.co/Artem8841/rgb_to_hsi_reconstruction_awan/commits/main
    rgb_mask/               # split CSVs
    mask_and_rgb_apple_cultivars/  # masks and RGBs
  mean_hsi/
    *.csv                   # prediction/regression tables
```

## AWAN (new_awan)

- Code: `deliverables/new_awan/`
- Checkpoints (place locally, not tracked):
  - `checkpoints/awan_dirty_random_crop_240p_600ch_6b_nopsnl_20251202_031528.pth` (dirty, no PSNL)
- How to run:
  - Training: `python normalized_dirty_awan.py` - paths configured in file
  - Visualization: open `normalized_dirty_res_visualize.ipynb`
  - Evaluation pipeline: see `full_pipeline_evaluation.ipynb` and `final_full_pipeline.ipynb`
- Notes: masks expected in `mask_and_rgb_apple_cultivars/`; FX10 wavelengths/CSS in `fx10_wavelengths_204.npy` and `css_fx10_204.npy`.

## RGB Models (rgb_models)

- Code: `deliverables/rgb_models/` (`models_rgb.ipynb`, `models_rgb_triple.ipynb`)
- Data: RGB + masks from `rgb_mask/*.csv` and `mask_and_rgb_apple_cultivars/`
- How to run:
  - Open notebook, adjust `BASE_DIR` / `IMAGE_BASE_DIR`
  - Run cells to train/evaluate regression models (1D CNN, ResNet, U-Net variants)
- Checkpoints: not provided, trainign time on cude is below 30 minutes

## Mean HSI (mean_hsi)

- Code: `deliverables/mean_hsi/mean_hsi_regressor.ipynb`
- Data: precomputed CSVs (5x5 partition both gt and predicted available at https://huggingface.co/Artem8841/rgb_to_hsi_reconstruction_awan/commits/main)
- How to run:
  - Open notebook, point to the desired CSVs
  - Run experiments comparing 1D CNN, RNN, Transformer, Spectral Attention
- Checkpoints: not provided, training time on cuda is below 30 minutes

## MST-plus-plus

Different pipeline structure available at `deliverables/MST-plus-plus/` with its own README and LICENSE. Use its instructions for MST++ experiments.

