# MST++ on Apples_HSI

This repository is based on [MST-plus-plus](https://github.com/caiyuanhao1998/MST-plus-plus) and adapted for training and evaluation on the [Apples_HSI](https://huggingface.co/datasets/issai/Apples_HSI) dataset.

## Results on Apples_HSI Test Set

| Method | MRAE | RMSE | PSNR |
|:------:|:----:|:----:|:----:|
| MST++ | 0.0876 | 0.0517 | 8.42 |

Pretrained checkpoint and training logs: [artur-muratov/mst-plus-plus-apples-hsi](https://huggingface.co/artur-muratov/mst-plus-plus-apples-hsi)

## 1. Environment Setup

Install PyTorch first (adjust CUDA version as needed):

```shell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Then install other dependencies:

```shell
cd MST-plus-plus
pip install -r requirements.txt
```

## 2. Dataset Setup

Download the [Apples_HSI](https://huggingface.co/datasets/issai/Apples_HSI) dataset and place it so that the structure is:

```text
MST-plus-plus/
  train_code/
  Apples_HSI/
    Catalogs/
      sample_XXX/
        results/
          REFLECTANCE_XXX.dat
          REFLECTANCE_XXX.hdr
          RGBSCENE_XXX.png
      ...
    train_list.txt
    valid_list.txt
    test_list.txt
```

The `train_list.txt`, `valid_list.txt`, and `test_list.txt` files should contain relative paths to `REFLECTANCE_*.dat` files (one per line). Use the split files shared in the main project README.

### Quick Test with Toy Data

A small toy dataset is included in `Apples_HSI_toy/` for testing that the code runs correctly. **This should be replaced with the real [Apples_HSI](https://huggingface.co/datasets/issai/Apples_HSI) dataset for actual training and evaluation.**

To regenerate or customize the toy dataset:

```shell
cd MST-plus-plus/train_code
python create_toy_dataset.py --output ../Apples_HSI_toy --n_train 3 --n_valid 1
```

## 3. Download Pretrained Checkpoint

```shell
cd MST-plus-plus
python train_code/download_apples_checkpoint.py
```

This downloads the checkpoint to:

```text
train_code/exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/net_76epoch.pth
```

## 4. Training

To train MST++ from scratch:

```shell
cd MST-plus-plus/train_code
python train_apples_hsi.py \
  --method mst_plus_plus \
  --data_root ../Apples_HSI \
  --train_list ../Apples_HSI/train_list.txt \
  --valid_list ../Apples_HSI/valid_list.txt
```

With toy data:

```shell
python train_apples_hsi.py \
  --method mst_plus_plus \
  --data_root ../Apples_HSI_toy \
  --train_list ../Apples_HSI_toy/train_list.txt \
  --valid_list ../Apples_HSI_toy/valid_list.txt \
  --batch_size 1 \
  --patch_size 32 \
  --end_epoch 1
```

## 5. Evaluation

### Using train_apples_hsi.py (validation set)

```shell
cd MST-plus-plus/train_code
python train_apples_hsi.py \
  --method mst_plus_plus \
  --data_root ../Apples_HSI \
  --train_list ../Apples_HSI/train_list.txt \
  --valid_list ../Apples_HSI/valid_list.txt \
  --pretrained_model_path ./exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/net_76epoch.pth \
  --end_epoch 0
```

Setting `--end_epoch 0` runs only the evaluation loop.

### Using test_model.py (train/val/test splits)

```shell
cd MST-plus-plus/train_code
python test_model.py \
  --checkpoint ./exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/net_76epoch.pth \
  --data_root ../Apples_HSI \
  --train_list ../Apples_HSI/train_list.txt \
  --valid_list ../Apples_HSI/valid_list.txt \
  --test_list ../Apples_HSI/test_list.txt
```

## 6. Visualization

Visualize reconstructions on validation set:

```shell
cd MST-plus-plus/train_code
python visualize_reconstructions.py \
  --checkpoint ./exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/net_76epoch.pth \
  --data_root ../Apples_HSI \
  --valid_list ../Apples_HSI/valid_list.txt
```

Visualize training metrics from CSV log:

```shell
python visualize_training.py ./exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/training_metrics.csv
```

## Project Structure

```text
MST-plus-plus/
  README.md
  requirements.txt
  train_code/
    train_apples_hsi.py      # Main training script
    test_model.py            # Evaluation on train/val/test splits
    apples_hsi_dataset.py    # Dataset loader for Apples_HSI
    utils.py                 # Loss functions and utilities
    download_apples_checkpoint.py  # Download pretrained model
    create_toy_dataset.py    # Generate toy data for testing
    visualize_*.py           # Visualization scripts
    architecture/
      __init__.py
      MST_Plus_Plus.py       # MST++ model
    exp/
      mst_plus_plus_apples_hsi/
        2025_11_19_18_53_05/
          net_76epoch.pth    # Pretrained checkpoint
```
