"""
Test script to evaluate trained model on test set
"""
import torch
import torch.nn as nn
import argparse
from torch.utils.data import DataLoader
import os
import warnings
warnings.filterwarnings('ignore')
from apples_hsi_dataset import ApplesHSIValidDataset
from architecture import *
from utils import AverageMeter, Loss_MRAE_custom, Loss_RMSE, Loss_PSNR
import numpy as np

parser = argparse.ArgumentParser(description="Test MST++ on Apples_HSI Splits")
parser.add_argument('--method', type=str, default='mst_plus_plus')
parser.add_argument('--checkpoint', type=str, required=True, help='path to trained model checkpoint')
parser.add_argument("--data_root", type=str, default='../Apples_HSI/')
parser.add_argument("--train_list", type=str, default='../Apples_HSI/train_list.txt', help='path to train list')
parser.add_argument("--valid_list", type=str, default='../Apples_HSI/valid_list.txt', help='path to valid list')
parser.add_argument("--test_list", type=str, default='../Apples_HSI/test_list.txt', help='path to test list')
parser.add_argument("--gpu_id", type=str, default='0', help='GPU ID')
parser.add_argument("--num_workers", type=int, default=4, help="number of data loading workers")
opt = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id

# Detect and set device
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"\n{'='*60}")
    print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*60}\n")
else:
    device = torch.device('cpu')
    print(f"\n{'='*60}")
    print(f"⚠️  WARNING: CUDA not available, using CPU (very slow!)")
    print(f"{'='*60}\n")

# Load split sample lists
splits = {
    'train': opt.train_list,
    'valid': opt.valid_list,
    'test': opt.test_list,
}
split_to_samples = {}
for split_name, list_path in splits.items():
    print(f"Loading {split_name} samples...")
    with open(list_path, 'r') as f:
        samples = [os.path.join(opt.data_root, "Catalogs", line.strip()) for line in f if line.strip()]
    split_to_samples[split_name] = samples
    print(f"{split_name.capitalize()} samples: {len(samples)}")
    for i, sample in enumerate(samples[:10]):
        print(f"  {i+1}. {os.path.basename(sample)}")
    if len(samples) > 10:
        print(f"  ... and {len(samples) - 10} more")

# Build datasets per split
split_to_dataset = {}
for split_name, samples in split_to_samples.items():
    print(f"\nLoading {split_name} dataset...")
    ds = ApplesHSIValidDataset(
        data_root=opt.data_root,
        sample_list=samples,
        bgr2rgb=True
    )
    split_to_dataset[split_name] = ds
    print(f"{split_name.capitalize()} set samples: {len(ds)}")

# Detect number of spectral bands from the first available split
probe = None
for s in ['train', 'valid', 'test']:
    if len(split_to_dataset[s]) > 0:
        probe = split_to_dataset[s]
        break
if probe is not None:
    rgb_sample, hsi_sample = probe[0]
    num_spectral_bands = hsi_sample.shape[0]
    print(f"Detected {num_spectral_bands} spectral bands in the dataset")
else:
    print("ERROR: No samples found in any split!")
    exit(1)

# Load model
print(f"\nLoading model from: {opt.checkpoint}")
model = model_generator(opt.method, None, out_channels=num_spectral_bands).to(device)

# Load checkpoint
if os.path.isfile(opt.checkpoint):
    checkpoint = torch.load(opt.checkpoint, map_location=device)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}, iteration {checkpoint.get('iter', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded checkpoint (state dict only)")
else:
    print(f"ERROR: Checkpoint file not found: {opt.checkpoint}")
    exit(1)

print(f"Model parameters: {sum(param.numel() for param in model.parameters())}")

# Loss functions
criterion_mrae = Loss_MRAE_custom(eps=0.01).to(device)
criterion_rmse = Loss_RMSE().to(device)
criterion_psnr = Loss_PSNR().to(device)

def make_loader(ds):
    return DataLoader(
        dataset=ds,
        batch_size=1,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True
    )

def evaluate(loader, model, split_name):
    model.eval()
    losses_mrae = AverageMeter()
    losses_rmse = AverageMeter()
    losses_psnr = AverageMeter()
    
    results = []
    
    print(f"\n{'='*60}")
    print(f"Testing on {split_name} set...")
    print(f"{'='*60}\n")
    
    with torch.no_grad():
        for i, (input, target) in enumerate(loader):
            input = input.to(device)
            target = target.to(device)
            
            # Compute output on full image
            output = model(input)
            # Clamp output to valid range [0, 1]
            output = torch.clamp(output, 0, 1)
            
            # Compute metrics on the full image
            loss_mrae = criterion_mrae(output, target)
            loss_rmse = criterion_rmse(output, target)
            loss_psnr = criterion_psnr(output, target)
            
            # Record loss
            losses_mrae.update(loss_mrae.data)
            losses_rmse.update(loss_rmse.data)
            losses_psnr.update(loss_psnr.data)
            
            # Store individual results
            results.append({
                'sample_id': i,
                'mrae': loss_mrae.item(),
                'rmse': loss_rmse.item(),
                'psnr': loss_psnr.item()
            })
            
            print(f"Sample {i+1}/{len(loader)}: MRAE={loss_mrae:.6f}, RMSE={loss_rmse:.6f}, PSNR={loss_psnr:.6f}")
    
    return losses_mrae.avg, losses_rmse.avg, losses_psnr.avg, results

# Run test
print(f"\n{'='*70}")
print("STARTING EVALUATION ON TRAIN/VALID/TEST")
print(f"{'='*70}")

output_dir = os.path.dirname(opt.checkpoint)
for split_name in ['train', 'valid', 'test']:
    ds = split_to_dataset[split_name]
    if len(ds) == 0:
        print(f"Skipping {split_name}: no samples")
        continue
    loader = make_loader(ds)
    mrae_avg, rmse_avg, psnr_avg, results = evaluate(loader, model, split_name)

    print(f"\n{'='*70}")
    print(f"{split_name.upper()} RESULTS")
    print(f"{'='*70}")
    print(f"Average MRAE: {mrae_avg:.6f}")
    print(f"Average RMSE: {rmse_avg:.6f}")
    print(f"Average PSNR: {psnr_avg:.6f}")
    print(f"{'='*70}")

    results_file = os.path.join(output_dir, f'{split_name}_results.txt')
    with open(results_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write(f"{split_name.upper()} SET EVALUATION RESULTS\n")
        f.write("="*70 + "\n")
        f.write(f"Checkpoint: {opt.checkpoint}\n")
        f.write(f"{split_name.capitalize()} samples: {len(split_to_samples[split_name])}\n")
        f.write("\n")
        f.write("Individual Sample Results:\n")
        f.write("-"*70 + "\n")
        for r in results:
            f.write(f"Sample {r['sample_id']+1}: MRAE={r['mrae']:.6f}, RMSE={r['rmse']:.6f}, PSNR={r['psnr']:.6f}\n")
        f.write("-"*70 + "\n")
        f.write("\n")
        f.write("Average Results:\n")
        f.write(f"  Average MRAE: {mrae_avg:.6f}\n")
        f.write(f"  Average RMSE: {rmse_avg:.6f}\n")
        f.write(f"  Average PSNR: {psnr_avg:.6f}\n")
        f.write("="*70 + "\n")

    print(f"\nResults saved to: {results_file}")

print("\nEvaluation completed!")

