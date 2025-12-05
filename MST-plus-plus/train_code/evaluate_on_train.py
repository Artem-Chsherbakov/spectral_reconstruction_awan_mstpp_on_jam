"""
Evaluate trained model on training set to check training MRAE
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

parser = argparse.ArgumentParser(description="Evaluate MST++ on Training Set")
parser.add_argument('--method', type=str, default='mst_plus_plus')
parser.add_argument('--checkpoint', type=str, default='C:/Users/artem.chsherbakov/rgb_reconstruction/MST-plus-plus/train_code/exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/net_76epoch.pth')
parser.add_argument("--data_root", type=str, default='C:/Users/artem.chsherbakov/Documents/applejam/')
parser.add_argument("--train_list", type=str, default="C:/Users/artem.chsherbakov/rgb_reconstruction/awan/test_list.txt", help='path to train list')
parser.add_argument("--gpu_id", type=str, default='0', help='GPU ID')
parser.add_argument("--num_workers", type=int, default=0, help="number of data loading workers")
parser.add_argument("--num_samples", type=int, default=None, help="number of training samples to evaluate (default: all)")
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

# Load training samples
print("Loading training samples...")
with open(opt.train_list, 'r') as f:
    train_samples = [os.path.join(opt.data_root, "Catalogs", line.strip()) for line in f if line.strip()]

if opt.num_samples is not None:
    train_samples = train_samples[:opt.num_samples]
    print(f"Evaluating on first {opt.num_samples} training samples")
else:
    print(f"Evaluating on all {len(train_samples)} training samples")

for i, sample in enumerate(train_samples[:5]):
    print(f"  {i+1}. {os.path.basename(sample)}")
if len(train_samples) > 5:
    print(f"  ... and {len(train_samples) - 5} more")

# Load training dataset (using validation-style loading - full images, no patches)
print("\nLoading training dataset (as full images)...")
train_data = ApplesHSIValidDataset(
    data_root=opt.data_root,
    sample_list=train_samples,
    bgr2rgb=True
)
print(f"Training set samples: {len(train_data)}")

# Detect number of spectral bands
if len(train_data) > 0:
    rgb_sample, hsi_sample = train_data[0]
    num_spectral_bands = hsi_sample.shape[0]
    print(f"Detected {num_spectral_bands} spectral bands in the dataset")
else:
    print("ERROR: No training samples found!")
    exit(1)

# Load model
print(f"\nLoading model from: {opt.checkpoint}")
model = model_generator(opt.method, None, out_channels=num_spectral_bands).to(device)

# Load checkpoint os.path.isfile(opt.checkpoint)
if True:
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

# Training dataloader
train_loader = DataLoader(
    dataset=train_data,
    batch_size=1,
    shuffle=False,
    num_workers=opt.num_workers,
    pin_memory=True
)

# Evaluation function
def evaluate(data_loader, model, dataset_name="Training"):
    model.eval()
    losses_mrae = AverageMeter()
    losses_rmse = AverageMeter()
    losses_psnr = AverageMeter()
    
    results = []
    
    print(f"\n{'='*60}")
    print(f"Evaluating on {dataset_name} set...")
    print(f"{'='*60}\n")
    
    with torch.no_grad():
        for i, (input, target) in enumerate(data_loader):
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
            
            if i < 10 or (i + 1) % 10 == 0:
                print(f"Sample {i+1}/{len(data_loader)}: MRAE={loss_mrae:.6f}, RMSE={loss_rmse:.6f}, PSNR={loss_psnr:.6f}")
    
    return losses_mrae.avg, losses_rmse.avg, losses_psnr.avg, results

# Run evaluation
print(f"\n{'='*70}")
print("STARTING TRAINING SET EVALUATION")
print(f"{'='*70}")

mrae_avg, rmse_avg, psnr_avg, results = evaluate(train_loader, model, "Training")

# Print results
print(f"\n{'='*70}")
print("TRAINING SET RESULTS")
print(f"{'='*70}")
print(f"Average MRAE: {mrae_avg:.6f}")
print(f"Average RMSE: {rmse_avg:.6f}")
print(f"Average PSNR: {psnr_avg:.6f}")
print(f"{'='*70}")

# Compute statistics
mrae_values = [r['mrae'] for r in results]
print(f"\nMRAE Statistics:")
print(f"  Min:    {min(mrae_values):.6f}")
print(f"  Max:    {max(mrae_values):.6f}")
print(f"  Median: {np.median(mrae_values):.6f}")
print(f"  Std:    {np.std(mrae_values):.6f}")

# Save results to file
output_dir = os.path.dirname(opt.checkpoint)
results_file = os.path.join(output_dir, 'train_set_results.txt')
with open(results_file, 'w') as f:
    f.write("="*70 + "\n")
    f.write("TRAINING SET EVALUATION RESULTS\n")
    f.write("="*70 + "\n")
    f.write(f"Checkpoint: {opt.checkpoint}\n")
    f.write(f"Training samples evaluated: {len(train_samples)}\n")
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
    f.write("\n")
    f.write("MRAE Statistics:\n")
    f.write(f"  Min:    {min(mrae_values):.6f}\n")
    f.write(f"  Max:    {max(mrae_values):.6f}\n")
    f.write(f"  Median: {np.median(mrae_values):.6f}\n")
    f.write(f"  Std:    {np.std(mrae_values):.6f}\n")
    f.write("="*70 + "\n")

print(f"\nResults saved to: {results_file}")
print("\nTraining set evaluation completed!")

