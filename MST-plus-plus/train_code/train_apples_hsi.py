import torch
import torch.nn as nn
import argparse
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.autograd import Variable
from torch.cuda import amp
import os
import gc
import warnings
warnings.filterwarnings('ignore')
from apples_hsi_dataset import ApplesHSITrainDataset, ApplesHSIValidDataset
from architecture import *
from utils import AverageMeter, initialize_logger, save_checkpoint, record_loss, \
    time2file_name, Loss_MRAE, Loss_MRAE_custom, Loss_RMSE, Loss_PSNR
import datetime

parser = argparse.ArgumentParser(description="MST++ Training on Apples_HSI Dataset")
parser.add_argument('--method', type=str, default='mst_plus_plus')
parser.add_argument('--pretrained_model_path', type=str, default=None)
parser.add_argument("--batch_size", type=int, default=4, help="batch size")
parser.add_argument("--end_epoch", type=int, default=300, help="number of epochs")
parser.add_argument("--init_lr", type=float, default=5e-5, help="initial learning rate")
parser.add_argument("--keep_best_n", type=int, default=3, help="number of best checkpoints to keep")
parser.add_argument("--outf", type=str, default='./exp/mst_plus_plus_apples_hsi/', help='path log files')
parser.add_argument("--data_root", type=str, default='../Apples_HSI/')
parser.add_argument("--patch_size", type=int, default=128, help="patch size")
parser.add_argument("--stride", type=int, default=8, help="stride for patch extraction")
parser.add_argument("--gpu_id", type=str, default='0', help='GPU ID')
parser.add_argument("--train_list", type=str, default='../Apples_HSI/train_list.txt', help='path to train list')
parser.add_argument("--valid_list", type=str, default='../Apples_HSI/valid_list.txt', help='path to validation list')
parser.add_argument("--num_workers", type=int, default=4, help="number of data loading workers")
parser.add_argument("--grad_accum_steps", type=int, default=4, help="gradient accumulation steps (effective batch = batch_size * grad_accum_steps)")
parser.add_argument("--early_stop_patience", type=int, default=10, help="early stopping patience (epochs without improvement)")  # early stopping patience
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
    print(f"WARNING: CUDA not available, using CPU (very slow!)")
    print(f"{'='*60}\n")

# Load sample lists
print("\nLoading sample lists...")
with open(opt.train_list, 'r') as f:
    train_samples = [os.path.join(opt.data_root, "Catalogs", line.strip()) for line in f if line.strip()]
with open(opt.valid_list, 'r') as f:
    valid_samples = [os.path.join(opt.data_root, "Catalogs", line.strip()) for line in f if line.strip()]

print(f"Train samples: {len(train_samples)}")
print(f"Validation samples: {len(valid_samples)}")

# Print hyperparameters summary
print("\n" + "="*70)
print("HYPERPARAMETERS SUMMARY")
print("="*70)
print(f"Model: {opt.method}")
print(f"Batch size: {opt.batch_size}")
print(f"Gradient accumulation steps: {opt.grad_accum_steps}")
print(f"Effective batch size: {opt.batch_size * opt.grad_accum_steps}")
print(f"Epochs: {opt.end_epoch}")
print(f"Total iterations: {1000 * opt.end_epoch}")
print(f"Initial learning rate: {opt.init_lr}")
print(f"Patch size: {opt.patch_size}")
print(f"Stride: {opt.stride}")
print(f"Num workers: {opt.num_workers}")
print("Training loss: MRAE")
print(f"Early stopping patience: {opt.early_stop_patience} epochs")
print("="*70 + "\n")

# load dataset
print("\nLoading dataset ...")
train_data = ApplesHSITrainDataset(
    data_root=opt.data_root,
    sample_list=train_samples,
    crop_size=opt.patch_size,
    bgr2rgb=True,
    arg=True,
    stride=opt.stride
)
total_patches = len(train_data)
patches_per_image = total_patches // len(train_samples) if len(train_samples) > 0 else 0
print(f"Total patches available: {total_patches}")
print(f"Patches per image: ~{patches_per_image}")
print(f"Using {min(1000, total_patches)} patches per epoch")

val_data = ApplesHSIValidDataset(
    data_root=opt.data_root,
    sample_list=valid_samples,
    bgr2rgb=True
)
print("Validation set samples: ", len(val_data))

# Detect number of spectral bands from the dataset
rgb_sample, hsi_sample = train_data[0]
num_spectral_bands = hsi_sample.shape[0]
print(f"Detected {num_spectral_bands} spectral bands in the dataset")

# iterations
per_epoch_iteration = 1000
total_iteration = per_epoch_iteration * opt.end_epoch

# loss function
# Train with RMSE (robust to negatives); still report MRAE (eps) on val
criterion_train = Loss_RMSE()
criterion_mrae = Loss_MRAE_custom(eps=1e-6)
criterion_rmse = Loss_RMSE()
criterion_psnr = Loss_PSNR()

print(f"\nLoss Configuration:")
print(f"  Training loss: RMSE")
print(f"  Validation metrics: MRAE (eps=1e-6), RMSE, PSNR")

# model
pretrained_model_path = opt.pretrained_model_path
method = opt.method
model = model_generator(method, pretrained_model_path, out_channels=num_spectral_bands).to(device)
print('Parameters number is ', sum(param.numel() for param in model.parameters()))

# output path
date_time = str(datetime.datetime.now())
date_time = time2file_name(date_time)
opt.outf = opt.outf + date_time
if not os.path.exists(opt.outf):
    os.makedirs(opt.outf)

# Move loss functions to device
criterion_train.to(device)
criterion_mrae.to(device)
criterion_rmse.to(device)
criterion_psnr.to(device)

# Use DataParallel only for CUDA with multiple GPUs
if device.type == 'cuda' and torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
    print(f"Using {torch.cuda.device_count()} GPUs")

optimizer = optim.Adam(model.parameters(), lr=opt.init_lr, betas=(0.9, 0.999))
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iteration, eta_min=1e-6)

# logging
log_dir = os.path.join(opt.outf, 'train.log')
logger = initialize_logger(log_dir)

# CSV logging for metrics
metrics_csv_path = os.path.join(opt.outf, 'training_metrics.csv')
metrics_csv = open(metrics_csv_path, 'w')
metrics_csv.write('iteration,epoch,learning_rate,train_loss,train_mrae,train_rmse,val_mrae,val_rmse,val_psnr\n')
metrics_csv.flush()
print(f"Metrics will be logged to: {metrics_csv_path}")

# Resume
resume_file = opt.pretrained_model_path
if resume_file is not None:
    if os.path.isfile(resume_file):
        print("=> loading checkpoint '{}'".format(resume_file))
        checkpoint = torch.load(resume_file, map_location=device)
        start_epoch = checkpoint['epoch']
        iteration = checkpoint['iter']
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])

def main():
    cudnn.benchmark = True
    iteration = 0
    record_rmse_loss = 1000
    best_checkpoints = []  # store (rmse_loss, epoch, checkpoint_path)
    
    # early stopping state (RMSE-based)
    patience_counter = 0
    best_val_rmse = float('inf')
    
    # memory optimizations for large band counts
    torch.cuda.empty_cache()
    if hasattr(torch.cuda, 'memory_reserved'):
        print(f"Initial GPU memory reserved: {torch.cuda.memory_reserved(0)/1024**3:.2f} GB")
    
    optimizer.zero_grad()  # initialize gradients
    
    while iteration < total_iteration:
        model.train()
        losses = AverageMeter()
        train_mrae_meter = AverageMeter()
        train_rmse_meter = AverageMeter()
        train_loader = DataLoader(
            dataset=train_data,
            batch_size=opt.batch_size,
            shuffle=True,
            num_workers=opt.num_workers,
            pin_memory=True,
            drop_last=True
        )
        val_loader = DataLoader(
            dataset=val_data,
            batch_size=1,
            shuffle=False,
            num_workers=opt.num_workers,
            pin_memory=True
        )
        for i, (images, labels) in enumerate(train_loader):
            labels = labels.to(device)
            images = images.to(device)
            images = Variable(images)
            labels = Variable(labels)
            lr = optimizer.param_groups[0]['lr']
            
            # forward pass and loss (AMP disabled)
            with amp.autocast(enabled=False):
                output = model(images)
                loss = criterion_train(output, labels)
            # Scale loss for gradient accumulation
            loss = loss / opt.grad_accum_steps
            # guard against non-finite loss
            if not torch.isfinite(loss):
                print("Warning: non-finite loss encountered. Skipping batch.")
                optimizer.zero_grad(set_to_none=True)
                continue
            if device.type == 'cuda':
                if 'scaler' not in locals():
                    scaler = amp.GradScaler()
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # update train metrics (float32, no grad)
            with torch.no_grad():
                out_f = output.float()
                lab_f = labels.float()
                # report train MRAE and RMSE
                train_mrae_val = criterion_mrae(out_f, lab_f)
                train_rmse_val = criterion_rmse(out_f, lab_f)
                train_mrae_meter.update(train_mrae_val.detach().item())
                train_rmse_meter.update(train_rmse_val.detach().item())

            # step optimizer every grad_accum_steps
            if (i + 1) % opt.grad_accum_steps == 0:
                if device.type == 'cuda':
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                else:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            
            # unscale for logging and accumulate as float
            losses.update((loss * opt.grad_accum_steps).detach().float().item())
            iteration = iteration + 1
            
            if iteration % 20 == 0:
                print('[iter:%d/%d],lr=%.9f,train_losses.avg=%.9f'
                      % (iteration, total_iteration, lr, losses.avg))
            
            if iteration % 1000 == 0:
                # free memory before validation
                gc.collect()
                torch.cuda.empty_cache()
                
                mrae_loss, rmse_loss, psnr_loss = validate(val_loader, model)
                print(f'Validation - MRAE:{mrae_loss}, RMSE: {rmse_loss}, PSNR:{psnr_loss}')
                
                # log metrics to CSV
                epoch_num = iteration // 1000
                metrics_csv.write(
                    f'{iteration},{epoch_num},{lr:.9f},{losses.avg:.9f},'
                    f'{train_mrae_meter.avg:.9f},{train_rmse_meter.avg:.9f},'
                    f'{mrae_loss:.9f},{rmse_loss:.9f},{psnr_loss:.9f}\n'
                )
                metrics_csv.flush()
                
                # save checkpoint and manage best N checkpoints
                checkpoint_path = os.path.join(opt.outf, f'net_{epoch_num}epoch.pth')
                
                # always save current checkpoint
                save_checkpoint(opt.outf, epoch_num, iteration, model, optimizer)
                print(f'Checkpoint saved to {checkpoint_path}')
                
                # update best checkpoints by RMSE
                best_checkpoints.append((float(rmse_loss), epoch_num, checkpoint_path))
                best_checkpoints.sort(key=lambda x: x[0])  # Sort by RMSE (ascending)
                
                # keep only best N checkpoints
                if len(best_checkpoints) > opt.keep_best_n:
                    # remove worst checkpoint file
                    _, worst_epoch, worst_path = best_checkpoints.pop()
                    if os.path.exists(worst_path):
                        os.remove(worst_path)
                        print(f'Removed checkpoint: {worst_path}')
                
                # early stopping check (RMSE-based)
                if rmse_loss < best_val_rmse:
                    best_val_rmse = rmse_loss
                    patience_counter = 0
                    print(f'★ New best validation RMSE: {best_val_rmse:.6f}')
                else:
                    patience_counter += 1
                    print(f'No improvement. Patience: {patience_counter}/{opt.early_stop_patience}')
                
                if patience_counter >= opt.early_stop_patience:
                    print(f'\n{"="*60}')
                    print(f'Early stopping triggered!')
                    print(f'No improvement (RMSE) for {opt.early_stop_patience} consecutive validations')
                    print(f'Best validation RMSE: {best_val_rmse:.6f}')
                    print(f'{"="*60}\n')
                    break
                
                # track best RMSE for run summary
                if rmse_loss < record_rmse_loss:
                    record_rmse_loss = rmse_loss
                
                # print current best checkpoints (RMSE)
                print(f'Best {opt.keep_best_n} checkpoints (by RMSE):')
                for i, (rmse, ep, path) in enumerate(best_checkpoints):
                    print(f'  {i+1}. Epoch {ep}: RMSE={rmse:.6f}')
                
                # log losses and metrics
                print(" Iter[%06d], Epoch[%06d], learning rate : %.9f, Train Loss: %.9f, "
                      "Train MRAE: %.9f, Train RMSE: %.9f, Val MRAE: %.9f, Val RMSE: %.9f, Val PSNR: %.9f "
                      % (iteration, iteration//1000, lr, losses.avg, train_mrae_meter.avg, train_rmse_meter.avg, mrae_loss, rmse_loss, psnr_loss))
                logger.info(" Iter[%06d], Epoch[%06d], learning rate : %.9f, Train Loss: %.9f, Train MRAE: %.9f, Train RMSE: %.9f, Val MRAE: %.9f, "
                      "Val RMSE: %.9f, Val PSNR: %.9f " % (iteration, iteration//1000, lr, losses.avg, train_mrae_meter.avg, train_rmse_meter.avg, mrae_loss, rmse_loss, psnr_loss))
                
                # check total iteration limit after validation
                if iteration >= total_iteration:
                    break
    
    print(f"\n{'='*60}")
    print(f"Training completed!")
    print(f"Total iterations: {iteration}")
    print(f"Best RMSE: {record_rmse_loss:.6f}")
    print(f"{'='*60}\n")
    
    # close metrics CSV file
    metrics_csv.close()
    print(f"Training metrics saved to: {metrics_csv_path}")
    
    return 0

# validation loop
def validate(val_loader, model):
    model.eval()
    losses_mrae = AverageMeter()
    losses_rmse = AverageMeter()
    losses_psnr = AverageMeter()
    for i, (input, target) in enumerate(val_loader):
        input = input.to(device)
        target = target.to(device)
        with torch.no_grad():
            # compute output (AMP disabled for stability)
            with amp.autocast(enabled=False):
                output = model(input)
            # compute metrics in float32 for stability on the full image
            output = output.float()
            target = target.float()
            loss_mrae = criterion_mrae(output, target)
            loss_rmse = criterion_rmse(output, target)
            loss_psnr = criterion_psnr(output, target)
        # record loss
        losses_mrae.update(loss_mrae.data)
        losses_rmse.update(loss_rmse.data)
        losses_psnr.update(loss_psnr.data)
    return losses_mrae.avg, losses_rmse.avg, losses_psnr.avg

if __name__ == '__main__':
    main()
    print(torch.__version__)