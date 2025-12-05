"""
Test script to verify Apples_HSI dataset loading
"""
import sys
import os
import torch
from apples_hsi_dataset import ApplesHSITrainDataset, ApplesHSIValidDataset

# Detect device
if torch.cuda.is_available():
    device = torch.device('cuda')
    device_name = f"CUDA GPU: {torch.cuda.get_device_name(0)}"
else:
    device = torch.device('cpu')
    device_name = "CPU (CUDA not available)"

# Load sample lists
data_root = '../Apples_HSI/'
train_list_path = 'train_list.txt'
valid_list_path = 'valid_list.txt'
test_list_path = 'test_list.txt'

print("=" * 60)
print("Testing Apples_HSI Dataset Loading")
print("=" * 60)
print(f"Device: {device_name}")
print("=" * 60)

print("\n1. Loading sample lists...")
# Combine data_root with list file paths
train_list_full_path = os.path.join(data_root, train_list_path)
valid_list_full_path = os.path.join(data_root, valid_list_path)
test_list_full_path = os.path.join(data_root, test_list_path)

print(f"   Loading from: {data_root}")
with open(train_list_full_path, 'r') as f:
    train_samples = [os.path.join(data_root, "Catalogs", line.strip()) for line in f if line.strip()]
with open(valid_list_full_path, 'r') as f:
    valid_samples = [os.path.join(data_root, "Catalogs", line.strip()) for line in f if line.strip()]
with open(test_list_full_path, 'r') as f:
    test_samples = [os.path.join(data_root, "Catalogs", line.strip()) for line in f if line.strip()]

# Print first path to verify
print(f"\nExample path: {train_samples[0]}")

print(f"   Train samples: {len(train_samples)}")
print(f"   Validation samples: {len(valid_samples)}")
print(f"   Test samples: {len(test_samples)}")

print("\n2. Creating training dataset...")
try:
    train_data = ApplesHSITrainDataset(
        data_root=data_root,
        sample_list=train_samples,
        crop_size=128,
        bgr2rgb=True,
        arg=True,
        stride=8
    )
    print(f"   ✓ Training dataset created successfully")
    print(f"   Total training patches: {len(train_data)}")
    
    print("\n3. Testing training data loading...")
    rgb, hsi = train_data[0]
    print(f"   ✓ First training sample loaded")
    print(f"   RGB shape: {rgb.shape}")
    print(f"   HSI shape: {hsi.shape}")
    print(f"   RGB range: [{rgb.min():.4f}, {rgb.max():.4f}]")
    print(f"   HSI range: [{hsi.min():.4f}, {hsi.max():.4f}]")
    
except Exception as e:
    print(f"   ✗ Error loading training dataset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n4. Creating validation dataset...")
try:
    val_data = ApplesHSIValidDataset(
        data_root=data_root,
        sample_list=valid_samples,
        bgr2rgb=True
    )
    print(f"   ✓ Validation dataset created successfully")
    print(f"   Total validation samples: {len(val_data)}")
    
    print("\n5. Testing validation data loading...")
    rgb, hsi = val_data[0]
    print(f"   ✓ First validation sample loaded")
    print(f"   RGB shape: {rgb.shape}")
    print(f"   HSI shape: {hsi.shape}")
    print(f"   RGB range: [{rgb.min():.4f}, {rgb.max():.4f}]")
    print(f"   HSI range: [{hsi.min():.4f}, {hsi.max():.4f}]")
    
except Exception as e:
    print(f"   ✗ Error loading validation dataset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n6. Creating test dataset...")
try:
    test_data = ApplesHSIValidDataset(
        data_root=data_root,
        sample_list=test_samples,
        bgr2rgb=True
    )
    print(f"   ✓ Test dataset created successfully")
    print(f"   Total test samples: {len(test_data)}")
    
    print("\n7. Testing test data loading...")
    rgb, hsi = test_data[0]
    print(f"   ✓ First test sample loaded")
    print(f"   RGB shape: {rgb.shape}")
    print(f"   HSI shape: {hsi.shape}")
    print(f"   RGB range: [{rgb.min():.4f}, {rgb.max():.4f}]")
    print(f"   HSI range: [{hsi.min():.4f}, {hsi.max():.4f}]")
    
except Exception as e:
    print(f"   ✗ Error loading test dataset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ All tests passed! Dataset is ready for training.")
print("=" * 60)
print(f"\nDetected device: {device_name}")
print("\nYou can now start training with:")
print("  cd train_code")
print("  python train_apples_hsi.py --gpu_id 0")
print("\nThe training script will automatically use the best available device.")

