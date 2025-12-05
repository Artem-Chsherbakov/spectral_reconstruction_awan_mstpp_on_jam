"""
Compute global normalization statistics across all training HSI data
"""
import numpy as np
import os
import sys
from glob import glob

def read_envi_file(dat_path, hdr_path):
    """Read ENVI format hyperspectral data"""
    # Parse header file
    with open(hdr_path, 'r') as f:
        lines = f.readlines()
    
    # Extract metadata
    samples = None
    lines_count = None
    bands = None
    data_type = None
    interleave = None
    
    for line in lines:
        line = line.strip()
        if line.startswith('samples'):
            samples = int(line.split('=')[1].strip())
        elif line.startswith('lines'):
            lines_count = int(line.split('=')[1].strip())
        elif line.startswith('bands'):
            bands = int(line.split('=')[1].strip())
        elif line.startswith('data type'):
            data_type = int(line.split('=')[1].strip())
        elif line.startswith('interleave'):
            interleave = line.split('=')[1].strip()
    
    # Map ENVI data type to numpy dtype
    dtype_map = {
        1: np.uint8,
        2: np.int16,
        3: np.int32,
        4: np.float32,
        5: np.float64,
        12: np.uint16,
        13: np.uint32,
    }
    
    dtype = dtype_map.get(data_type, np.float32)
    
    # Read binary data
    data = np.fromfile(dat_path, dtype=dtype)
    
    # Reshape based on interleave format
    if interleave == 'BSQ':  # Band Sequential
        data = data.reshape((bands, lines_count, samples))
    elif interleave == 'BIL':  # Band Interleaved by Line
        data = data.reshape((lines_count, bands, samples))
        data = np.transpose(data, (1, 0, 2))
    elif interleave == 'BIP':  # Band Interleaved by Pixel
        data = data.reshape((lines_count, samples, bands))
        data = np.transpose(data, (2, 0, 1))
    
    return data.astype(np.float32)


def compute_global_stats(data_root, train_list_path):
    """
    Compute global min, max, mean, std across all training HSI data
    """
    print("="*70)
    print("Computing Global Normalization Statistics")
    print("="*70)
    
    # Load train samples
    with open(train_list_path, 'r') as f:
        train_samples = [os.path.join(data_root, "Catalogs", line.strip()) for line in f if line.strip()]
    
    print(f"\nFound {len(train_samples)} training samples")
    
    # Collect statistics using Welford's online algorithm for numerical stability
    n = 0
    mean = 0.0
    M2 = 0.0
    global_min = float('inf')
    global_max = float('-inf')
    
    print("\nProcessing samples...")
    for i, dat_path in enumerate(train_samples):
        hdr_path = dat_path.replace('.dat', '.hdr')
        
        print(f"  {i+1}/{len(train_samples)}: {os.path.basename(dat_path)}...", end='')
        
        # Read HSI data
        hyper = read_envi_file(dat_path, hdr_path)
        
        # Update global min/max
        sample_min = hyper.min()
        sample_max = hyper.max()
        global_min = min(global_min, sample_min)
        global_max = max(global_max, sample_max)
        
        # Update running mean and variance (Welford's algorithm)
        for value in hyper.flatten():
            n += 1
            delta = value - mean
            mean += delta / n
            delta2 = value - mean
            M2 += delta * delta2
        
        print(f" min={sample_min:.4f}, max={sample_max:.4f}")
    
    # Compute final statistics
    variance = M2 / n if n > 1 else 0
    std = np.sqrt(variance)
    
    print("\n" + "="*70)
    print("GLOBAL STATISTICS (RAW DATA)")
    print("="*70)
    print(f"Global Min:  {global_min:.6f}")
    print(f"Global Max:  {global_max:.6f}")
    print(f"Global Mean: {mean:.6f}")
    print(f"Global Std:  {std:.6f}")
    print(f"Total values processed: {n:,}")
    print("="*70)
    
    # Save to file
    stats_file = os.path.join(os.path.dirname(train_list_path), 'normalization_stats.txt')
    with open(stats_file, 'w') as f:
        f.write("# Global normalization statistics for HSI training data\n")
        f.write("# Computed from all training samples\n")
        f.write(f"global_min={global_min:.10f}\n")
        f.write(f"global_max={global_max:.10f}\n")
        f.write(f"global_mean={mean:.10f}\n")
        f.write(f"global_std={std:.10f}\n")
        f.write(f"n_values={n}\n")
    
    print(f"\nStatistics saved to: {stats_file}")
    
    # Also save as numpy file for easy loading
    stats_npy = os.path.join(os.path.dirname(train_list_path), 'normalization_stats.npz')
    np.savez(stats_npy, 
             global_min=global_min, 
             global_max=global_max, 
             global_mean=mean, 
             global_std=std,
             n_values=n)
    print(f"Statistics saved to: {stats_npy}")
    
    print("\n" + "="*70)
    print("RECOMMENDED NORMALIZATION")
    print("="*70)
    print("Option 1 - Min-Max (0 to 1):")
    print(f"  normalized = (value - {global_min:.6f}) / {global_max - global_min:.6f}")
    print()
    print("Option 2 - Z-Score (mean=0, std=1) - RECOMMENDED:")
    print(f"  normalized = (value - {global_mean:.6f}) / {global_std:.6f}")
    print("="*70)
    
    return {
        'global_min': global_min,
        'global_max': global_max,
        'global_mean': mean,
        'global_std': std,
        'n_values': n
    }


if __name__ == '__main__':
    data_root = '../Apples_HSI/'
    train_list_path = '../Apples_HSI/train_list.txt'
    
    if len(sys.argv) > 1:
        data_root = sys.argv[1]
    if len(sys.argv) > 2:
        train_list_path = sys.argv[2]
    
    stats = compute_global_stats(data_root, train_list_path)
    
    print("\n✓ Done! Use these statistics in your dataset class for normalization.")

