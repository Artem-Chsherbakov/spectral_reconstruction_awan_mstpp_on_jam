"""
Create a small toy dataset for testing training and evaluation locally.
Generates fake ENVI hyperspectral cubes and matching RGB images.
"""
import numpy as np
import os
from PIL import Image

def create_envi_files(dat_path, hdr_path, data, wavelengths=None):
    """Write ENVI format files (.dat and .hdr)"""
    bands, lines, samples = data.shape
    
    # Write binary data (BSQ interleave)
    data.astype(np.float32).tofile(dat_path)
    
    # Generate default wavelengths if not provided
    if wavelengths is None:
        wavelengths = np.linspace(400, 1000, bands)
    
    # Write header
    with open(hdr_path, 'w') as f:
        f.write("ENVI\n")
        f.write(f"samples = {samples}\n")
        f.write(f"lines = {lines}\n")
        f.write(f"bands = {bands}\n")
        f.write("data type = 4\n")  # float32
        f.write("interleave = BSQ\n")
        f.write("byte order = 0\n")
        f.write("wavelength = {\n")
        for i, w in enumerate(wavelengths):
            if i < len(wavelengths) - 1:
                f.write(f"  {w:.2f},\n")
            else:
                f.write(f"  {w:.2f}\n")
        f.write("}\n")

def create_toy_dataset(output_dir, n_train=3, n_valid=1, 
                       height=64, width=64, bands=204):
    """
    Create toy dataset with structure:
    output_dir/
      Catalogs/
        sample_001/
          results/
            REFLECTANCE_001.dat
            REFLECTANCE_001.hdr
            RGBSCENE_001.png
        ...
      train_list.txt
      valid_list.txt
    """
    os.makedirs(output_dir, exist_ok=True)
    catalogs_dir = os.path.join(output_dir, "Catalogs")
    os.makedirs(catalogs_dir, exist_ok=True)
    
    train_paths = []
    valid_paths = []
    
    total_samples = n_train + n_valid
    
    print(f"Creating toy dataset with {n_train} train + {n_valid} valid samples")
    print(f"Image size: {height}x{width}, Bands: {bands}")
    
    for i in range(total_samples):
        sample_id = f"{i+1:03d}"
        sample_dir = os.path.join(catalogs_dir, f"sample_{sample_id}", "results")
        os.makedirs(sample_dir, exist_ok=True)
        
        # Generate random HSI cube (bands, height, width)
        # Use smooth gradients + noise to make it somewhat realistic
        np.random.seed(i)
        base = np.random.rand(bands, 1, 1) * 0.5 + 0.25
        spatial = np.random.rand(1, height, width) * 0.3
        hsi_cube = base + spatial + np.random.rand(bands, height, width) * 0.1
        hsi_cube = hsi_cube.astype(np.float32)
        hsi_cube = np.clip(hsi_cube, 0, 1)
        
        # Save ENVI files
        dat_path = os.path.join(sample_dir, f"REFLECTANCE_{sample_id}.dat")
        hdr_path = os.path.join(sample_dir, f"REFLECTANCE_{sample_id}.hdr")
        create_envi_files(dat_path, hdr_path, hsi_cube)
        
        # Create RGB from bands [30, 100, 170] (or clamped if fewer bands)
        band_indices = [min(30, bands-1), min(100, bands-1), min(170, bands-1)]
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        for j, b in enumerate(band_indices):
            chan = hsi_cube[b]
            chan = (chan - chan.min()) / (chan.max() - chan.min() + 1e-8)
            rgb[:, :, j] = (chan * 255).astype(np.uint8)
        
        # Save RGB PNG
        rgb_path = os.path.join(sample_dir, f"RGBSCENE_{sample_id}.png")
        Image.fromarray(rgb).save(rgb_path)
        
        # Relative path for list files
        rel_path = f"sample_{sample_id}/results/REFLECTANCE_{sample_id}.dat"
        
        if i < n_train:
            train_paths.append(rel_path)
            print(f"  Train sample {i+1}/{n_train}: {sample_id}")
        else:
            valid_paths.append(rel_path)
            print(f"  Valid sample {i-n_train+1}/{n_valid}: {sample_id}")
    
    # Write train_list.txt
    train_list_path = os.path.join(output_dir, "train_list.txt")
    with open(train_list_path, 'w') as f:
        for p in train_paths:
            f.write(p + "\n")
    
    # Write valid_list.txt
    valid_list_path = os.path.join(output_dir, "valid_list.txt")
    with open(valid_list_path, 'w') as f:
        for p in valid_paths:
            f.write(p + "\n")
    
    print(f"\nDataset created at: {output_dir}")
    print(f"  train_list.txt: {len(train_paths)} samples")
    print(f"  valid_list.txt: {len(valid_paths)} samples")
    
    return output_dir

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create toy Apples_HSI dataset")
    parser.add_argument("--output", type=str, default="../Apples_HSI_toy", 
                        help="Output directory")
    parser.add_argument("--n_train", type=int, default=3, help="Number of train samples")
    parser.add_argument("--n_valid", type=int, default=1, help="Number of valid samples")
    parser.add_argument("--height", type=int, default=64, help="Image height")
    parser.add_argument("--width", type=int, default=64, help="Image width")
    parser.add_argument("--bands", type=int, default=204, help="Number of spectral bands")
    args = parser.parse_args()
    
    create_toy_dataset(
        args.output, 
        n_train=args.n_train, 
        n_valid=args.n_valid,
        height=args.height,
        width=args.width,
        bands=args.bands
    )

