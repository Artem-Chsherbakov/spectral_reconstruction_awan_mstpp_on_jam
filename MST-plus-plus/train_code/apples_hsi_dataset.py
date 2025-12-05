from torch.utils.data import Dataset
import numpy as np
import random
import cv2
import os
from collections import deque  # retained if future use; not required now

def read_envi_file(dat_path, hdr_path):
    """
    Read ENVI format hyperspectral data.
    
    Args:
        dat_path: Path to .dat file
        hdr_path: Path to .hdr file
        
    Returns:
        numpy array of shape (bands, lines, samples)
    """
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
        data = np.transpose(data, (1, 0, 2))  # Convert to (bands, lines, samples)
    elif interleave == 'BIP':  # Band Interleaved by Pixel
        data = data.reshape((lines_count, samples, bands))
        data = np.transpose(data, (2, 0, 1))  # Convert to (bands, lines, samples)
    
    return data.astype(np.float32)


class ApplesHSITrainDataset(Dataset):
    def __init__(self, data_root, sample_list, crop_size, arg=True, bgr2rgb=True, stride=8):
        """
        Dataset loader for Apples_HSI dataset with lazy loading.
        
        Args:
            data_root: Root directory of Apples_HSI dataset
            sample_list: List of sample paths
            crop_size: Size of crop patches
            arg: Whether to apply data augmentation
            bgr2rgb: Whether to convert BGR to RGB
            stride: Stride for patch extraction
        """
        self.crop_size = crop_size
        self.arg = arg
        self.stride = stride
        self.bgr2rgb = bgr2rgb
        self.data_root = data_root
        
        # Store only file paths for lazy loading
        self.dat_paths = []
        self.hdr_paths = []
        self.rgb_paths = []
        
        # Cache for loaded samples
        self.data_cache = {}
        # unlimited cache
        
        # Get image dimensions from first sample to calculate patches
        if len(sample_list) > 0:
            first_hdr = sample_list[0].replace('.dat', '.hdr')
            with open(first_hdr, 'r') as f:
                for line in f:
                    if line.startswith('samples'):
                        w = int(line.split('=')[1].strip())
                    elif line.startswith('lines'):
                        h = int(line.split('=')[1].strip())
        
        self.patch_per_line = (w - crop_size) // stride + 1
        self.patch_per_colum = (h - crop_size) // stride + 1
        self.patch_per_img = self.patch_per_line * self.patch_per_colum
        
        print(f"Loading Apples_HSI dataset from {data_root}")
        print(f"Number of samples: {len(sample_list)}")
        
        for i, dat_path in enumerate(sample_list):
            hdr_path = dat_path.replace('.dat', '.hdr')
            sample_id = os.path.basename(dat_path).replace('REFLECTANCE_', '').replace('.dat', '')
            rgb_path = dat_path.replace('.dat', '.png').replace('REFLECTANCE_', 'RGBSCENE_')
            
            if not os.path.exists(rgb_path):
                print(f"Warning: RGB image not found for {sample_id}, skipping...")
                continue
            
            self.dat_paths.append(dat_path)
            self.hdr_paths.append(hdr_path)
            self.rgb_paths.append(rgb_path)
            
            print(f'Sample {i+1}/{len(sample_list)} registered: {sample_id}, paths stored')
        
        self.img_num = len(self.dat_paths)
        self.length = self.patch_per_img * self.img_num
        print(f"Total patches: {self.length}")
        print(f"Memory-efficient lazy loading enabled!")

    def _load_sample(self, img_idx):
        hyper = read_envi_file(self.dat_paths[img_idx], self.hdr_paths[img_idx]).astype(np.float32)
        # Keep raw HSI (allow negatives), but sanitize non-finite values
        hyper = np.nan_to_num(hyper, nan=0.0, posinf=0.0, neginf=0.0)
        band_indices = [30, 100, 170]
        rgb_channels = []
        for b in band_indices:
            b_clamped = max(0, min(hyper.shape[0] - 1, b))
            chan = hyper[b_clamped]
            chan_min = chan.min()
            chan_max = chan.max()
            if chan_max > chan_min:
                chan = (chan - chan_min) / (chan_max - chan_min)
            else:
                chan = np.zeros_like(chan, dtype=np.float32)
            rgb_channels.append(chan.astype(np.float32))
        rgb = np.stack(rgb_channels, axis=0).astype(np.float32)

        return rgb, hyper
    
    def arguement(self, img, rotTimes, vFlip, hFlip):
        """Data augmentation: rotation and flipping"""
        # Random rotation
        for j in range(rotTimes):
            img = np.rot90(img.copy(), axes=(1, 2))
        # Random vertical Flip
        for j in range(vFlip):
            img = img[:, :, ::-1].copy()
        # Random horizontal Flip
        for j in range(hFlip):
            img = img[:, ::-1, :].copy()
        return img
    
    def __getitem__(self, idx):
        stride = self.stride
        crop_size = self.crop_size
        img_idx, patch_idx = idx // self.patch_per_img, idx % self.patch_per_img
        h_idx, w_idx = patch_idx // self.patch_per_line, patch_idx % self.patch_per_line
        
        # Lazy load: read data only when needed
        if img_idx not in self.data_cache:
            rgb, hyper = self._load_sample(img_idx)
            self.data_cache[img_idx] = (rgb, hyper)
        rgb, hyper = self.data_cache[img_idx]
        
        # Extract patch
        rgb = rgb[:, h_idx*stride:h_idx*stride+crop_size, w_idx*stride:w_idx*stride+crop_size]
        hyper = hyper[:, h_idx*stride:h_idx*stride+crop_size, w_idx*stride:w_idx*stride+crop_size]
        
        # Data augmentation
        if self.arg:
            rotTimes = random.randint(0, 3)
            vFlip = random.randint(0, 1)
            hFlip = random.randint(0, 1)
            rgb = self.arguement(rgb, rotTimes, vFlip, hFlip)
            hyper = self.arguement(hyper, rotTimes, vFlip, hFlip)
        
        return np.ascontiguousarray(rgb, dtype=np.float32), np.ascontiguousarray(hyper, dtype=np.float32)
    
    def __len__(self):
        return self.patch_per_img * self.img_num


class ApplesHSIValidDataset(Dataset):
    def __init__(self, data_root, sample_list, bgr2rgb=True):
        """
        Validation dataset loader for Apples_HSI dataset with lazy loading.
        
        Args:
            data_root: Root directory of Apples_HSI dataset
            sample_list: List of sample paths
            bgr2rgb: Whether to convert BGR to RGB
            train_dataset: Training dataset to get normalization stats from
        """
        self.bgr2rgb = bgr2rgb
        self.data_root = data_root
        
        # Store only file paths for lazy loading
        self.dat_paths = []
        self.hdr_paths = []
        self.rgb_paths = []
        self.data_cache = {}
        # unlimited cache
        
        print(f"Loading validation samples from {data_root}")
        print(f"Number of validation samples: {len(sample_list)}")
        
        # Register samples without loading
        for i, dat_path in enumerate(sample_list):
            hdr_path = dat_path.replace('.dat', '.hdr')
            sample_id = os.path.basename(dat_path).replace('REFLECTANCE_', '').replace('.dat', '')
            rgb_path = dat_path.replace('.dat', '.png').replace('REFLECTANCE_', 'RGBSCENE_')
            
            if not os.path.exists(rgb_path):
                print(f"Warning: RGB image not found for {sample_id}, skipping...")
                continue
            
            self.dat_paths.append(dat_path)
            self.hdr_paths.append(hdr_path)
            self.rgb_paths.append(rgb_path)
            
            print(f'Validation sample {i+1}/{len(sample_list)} registered: {sample_id}, paths stored')
        
        print(f"Memory-efficient lazy loading enabled!")

    def _load_sample(self, idx):
        hyper = read_envi_file(self.dat_paths[idx], self.hdr_paths[idx]).astype(np.float32)
        hyper = np.nan_to_num(hyper, nan=0.0, posinf=0.0, neginf=0.0)
        band_indices = [30, 100, 170]
        rgb_channels = []
        for b in band_indices:
            b_clamped = max(0, min(hyper.shape[0] - 1, b))
            chan = hyper[b_clamped]
            chan_min = chan.min()
            chan_max = chan.max()
            if chan_max > chan_min:
                chan = (chan - chan_min) / (chan_max - chan_min)
            else:
                chan = np.zeros_like(chan, dtype=np.float32)
            rgb_channels.append(chan.astype(np.float32))
        rgb = np.stack(rgb_channels, axis=0).astype(np.float32)

        return rgb, hyper
    
    def __getitem__(self, idx):
        # Lazy load and cache validation data
        if idx not in self.data_cache:
            rgb, hyper = self._load_sample(idx)
            self.data_cache[idx] = (rgb, hyper)
        rgb, hyper = self.data_cache[idx]
        return np.ascontiguousarray(rgb, dtype=np.float32), np.ascontiguousarray(hyper, dtype=np.float32)
    
    def __len__(self):
        return len(self.dat_paths)

