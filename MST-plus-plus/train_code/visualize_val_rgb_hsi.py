import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from apples_hsi_dataset import ApplesHSIValidDataset
from visualize_reconstructions import to_pseudo_rgb


def main():
    data_root = 'C:/Users/artem.chsherbakov/Documents/applejam/'
    valid_list_path = 'C:/Users/artem.chsherbakov/rgb_reconstruction/awan/valid_list.txt'

    with open(valid_list_path, 'r') as f:
        valid_samples = [os.path.join(data_root, "Catalogs", line.strip()) for line in f if line.strip()]

    val_data = ApplesHSIValidDataset(
        data_root=data_root,
        sample_list=valid_samples,
        bgr2rgb=True
    )

    n_show = 4
    if n_show == 0:
        return

    band_indices = [30, 100, 170]

    fig, axes = plt.subplots(2, n_show, figsize=(4 * n_show, 8))

    for idx in range(n_show):
        rgb, hsi_gt = val_data[idx]

        rgb_img = np.transpose(rgb.astype(np.float32), (1, 2, 0))
        rgb_img = np.clip(rgb_img, 0.0, 1.0)
        hsi_gt_np = hsi_gt.astype(np.float32)
        gt_rgb = to_pseudo_rgb(hsi_gt_np, band_indices)

        if n_show > 1:
            ax_row0 = axes[0, idx]
            ax_row1 = axes[1, idx]
        else:
            ax_row0 = axes[0]
            ax_row1 = axes[1]

        ax_row0.imshow(rgb_img)
        ax_row0.set_title(f'RGB #{idx}')
        ax_row0.axis('off')

        ax_row1.imshow(gt_rgb)
        ax_row1.set_title(f'HSI pseudo-RGB #{idx}')
        ax_row1.axis('off')

    plt.tight_layout()
    output_dir = 'exp/mst_plus_plus_apples_hsi/visualizations'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'valid_rgb_hsi_grid.png')
    fig.savefig(output_path, dpi=150)


if __name__ == '__main__':
    main()











