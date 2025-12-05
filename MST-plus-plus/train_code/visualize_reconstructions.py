import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import cv2

from apples_hsi_dataset import ApplesHSIValidDataset
from architecture import model_generator


def to_pseudo_rgb(hsi, band_indices):
    h, w = hsi.shape[1], hsi.shape[2]
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for i, b in enumerate(band_indices):
        b = max(0, min(hsi.shape[0] - 1, b))
        chan = hsi[b]
        chan_min = chan.min()
        chan_max = chan.max()
        if chan_max > chan_min:
            chan = (chan - chan_min) / (chan_max - chan_min)
        else:
            chan = np.zeros_like(chan)
        rgb[:, :, i] = chan
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb


def main():
    parser = argparse.ArgumentParser(description="Visualize MST++ reconstructions on Apples_HSI validation set")
    parser.add_argument("--data_root", type=str, default="C:/Users/artem.chsherbakov/Documents/applejam/")
    parser.add_argument("--valid_list", type=str, default="C:/Users/artem.chsherbakov/rgb_reconstruction/awan/valid_list.txt")
    parser.add_argument("--checkpoint", type=str,
                        default="exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/net_76epoch.pth")
    args = parser.parse_args()

    data_root = args.data_root
    valid_list_path = args.valid_list
    checkpoint_path = args.checkpoint

    device = torch.device('cuda:1')

    with open(valid_list_path, 'r') as f:
        valid_samples = [os.path.join(data_root, "Catalogs", line.strip()) for line in f if line.strip()]

    val_data = ApplesHSIValidDataset(
        data_root=data_root,
        sample_list=valid_samples,
        bgr2rgb=True
    )

    rgb_sample, hsi_sample = val_data[0]
    num_spectral_bands = hsi_sample.shape[0]

    model = model_generator('mst_plus_plus', None, out_channels=num_spectral_bands).to(device)
    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    model.eval()

    band_indices = [30, 100, 170]

    n_show = min(4, len(val_data))
    fig, axes = plt.subplots(4, n_show, figsize=(4 * n_show, 12))

    for idx in range(n_show):
        rgb_clean, hsi_gt = val_data[idx]
        rgb_t = torch.from_numpy(rgb_clean).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(rgb_t)
            output = torch.clamp(output, 0, 1)
        hsi_pred = output.squeeze(0).cpu().numpy()

        h, w = hsi_gt.shape[1], hsi_gt.shape[2]
        rgb_real = cv2.imread(val_data.rgb_paths[idx])
        if val_data.bgr2rgb:
            rgb_real = cv2.cvtColor(rgb_real, cv2.COLOR_BGR2RGB)
        rgb_real = np.float32(rgb_real)
        rgb_real = cv2.resize(rgb_real, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb_real_min = rgb_real.min()
        rgb_real_max = rgb_real.max()
        if rgb_real_max > rgb_real_min:
            rgb_real = (rgb_real - rgb_real_min) / (rgb_real_max - rgb_real_min)
        else:
            rgb_real = np.zeros_like(rgb_real, dtype=np.float32)

        rgb_clean_img = np.transpose(rgb_clean.astype(np.float32), (1, 2, 0))
        rgb_clean_img = np.clip(rgb_clean_img, 0.0, 1.0)
        hsi_gt_np = hsi_gt.astype(np.float32)
        gt_rgb = to_pseudo_rgb(hsi_gt_np, band_indices)
        pred_rgb = to_pseudo_rgb(hsi_pred, band_indices)

        if n_show > 1:
            ax_row0 = axes[0, idx]
            ax_row1 = axes[1, idx]
            ax_row2 = axes[2, idx]
            ax_row3 = axes[3, idx]
        else:
            ax_row0 = axes[0]
            ax_row1 = axes[1]
            ax_row2 = axes[2]
            ax_row3 = axes[3]

        ax_row0.imshow(rgb_real)
        ax_row0.set_title(f'RGB Real #{idx}')
        ax_row0.axis('off')

        ax_row1.imshow(rgb_clean_img)
        ax_row1.set_title(f'RGB Clean #{idx}')
        ax_row1.axis('off')

        ax_row2.imshow(gt_rgb)
        ax_row2.set_title(f'GT HSI #{idx}')
        ax_row2.axis('off')

        ax_row3.imshow(pred_rgb)
        ax_row3.set_title(f'Recon HSI #{idx}')
        ax_row3.axis('off')

    plt.tight_layout()
    output_dir = 'exp/mst_plus_plus_apples_hsi/visualizations'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'valid_recon_4x2.png')
    fig.savefig(output_path, dpi=150)


if __name__ == '__main__':
    main()


