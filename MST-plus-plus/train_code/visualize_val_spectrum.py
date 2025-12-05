import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from apples_hsi_dataset import ApplesHSIValidDataset
from architecture import model_generator


def read_wavelengths(hdr_path, bands):
    wavelengths = []
    with open(hdr_path, "r") as f:
        lines = f.readlines()
    in_block = False
    for line in lines:
        s = line.strip()
        if s.startswith("wavelength"):
            in_block = True
            s = s[s.find("{") + 1 :].strip()
        if in_block:
            if "}" in s:
                s = s[: s.find("}")]
                parts = s.split(",")
                for p in parts:
                    p = p.strip()
                    if p:
                        wavelengths.append(float(p))
                break
            parts = s.split(",")
            for p in parts:
                p = p.strip()
                if p:
                    wavelengths.append(float(p))
    if len(wavelengths) != bands:
        wavelengths = list(range(bands))
    return np.array(wavelengths, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="C:/Users/artem.chsherbakov/Documents/applejam/")
    parser.add_argument("--valid_list", type=str, default="C:/Users/artem.chsherbakov/rgb_reconstruction/awan/test_list.txt")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/net_76epoch.pth",
    )
    args = parser.parse_args()

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    with open(args.valid_list, "r") as f:
        valid_samples = [
            os.path.join(args.data_root, "Catalogs", line.strip())
            for line in f
            if line.strip()
        ]

    val_data = ApplesHSIValidDataset(
        data_root=args.data_root, sample_list=valid_samples, bgr2rgb=True
    )

    _, hsi_sample = val_data[0]
    bands = hsi_sample.shape[0]
    wavelengths = read_wavelengths(val_data.hdr_paths[0], bands)

    model = model_generator("mst_plus_plus", None, out_channels=bands).to(device)
    if os.path.isfile(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
    model.eval()

    sum_gt = np.zeros(bands, dtype=np.float64)
    sum_pred = np.zeros(bands, dtype=np.float64)
    count = 0

    with torch.no_grad():
        for idx in range(len(val_data)):
            rgb_clean, hsi_gt = val_data[idx]
            rgb_t = torch.from_numpy(rgb_clean).unsqueeze(0).to(device)
            out = model(rgb_t)
            out = torch.clamp(out, 0, 1)
            hsi_pred = out.squeeze(0).cpu().numpy()

            hsi_gt_np = hsi_gt.astype(np.float32)
            hsi_pred_np = hsi_pred.astype(np.float32)

            intensity = hsi_gt_np.mean(axis=0)
            thr = 0.05 * intensity.max()
            mask = intensity > thr
            if mask.sum() == 0:
                mask = np.ones_like(intensity, dtype=bool)

            gt_roi = hsi_gt_np[:, mask]
            pred_roi = hsi_pred_np[:, mask]

            sum_gt += gt_roi.mean(axis=1)
            sum_pred += pred_roi.mean(axis=1)
            count += 1

    mean_gt = sum_gt / max(count, 1)
    mean_pred = sum_pred / max(count, 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(wavelengths, mean_gt, label="GT (ROI mean)")
    ax.plot(wavelengths, mean_pred, label="Pred (ROI mean)")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_ylim(0.0, max(1.2, mean_gt.max() * 1.05, mean_pred.max() * 1.05))
    ax.legend()
    ax.grid(True)

    output_dir = "exp/mst_plus_plus_apples_hsi/visualizations"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "val_roi_mean_spectrum.png")
    fig.savefig(output_path, dpi=150)


if __name__ == "__main__":
    main()











