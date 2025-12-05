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


def compute_mean_spectrum(split_name, list_path, data_root, model, device):
    with open(list_path, "r") as f:
        samples = [
            os.path.join(data_root, "Catalogs", line.strip())
            for line in f
            if line.strip()
        ]

    dataset = ApplesHSIValidDataset(
        data_root=data_root,
        sample_list=samples,
        bgr2rgb=True,
    )

    if len(dataset) == 0:
        return None, None, None

    _, hsi_sample = dataset[0]
    bands = hsi_sample.shape[0]
    wavelengths = read_wavelengths(dataset.hdr_paths[0], bands)

    sum_gt = np.zeros(bands, dtype=np.float64)
    sum_pred = np.zeros(bands, dtype=np.float64)
    count = 0

    model.eval()
    with torch.no_grad():
        for idx in range(len(dataset)):
            rgb_clean, hsi_gt = dataset[idx]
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
    return wavelengths, mean_gt, mean_pred


def main():
    parser = argparse.ArgumentParser(
        description="Compute mean ROI spectra for train/valid/test splits"
    )
    parser.add_argument("--data_root", type=str, default="C:/Users/artem.chsherbakov/Documents/applejam/")
    parser.add_argument("--train_list", type=str, default="C:/Users/artem.chsherbakov/rgb_reconstruction/awan/train_list.txt")
    parser.add_argument("--valid_list", type=str, default="C:/Users/artem.chsherbakov/rgb_reconstruction/awan/valid_list.txt")
    parser.add_argument("--test_list", type=str, default="C:/Users/artem.chsherbakov/rgb_reconstruction/awan/test_list.txt")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/net_78epoch.pth",
    )
    args = parser.parse_args()

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    # Load model once
    # Use any split just to infer band count
    with open(args.train_list, "r") as f:
        tmp_samples = [
            os.path.join(args.data_root, "Catalogs", line.strip())
            for line in f
            if line.strip()
        ]
    tmp_ds = ApplesHSIValidDataset(
        data_root=args.data_root,
        sample_list=tmp_samples,
        bgr2rgb=True,
    )
    _, hsi_sample = tmp_ds[0]
    bands = hsi_sample.shape[0]

    model = model_generator("mst_plus_plus", None, out_channels=bands).to(device)
    if os.path.isfile(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)

    splits = [
        ("Train", args.train_list),
        ("Valid", args.valid_list),
        ("Test", args.test_list),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    for ax, (name, list_path) in zip(axes, splits):
        wavelengths, mean_gt, mean_pred = compute_mean_spectrum(
            name, list_path, args.data_root, model, device
        )
        if wavelengths is None:
            ax.set_title(f"{name} (no data)")
            continue
        ax.plot(wavelengths, mean_gt, label="GT (ROI mean)")
        ax.plot(wavelengths, mean_pred, label="Pred (ROI mean)")
        ax.set_ylabel("Reflectance")
        ax.set_ylim(
            0.0,
            max(
                1.2,
                float(mean_gt.max() * 1.05),
                float(mean_pred.max() * 1.05),
            ),
        )
        ax.set_title(f"{name} set")
        ax.grid(True)
        ax.legend()

    axes[-1].set_xlabel("Wavelength (nm)")

    plt.tight_layout()
    output_dir = "exp/mst_plus_plus_apples_hsi/visualizations"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "spectrum_train_valid_test_tue18nov.png")
    fig.savefig(output_path, dpi=150)


if __name__ == "__main__":
    main()


