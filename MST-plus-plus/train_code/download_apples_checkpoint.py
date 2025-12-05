from pathlib import Path

from huggingface_hub import hf_hub_download


def main():
    base_dir = Path(__file__).resolve().parent / "exp" / "mst_plus_plus_apples_hsi" / "2025_11_19_18_53_05"
    base_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        repo_id="artur-muratov/mst-plus-plus-apples-hsi",
        filename="net_76epoch.pth",
        local_dir=str(base_dir),
        local_dir_use_symlinks=False,
    )


if __name__ == "__main__":
    main()


