"""Download Aegis-X model weights if missing (for Render / Docker deployments).

Usage:
    python scripts/download_models.py [--prefetch-clip]
"""

import argparse
import os
import shutil
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("AEGISX_MODEL_DIR") or os.getenv("AEGIS X_MODEL_DIR") or (ROOT_DIR / "models"))

MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
KAGGLE_DATASET = os.getenv("AEGISX_KAGGLE_DATASET", "gauravkumarjangid/aegis-pth")

EXPECTED_WEIGHTS = {
    "cnndetect_resnet50.pth": MODELS_DIR / "freqnet" / "cnndetect_resnet50.pth",
    "efficientnet_b4.pth": MODELS_DIR / "sbi" / "efficientnet_b4.pth",
    "xception_deepfake.pth": MODELS_DIR / "xception" / "xception_deepfake.pth",
    "probe.pth": MODELS_DIR / "univfd" / "probe.pth",
}


def ensure_mediapipe_model() -> None:
    target = MODELS_DIR / "face_landmarker.task"
    if target.exists() and target.stat().st_size > 0:
        print(f"[OK] MediaPipe model present: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading MediaPipe Face Landmarker -> {target}")
    urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, str(target))
    print(f"[OK] Downloaded {target}")


def ensure_pth_weights() -> None:
    missing = {name: dst for name, dst in EXPECTED_WEIGHTS.items() if not (dst.exists() and dst.stat().st_size > 0)}
    if not missing:
        print("[OK] All .pth model weights already present.")
        return

    print(f"[*] Missing weights: {list(missing.keys())}")

    # Option 1: Direct base URL if user hosts weights on S3/R2/HF/etc.
    base_url = os.getenv("AEGISX_MODEL_BASE_URL", "").strip().rstrip("/")
    if base_url:
        for filename, dst in missing.items():
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = f"{base_url}/{filename}"
            print(f"[*] Downloading {url} -> {dst}")
            urllib.request.urlretrieve(url, str(dst))
            print(f"[OK] Downloaded {dst}")
        return

    # Option 2: Kaggle dataset via kagglehub
    import kagglehub

    print(f"[*] Downloading dataset '{KAGGLE_DATASET}' via kagglehub...")
    try:
        dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except Exception as e:
        raise RuntimeError(
            f"Failed to download model weights from Kaggle '{KAGGLE_DATASET}': {e}. "
            "On Render, either: (1) set KAGGLE_USERNAME and KAGGLE_KEY env vars, "
            "(2) set AEGISX_MODEL_BASE_URL to a direct download base URL, or "
            "(3) attach a Render Persistent Disk at /app/models containing the weights."
        ) from e
    print(f"[OK] Dataset cached at {dataset_path}")

    for filename, dst in missing.items():
        matches = list(dataset_path.rglob(filename))
        if not matches:
            raise FileNotFoundError(f"Expected '{filename}' not found inside Kaggle dataset '{KAGGLE_DATASET}'")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(matches[0], dst)
        print(f"[OK] Installed {dst}")


def prefetch_clip() -> None:
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    print("[*] Prefetching openai/clip-vit-large-patch14 into HuggingFace cache...")
    CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
    CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14")
    print("[OK] CLIP backbone cached.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Aegis-X model weights")
    parser.add_argument("--prefetch-clip", action="store_true", help="Pre-cache CLIP-ViT-L/14 from HuggingFace")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_mediapipe_model()
    ensure_pth_weights()
    if args.prefetch_clip:
        prefetch_clip()
    print("[DONE] Model setup complete.")


if __name__ == "__main__":
    main()
