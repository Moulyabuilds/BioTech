
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

# Dataset configuration
DATASET_DIR = Path("dataset/dataset_blood_group")
IMAGE_SIZE = (224, 224)

CLASSES = ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]


def preprocess_fingerprint(image_path):
    """Load and preprocess one fingerprint image."""

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)

        image = np.array(img, dtype=np.uint8)

    return image


def check_dataset():
    """Check dataset folders and count readable BMP images."""

    total = 0

    for class_name in CLASSES:
        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():
            print(f"Missing folder: {class_name}")
            continue

        files = list(class_dir.glob("*.BMP"))
        readable = 0

        for file_path in files:
            try:
                preprocess_fingerprint(file_path)
                readable += 1
            except Exception as error:
                print(f"Cannot read {file_path.name}: {error}")

        total += readable
        print(f"{class_name}: {readable} readable images")

    print(f"\nTotal readable images: {total}")


if __name__ == "__main__":
    check_dataset()
