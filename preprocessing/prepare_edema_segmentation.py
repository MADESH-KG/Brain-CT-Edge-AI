"""
Prepare and validate the edema segmentation dataset.

This script:
1. Loads patient-level train/validation/test CSV files.
2. Reads CT images and corresponding edema masks.
3. Resizes images and masks to 224x224.
4. Normalizes CT images to [0, 1].
5. Converts masks to binary {0, 1}.
6. Verifies image-mask alignment.
7. Reports dataset statistics.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


# ============================================================
# Configuration
# ============================================================

IMAGE_SIZE = (224, 224)

DATASET_DIR = Path("dataset/edema_processed")

SPLITS = {
    "train": DATASET_DIR / "train.csv",
    "validation": DATASET_DIR / "validation.csv",
    "test": DATASET_DIR / "test.csv",
}


# ============================================================
# Image loading
# ============================================================

def load_image(image_path):
    """Load CT image, resize and normalize."""

    image = Image.open(image_path).convert("L")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image = np.asarray(image, dtype=np.float32)

    image = image / 255.0

    return image


# ============================================================
# Mask loading
# ============================================================

def load_mask(mask_path):
    """Load edema mask, resize and convert to binary."""

    mask = Image.open(mask_path).convert("L")

    # IMPORTANT:
    # Nearest-neighbor preserves binary mask boundaries.
    mask = mask.resize(
        IMAGE_SIZE,
        Image.Resampling.NEAREST
    )

    mask = np.asarray(mask, dtype=np.uint8)

    mask = (mask > 0).astype(np.uint8)

    return mask


# ============================================================
# Validate one sample
# ============================================================

def validate_sample(row):

    image_path = Path(str(row["image_path"]).replace("\\", "/"))
    mask_path = Path(str(row["mask_path"]).replace("\\", "/"))

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    if not mask_path.exists():
        raise FileNotFoundError(
            f"Mask not found:\n{mask_path}"
        )

    image = load_image(image_path)
    mask = load_mask(mask_path)

    return image, mask


# ============================================================
# Analyze split
# ============================================================

def analyze_split(split_name, csv_path):

    print()
    print("=" * 65)
    print(f"{split_name.upper()} SPLIT")
    print("=" * 65)

    df = pd.read_csv(csv_path)

    print("Rows:", len(df))
    print("Patients:", df["patient_id"].nunique())

    print()
    print("Original labels:")
    print(df["label"].value_counts().sort_index().to_string())

    # --------------------------------------------------------
    # Check patient IDs
    # --------------------------------------------------------

    if df["patient_id"].isna().any():
        raise ValueError(
            f"{split_name}: missing patient IDs found."
        )

    # --------------------------------------------------------
    # Check duplicate image paths
    # --------------------------------------------------------

    duplicate_images = df["image_path"].duplicated().sum()

    if duplicate_images:
        raise ValueError(
            f"{split_name}: {duplicate_images} duplicate image paths."
        )

    # --------------------------------------------------------
    # Validate first sample
    # --------------------------------------------------------

    sample = df.iloc[0]

    image, mask = validate_sample(sample)

    print()
    print("Sample validation:")
    print("Patient ID:", sample["patient_id"])
    print("Slice ID:", sample["slice_id"])
    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)
    print("Image min:", round(float(image.min()), 4))
    print("Image max:", round(float(image.max()), 4))
    print("Mask shape:", mask.shape)
    print("Mask dtype:", mask.dtype)
    print("Mask values:", np.unique(mask))
    print("Mask pixels:", int(mask.sum()))

    # --------------------------------------------------------
    # Validate multiple samples
    # --------------------------------------------------------

    sample_count = min(10, len(df))

    for i in range(sample_count):

        image, mask = validate_sample(df.iloc[i])

        if image.shape != IMAGE_SIZE:
            raise ValueError(
                f"Invalid image shape: {image.shape}"
            )

        if mask.shape != IMAGE_SIZE:
            raise ValueError(
                f"Invalid mask shape: {mask.shape}"
            )

        unique_mask_values = set(np.unique(mask).tolist())

        if not unique_mask_values.issubset({0, 1}):
            raise ValueError(
                f"Invalid mask values: {unique_mask_values}"
            )

    print()
    print(
        f"Validated {sample_count} image-mask pairs successfully."
    )

    return df


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 65)
    print("EDEMA SEGMENTATION DATASET VALIDATION")
    print("=" * 65)

    dataframes = {}

    for split_name, csv_path in SPLITS.items():

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing split file:\n{csv_path}"
            )

        dataframes[split_name] = analyze_split(
            split_name,
            csv_path
        )

    # ========================================================
    # Check patient leakage
    # ========================================================

    train_patients = set(
        dataframes["train"]["patient_id"]
    )

    validation_patients = set(
        dataframes["validation"]["patient_id"]
    )

    test_patients = set(
        dataframes["test"]["patient_id"]
    )

    train_val_overlap = train_patients & validation_patients
    train_test_overlap = train_patients & test_patients
    val_test_overlap = validation_patients & test_patients

    print()
    print("=" * 65)
    print("PATIENT LEAKAGE CHECK")
    print("=" * 65)

    print(
        "Train ∩ Validation:",
        len(train_val_overlap)
    )

    print(
        "Train ∩ Test:",
        len(train_test_overlap)
    )

    print(
        "Validation ∩ Test:",
        len(val_test_overlap)
    )

    if (
        train_val_overlap
        or train_test_overlap
        or val_test_overlap
    ):
        raise ValueError(
            "Patient leakage detected!"
        )

    print()
    print("PASS: No patient overlap detected.")

    # ========================================================
    # Final summary
    # ========================================================

    print()
    print("=" * 65)
    print("EDEMA SEGMENTATION PREPARATION COMPLETE")
    print("=" * 65)

    print()
    print("Train patients:", len(train_patients))
    print("Validation patients:", len(validation_patients))
    print("Test patients:", len(test_patients))

    print()
    print("Image size:", IMAGE_SIZE)
    print("Image range: [0, 1]")
    print("Mask values: {0, 1}")

    print()
    print("Dataset is ready for segmentation model development.")


if __name__ == "__main__":
    main()