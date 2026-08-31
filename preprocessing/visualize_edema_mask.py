import os
import pandas as pd
import numpy as np
import cv2

from PIL import Image


CSV_PATH = r"dataset\edema_processed\edema_labels.csv"

OUTPUT_DIR = r"dataset\edema_processed\visualization"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# Load labels
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

positive = df[df["label"] == 1]

print("Total positive edema slices:", len(positive))


# Select first positive slice
row = positive.iloc[0]

image_path = row["image_path"]
mask_path = row["mask_path"]

print()
print("Image:", image_path)
print("Mask :", mask_path)
print("Patient:", row["patient_id"])
print("Slice:", row["slice_id"])
print("Edema pixels:", row["edema_pixels"])


# --------------------------------------------------
# Load image
# --------------------------------------------------

image = np.array(
    Image.open(image_path).convert("L")
)


# --------------------------------------------------
# Load mask
# --------------------------------------------------

mask = np.array(
    Image.open(mask_path).convert("L")
)


# Binary mask
mask_binary = (mask > 0).astype(np.uint8)


# --------------------------------------------------
# Create overlay
# --------------------------------------------------

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_GRAY2RGB
)


# Create red overlay
overlay = image_rgb.copy()

overlay[mask_binary == 1] = [255, 0, 0]


# Blend original and overlay
result = cv2.addWeighted(
    image_rgb,
    0.7,
    overlay,
    0.3,
    0
)


# --------------------------------------------------
# Save
# --------------------------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "edema_mask_overlay.png"
)


cv2.imwrite(
    output_path,
    cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
)


# Save original and mask too

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "original.png"
    ),
    image
)

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "mask.png"
    ),
    mask
)


print()
print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Mask values:", np.unique(mask))
print("Non-zero pixels:", np.count_nonzero(mask))

print()
print("Visualization saved to:")
print(output_path)