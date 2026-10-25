import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    "models/checkpoints/edema_mobilenetv3_v2/"
    "best_model.keras"
)

CSV_PATH = (
    "dataset/edema_processed/train.csv"
)

OUTPUT_PATH = (
    "edema_prediction_comparison.png"
)

THRESHOLD = 0.30


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("EDEMA MODEL VISUAL COMPARISON")
print("=" * 70)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("Loading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully.")

print("Input :", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("Loading dataset...")

generator = EdemaSegmentationGenerator(
    CSV_PATH,
    batch_size=1,
    shuffle=False,
    oversample_positive=False
)


# ============================================================
# SELECT KNOWN POSITIVE SAMPLE
# ============================================================

index = int(
    generator.positive_indices[0]
)

row = generator.df.iloc[index]

print()
print("Dataset index:", index)
print("Label:", row["label"])

print()
print("Image:")
print(row["image_path"])

print()
print("Mask:")
print(row["mask_path"])


# ============================================================
# LOAD IMAGE + MASK USING GENERATOR
# ============================================================

x, y_true = generator[index]

image = np.squeeze(x)
mask = np.squeeze(y_true)


# ============================================================
# PREDICTION
# ============================================================

print()
print("Running prediction...")

logits = model.predict(
    x,
    verbose=0
)

logits = np.squeeze(
    logits
)

prediction = tf.nn.sigmoid(
    logits
).numpy()


# ============================================================
# BINARY MASK
# ============================================================

binary_mask = (
    prediction >= THRESHOLD
).astype(np.float32)


# ============================================================
# STATISTICS
# ============================================================

true_pixels = int(
    np.sum(mask > 0.5)
)

predicted_pixels = int(
    np.sum(binary_mask)
)

print()
print("=" * 70)
print("PREDICTION STATISTICS")
print("=" * 70)

print()
print("Ground truth pixels :", true_pixels)
print("Predicted pixels    :", predicted_pixels)

print()
print("Probability minimum :", float(prediction.min()))
print("Probability maximum :", float(prediction.max()))
print("Probability mean    :", float(prediction.mean()))

print()
print("Threshold           :", THRESHOLD)


# ============================================================
# DICE
# ============================================================

intersection = np.sum(
    mask * binary_mask
)

dice = (
    2.0 * intersection + 1e-6
) / (
    np.sum(mask)
    +
    np.sum(binary_mask)
    +
    1e-6
)

print()
print("Binary Dice         :", float(dice))


# ============================================================
# IOU
# ============================================================

union = (
    np.sum(mask)
    +
    np.sum(binary_mask)
    -
    intersection
)

iou = (
    intersection + 1e-6
) / (
    union + 1e-6
)

print("Binary IoU          :", float(iou))


# ============================================================
# VISUALIZATION
# ============================================================

print()
print("Creating visualization...")


fig, axes = plt.subplots(
    1,
    4,
    figsize=(20, 5)
)


# ------------------------------------------------------------
# 1. ORIGINAL CT
# ------------------------------------------------------------

axes[0].imshow(
    image,
    cmap="gray"
)

axes[0].set_title(
    "Original CT"
)

axes[0].axis("off")


# ------------------------------------------------------------
# 2. GROUND TRUTH
# ------------------------------------------------------------

axes[1].imshow(
    mask,
    cmap="gray"
)

axes[1].set_title(
    "Ground Truth Edema"
)

axes[1].axis("off")


# ------------------------------------------------------------
# 3. PREDICTED MASK
# ------------------------------------------------------------

axes[2].imshow(
    binary_mask,
    cmap="gray"
)

axes[2].set_title(
    "Predicted Edema"
)

axes[2].axis("off")


# ------------------------------------------------------------
# 4. OVERLAY
# ------------------------------------------------------------

axes[3].imshow(
    image,
    cmap="gray"
)

axes[3].imshow(
    binary_mask,
    alpha=0.5,
    cmap="jet"
)

axes[3].set_title(
    "CT + Predicted Edema"
)

axes[3].axis("off")


plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("COMPARISON COMPLETE")
print("=" * 70)

print()
print("Saved:")
print(OUTPUT_PATH)

print()
print("Open the image with:")

print(
    "explorer.exe ."
)