"""
Test Brain CT image using trained MobileNetV3Small + U-Net edema model.

Input:
    JPG / JPEG / PNG CT image

Output:
    Edema probability map
    Binary edema mask
    CT + predicted edema overlay
"""

import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT
    /
    "models/checkpoints/edema_mobilenetv3/best_model.keras"
)

IMAGE_PATH = (
    PROJECT_ROOT
    /
    "test_ct.jpg"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    /
    "edema_prediction_result.png"
)

IMAGE_SIZE = (
    224,
    224
)

THRESHOLD = 0.5


# ============================================================
# PRINT CONFIGURATION
# ============================================================

print("=" * 70)
print("BRAIN CT EDEMA SEGMENTATION TEST")
print("=" * 70)

print()
print("Model:")
print(MODEL_PATH)

print()
print("Input CT:")
print(IMAGE_PATH)

print()
print("Output:")
print(OUTPUT_PATH)


# ============================================================
# CHECK FILES
# ============================================================

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )


if not IMAGE_PATH.exists():

    raise FileNotFoundError(
        f"CT image not found:\n{IMAGE_PATH}"
    )


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING MODEL")
print("=" * 70)

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

print()
print("Model loaded successfully")

print(
    "Model name:",
    model.name
)

print(
    "Input shape:",
    model.input_shape
)

print(
    "Output shape:",
    model.output_shape
)

print(
    "Parameters:",
    model.count_params()
)


# ============================================================
# LOAD CT IMAGE
# ============================================================

print()
print("=" * 70)
print("LOADING CT IMAGE")
print("=" * 70)

image = tf.keras.utils.load_img(
    str(IMAGE_PATH),
    color_mode="grayscale",
    target_size=IMAGE_SIZE
)

image = tf.keras.utils.img_to_array(
    image
)

# Convert uint8 [0,255] -> float32 [0,1]

image = image.astype(
    np.float32
) / 255.0


print()
print("Image loaded")

print(
    "Shape:",
    image.shape
)

print(
    "Minimum:",
    float(image.min())
)

print(
    "Maximum:",
    float(image.max())
)


# ============================================================
# CREATE BATCH
# ============================================================

input_tensor = np.expand_dims(
    image,
    axis=0
)


print()
print("Model input:")
print(
    input_tensor.shape
)


# ============================================================
# RUN MODEL
# ============================================================

print()
print("=" * 70)
print("RUNNING EDEMA PREDICTION")
print("=" * 70)

prediction = model.predict(
    input_tensor,
    verbose=1
)


# Remove batch/channel dimensions

probability = prediction[0, :, :, 0]


# ============================================================
# PREDICTION STATISTICS
# ============================================================

print()
print("=" * 70)
print("PREDICTION RESULTS")
print("=" * 70)

print()
print(
    "Probability map shape:",
    probability.shape
)

print(
    "Probability minimum:",
    float(probability.min())
)

print(
    "Probability maximum:",
    float(probability.max())
)

print(
    "Probability mean:",
    float(probability.mean())
)

print(
    "Probability standard deviation:",
    float(probability.std())
)


# ============================================================
# CREATE BINARY MASK
# ============================================================

binary_mask = (
    probability >= THRESHOLD
).astype(
    np.float32
)


positive_pixels = int(
    binary_mask.sum()
)

total_pixels = (
    binary_mask.size
)

positive_percentage = (
    positive_pixels
    /
    total_pixels
    *
    100.0
)


print()
print("Threshold:")
print(THRESHOLD)

print()
print(
    "Predicted edema pixels:",
    positive_pixels
)

print(
    "Total pixels:",
    total_pixels
)

print(
    "Predicted edema percentage:",
    f"{positive_percentage:.2f}%"
)


# ============================================================
# CREATE VISUALIZATION
# ============================================================

print()
print("=" * 70)
print("CREATING OUTPUT VISUALIZATION")
print("=" * 70)


fig, axes = plt.subplots(
    1,
    4,
    figsize=(20, 5)
)


# ------------------------------------------------------------
# 1. INPUT CT
# ------------------------------------------------------------

axes[0].imshow(
    image[:, :, 0],
    cmap="gray"
)

axes[0].set_title(
    "Input CT"
)

axes[0].axis(
    "off"
)


# ------------------------------------------------------------
# 2. PROBABILITY MAP
# ------------------------------------------------------------

axes[1].imshow(
    probability,
    cmap="jet",
    vmin=0.0,
    vmax=1.0
)

axes[1].set_title(
    "Edema Probability"
)

axes[1].axis(
    "off"
)


# ------------------------------------------------------------
# 3. BINARY MASK
# ------------------------------------------------------------

axes[2].imshow(
    binary_mask,
    cmap="gray"
)

axes[2].set_title(
    "Predicted Edema Mask"
)

axes[2].axis(
    "off"
)


# ------------------------------------------------------------
# 4. OVERLAY
# ------------------------------------------------------------

axes[3].imshow(
    image[:, :, 0],
    cmap="gray"
)

axes[3].imshow(
    probability,
    cmap="jet",
    alpha=0.45,
    vmin=0.0,
    vmax=1.0
)

axes[3].set_title(
    "CT + Predicted Edema"
)

axes[3].axis(
    "off"
)


plt.tight_layout()


# ============================================================
# SAVE
# ============================================================

plt.savefig(
    str(OUTPUT_PATH),
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("PREDICTION COMPLETE")
print("=" * 70)

print()
print("Result saved to:")

print(
    OUTPUT_PATH
)

print()
print(
    "Open the result image to see:"
)

print(
    "1. Original CT"
)

print(
    "2. Edema probability"
)

print(
    "3. Binary edema mask"
)

print(
    "4. CT + predicted edema overlay"
)

print()
print("=" * 70)