"""
Brain CT Edema Analysis Report

Pipeline:
1. Original CT
2. Preprocessed CT
3. Edema probability map
4. Binary segmentation mask
5. Affected-area highlighted CT
6. Segmentation parameters

Model:
MobileNetV3Small + U-Net
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image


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
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT
    / "models/checkpoints/edema_mobilenetv3/best_model.keras"
)

IMAGE_PATH = (
    PROJECT_ROOT
    / "test_ct.jpg"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "brain_ct_edema_report.png"
)

IMAGE_SIZE = (224, 224)

THRESHOLD = 0.50


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("BRAIN CT EDEMA ANALYSIS REPORT")
print("=" * 70)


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

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD ORIGINAL IMAGE
# ============================================================

print()
print("Loading original CT image...")

original_pil = Image.open(
    IMAGE_PATH
).convert("L")

original_image = np.asarray(
    original_pil,
    dtype=np.float32
)

original_height, original_width = original_image.shape

print(
    f"Original CT size: "
    f"{original_width} x {original_height}"
)


# ============================================================
# PREPROCESSING
# ============================================================

print()
print("Preprocessing CT image...")

preprocessed_pil = original_pil.resize(
    IMAGE_SIZE,
    Image.Resampling.BILINEAR
)

preprocessed_image = np.asarray(
    preprocessed_pil,
    dtype=np.float32
)

# Normalize [0,255] -> [0,1]
preprocessed_image /= 255.0

# Add channel dimension
preprocessed_image = (
    preprocessed_image[..., np.newaxis]
)

# Add batch dimension
input_tensor = np.expand_dims(
    preprocessed_image,
    axis=0
)

print(
    "Preprocessed shape:",
    input_tensor.shape
)

print(
    "Preprocessed range:",
    f"{preprocessed_image.min():.4f}",
    "to",
    f"{preprocessed_image.max():.4f}"
)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("Loading MobileNetV3Small + U-Net model...")

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

print("Model loaded successfully.")

print("Model name:", model.name)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Parameters:", model.count_params())


# ============================================================
# RUN INFERENCE
# ============================================================

print()
print("Running edema segmentation...")

start_time = time.perf_counter()

prediction = model.predict(
    input_tensor,
    verbose=0
)

end_time = time.perf_counter()

inference_time_ms = (
    end_time - start_time
) * 1000.0


# ============================================================
# CONVERT LOGITS TO PROBABILITY
# ============================================================

logits = prediction[0, :, :, 0]

probability = tf.sigmoid(
    logits
).numpy()

probability_min = float(
    probability.min()
)

probability_max = float(
    probability.max()
)

probability_mean = float(
    probability.mean()
)


# ============================================================
# BINARY SEGMENTATION MASK
# ============================================================

binary_mask = (
    probability >= THRESHOLD
).astype(np.uint8)


# ============================================================
# SEGMENTATION PARAMETERS
# ============================================================

total_pixels = int(
    binary_mask.size
)

predicted_pixels = int(
    binary_mask.sum()
)

affected_percentage = (
    predicted_pixels
    /
    total_pixels
    *
    100.0
)


# ============================================================
# AFFECTED AREA HIGHLIGHT
# ============================================================

# Resize original CT to model resolution
display_ct = np.asarray(
    original_pil.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    ),
    dtype=np.float32
) / 255.0


# ============================================================
# CONTOUR EXTRACTION
# ============================================================

# Try OpenCV for clear affected-area boundary.
# If OpenCV is unavailable, the overlay still works.

try:
    import cv2

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

except ImportError:
    contours = []


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 70)
print("SEGMENTATION RESULTS")
print("=" * 70)

print(
    f"Original CT size       : "
    f"{original_width} x {original_height}"
)

print(
    f"Model input size       : "
    f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}"
)

print(
    "Model                  : "
    "MobileNetV3Small + U-Net"
)

print(
    f"Model parameters       : "
    f"{model.count_params():,}"
)

print(
    f"Segmentation threshold : "
    f"{THRESHOLD:.2f}"
)

print(
    f"Predicted edema pixels : "
    f"{predicted_pixels:,}"
)

print(
    f"Total image pixels     : "
    f"{total_pixels:,}"
)

print(
    f"Predicted edema area   : "
    f"{affected_percentage:.2f}%"
)

print(
    f"Maximum probability   : "
    f"{probability_max:.4f}"
)

print(
    f"Mean probability      : "
    f"{probability_mean:.4f}"
)

print(
    f"Inference time        : "
    f"{inference_time_ms:.2f} ms"
)


# ============================================================
# CREATE FIGURE
# ============================================================

fig = plt.figure(
    figsize=(18, 11),
    facecolor="white"
)

# ------------------------------------------------------------
# TITLE
# ------------------------------------------------------------

fig.suptitle(
    "BRAIN CT EDEMA ANALYSIS",
    fontsize=24,
    fontweight="bold",
    y=0.97
)

fig.text(
    0.5,
    0.935,
    "Edge AI Segmentation using MobileNetV3Small + U-Net",
    ha="center",
    fontsize=13
)


# ============================================================
# IMAGE PANELS
# ============================================================

ax1 = fig.add_axes(
    [0.04, 0.53, 0.21, 0.32]
)

ax2 = fig.add_axes(
    [0.285, 0.53, 0.21, 0.32]
)

ax3 = fig.add_axes(
    [0.53, 0.53, 0.21, 0.32]
)

ax4 = fig.add_axes(
    [0.775, 0.53, 0.21, 0.32]
)


# ------------------------------------------------------------
# 1. ORIGINAL CT
# ------------------------------------------------------------

ax1.imshow(
    original_image,
    cmap="gray"
)

ax1.set_title(
    f"1. Original CT\n{original_width} × {original_height}",
    fontsize=12,
    fontweight="bold"
)

ax1.axis("off")


# ------------------------------------------------------------
# 2. PREPROCESSED CT
# ------------------------------------------------------------

ax2.imshow(
    preprocessed_image[:, :, 0],
    cmap="gray",
    vmin=0,
    vmax=1
)

ax2.set_title(
    "2. Preprocessed CT\n224 × 224 | Normalized",
    fontsize=12,
    fontweight="bold"
)

ax2.axis("off")


# ------------------------------------------------------------
# 3. PROBABILITY MAP
# ------------------------------------------------------------

im = ax3.imshow(
    probability,
    cmap="jet",
    vmin=0.0,
    vmax=1.0
)

ax3.set_title(
    "3. Edema Probability Map",
    fontsize=12,
    fontweight="bold"
)

ax3.axis("off")

fig.colorbar(
    im,
    ax=ax3,
    fraction=0.046,
    pad=0.04,
    label="Probability"
)


# ------------------------------------------------------------
# 4. BINARY MASK
# ------------------------------------------------------------

ax4.imshow(
    binary_mask,
    cmap="gray",
    vmin=0,
    vmax=1
)

ax4.set_title(
    f"4. Segmentation Mask\nThreshold = {THRESHOLD:.2f}",
    fontsize=12,
    fontweight="bold"
)

ax4.axis("off")


# ============================================================
# FINAL HIGHLIGHTED RESULT
# ============================================================

ax5 = fig.add_axes(
    [0.08, 0.12, 0.40, 0.32]
)

ax5.imshow(
    display_ct,
    cmap="gray",
    vmin=0,
    vmax=1
)

# Transparent predicted edema overlay
masked_probability = np.ma.masked_where(
    binary_mask == 0,
    probability
)

ax5.imshow(
    masked_probability,
    cmap="jet",
    alpha=0.50,
    vmin=0,
    vmax=1
)


# Draw contour around affected region
if contours:
    for contour in contours:
        contour = contour.squeeze()

        if contour.ndim == 2 and len(contour) >= 2:
            ax5.plot(
                contour[:, 0],
                contour[:, 1],
                linewidth=2
            )


ax5.set_title(
    "5. Affected Area Highlighted",
    fontsize=14,
    fontweight="bold"
)

ax5.axis("off")


# ============================================================
# PARAMETER PANEL
# ============================================================

ax6 = fig.add_axes(
    [0.55, 0.10, 0.40, 0.35]
)

ax6.axis("off")

parameter_text = (
    "SEGMENTATION PARAMETERS\n\n"
    f"Input Resolution       : {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]}\n"
    f"Model                  : MobileNetV3Small + U-Net\n"
    f"Model Parameters       : {model.count_params():,}\n"
    f"Threshold              : {THRESHOLD:.2f}\n"
    f"Predicted Edema Pixels : {predicted_pixels:,}\n"
    f"Total Pixels           : {total_pixels:,}\n"
    f"Predicted Area         : {affected_percentage:.2f}%\n"
    f"Maximum Probability    : {probability_max:.4f}\n"
    f"Mean Probability       : {probability_mean:.4f}\n"
    f"Inference Time         : {inference_time_ms:.2f} ms\n"
)

ax6.text(
    0.02,
    0.98,
    parameter_text,
    transform=ax6.transAxes,
    verticalalignment="top",
    fontsize=12,
    family="monospace"
)


# ============================================================
# FOOTER
# ============================================================

fig.text(
    0.5,
    0.035,
    "AI segmentation result for research/project demonstration "
    "— not a clinical diagnosis.",
    ha="center",
    fontsize=9
)


# ============================================================
# SAVE
# ============================================================

plt.savefig(
    str(OUTPUT_PATH),
    dpi=200,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("REPORT GENERATED SUCCESSFULLY")
print("=" * 70)

print()
print("Saved to:")
print(OUTPUT_PATH)

print()
print(
    f"Predicted affected area: "
    f"{affected_percentage:.2f}%"
)

print(
    f"Inference time: "
    f"{inference_time_ms:.2f} ms"
)