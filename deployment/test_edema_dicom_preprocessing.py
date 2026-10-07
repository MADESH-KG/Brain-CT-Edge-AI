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

import cv2
import numpy as np
import pydicom
import tensorflow as tf
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

DICOM_PATH = (
    PROJECT_ROOT
    / "dataset/stroke_source/Brain_Stroke_CT_Dataset/"
      "Bleeding/DICOM/10002.dcm"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "deployment/dicom_preprocess_test"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD DICOM
# ============================================================

print("=" * 80)
print("DICOM -> EDEMA INPUT PREPROCESSING TEST")
print("=" * 80)

print()
print("DICOM:")
print(DICOM_PATH)

ds = pydicom.dcmread(
    str(DICOM_PATH)
)

pixels = ds.pixel_array.astype(
    np.float32
)


# ============================================================
# HU CONVERSION
# ============================================================

slope = float(
    getattr(
        ds,
        "RescaleSlope",
        1.0
    )
)

intercept = float(
    getattr(
        ds,
        "RescaleIntercept",
        0.0
    )
)

hu = (
    pixels * slope
    + intercept
)


# ============================================================
# DICOM WINDOW
# ============================================================

window_center = float(
    getattr(
        ds,
        "WindowCenter",
        40.0
    )
)

window_width = float(
    getattr(
        ds,
        "WindowWidth",
        120.0
    )
)

# DICOM can technically contain multiple values.
if not np.isscalar(window_center):
    window_center = float(
        window_center[0]
    )

if not np.isscalar(window_width):
    window_width = float(
        window_width[0]
    )

window_low = (
    window_center
    -
    window_width / 2.0
)

window_high = (
    window_center
    +
    window_width / 2.0
)


# ============================================================
# APPLY WINDOW
# ============================================================

windowed = np.clip(
    hu,
    window_low,
    window_high
)

normalized = (
    windowed
    -
    window_low
) / (
    window_high
    -
    window_low
)

normalized = np.clip(
    normalized,
    0.0,
    1.0
).astype(
    np.float32
)


# ============================================================
# RESIZE TO MODEL INPUT
# ============================================================

resized = tf.image.resize(
    normalized[..., np.newaxis],
    [224, 224],
    method="bilinear"
).numpy()[..., 0]

resized = np.clip(
    resized,
    0.0,
    1.0
).astype(
    np.float32
)


# ============================================================
# STATISTICS
# ============================================================

print()
print("=" * 80)
print("DICOM INFORMATION")
print("=" * 80)

print()
print("Rows:", getattr(ds, "Rows", "N/A"))
print("Columns:", getattr(ds, "Columns", "N/A"))
print("Rescale slope:", slope)
print("Rescale intercept:", intercept)
print("Window center:", window_center)
print("Window width:", window_width)

print()
print("=" * 80)
print("HU STATISTICS")
print("=" * 80)

print()
print("HU min:", float(hu.min()))
print("HU max:", float(hu.max()))
print("HU mean:", float(hu.mean()))
print("HU std:", float(hu.std()))

print()
print("=" * 80)
print("WINDOW")
print("=" * 80)

print()
print("Window low:", window_low)
print("Window high:", window_high)

print()
print("=" * 80)
print("MODEL INPUT")
print("=" * 80)

print()
print("Shape:", resized.shape)
print("Min:", float(resized.min()))
print("Max:", float(resized.max()))
print("Mean:", float(resized.mean()))
print("Std:", float(resized.std()))


# ============================================================
# SAVE FULL WINDOWED IMAGE
# ============================================================

windowed_uint8 = (
    normalized * 255.0
).astype(
    np.uint8
)

resized_uint8 = (
    resized * 255.0
).astype(
    np.uint8
)


full_window_path = (
    OUTPUT_DIR
    / "10002_dicom_windowed.png"
)

model_input_path = (
    OUTPUT_DIR
    / "10002_model_input_224.png"
)


Image.fromarray(
    windowed_uint8
).save(
    full_window_path
)

Image.fromarray(
    resized_uint8
).save(
    model_input_path
)


# ============================================================
# SAVE HEATMAP
# ============================================================

heatmap = cv2.applyColorMap(
    resized_uint8,
    cv2.COLORMAP_BONE
)

heatmap = cv2.cvtColor(
    heatmap,
    cv2.COLOR_BGR2RGB
)

heatmap_path = (
    OUTPUT_DIR
    / "10002_model_input_visual.png"
)

Image.fromarray(
    heatmap
).save(
    heatmap_path
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 80)
print("PREPROCESSING COMPLETE")
print("=" * 80)

print()
print("Saved:")
print(full_window_path)

print(model_input_path)

print(heatmap_path)

print()
print(
    "No model was executed."
)

print(
    "No deployment file was modified."
)