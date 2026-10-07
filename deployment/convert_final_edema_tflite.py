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


# ============================================================
# CONFIGURATION
# ============================================================

KERAS_MODEL = (
    PROJECT_ROOT
    / "models/edema_mobilenetv3_final.keras"
)

TFLITE_MODEL = (
    PROJECT_ROOT
    / "deployment/edema_mobilenetv3_final_float32.tflite"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("FINAL EDEMA MODEL -> TFLITE CONVERSION")
print("=" * 80)

print()
print("Keras model:")
print(KERAS_MODEL)

print()
print("TFLite output:")
print(TFLITE_MODEL)


# ============================================================
# CHECK MODEL
# ============================================================

if not KERAS_MODEL.exists():

    raise FileNotFoundError(
        f"Keras model not found:\n{KERAS_MODEL}"
    )


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 80)
print("LOADING KERAS MODEL")
print("=" * 80)

model = tf.keras.models.load_model(
    KERAS_MODEL,
    compile=False
)

print()
print("Model loaded successfully.")

print(
    "Input shape :",
    model.input_shape
)

print(
    "Output shape:",
    model.output_shape
)

print(
    "Parameters  :",
    model.count_params()
)


# ============================================================
# CREATE CONVERTER
# ============================================================

print()
print("=" * 80)
print("CREATING TFLITE CONVERTER")
print("=" * 80)

converter = tf.lite.TFLiteConverter.from_keras_model(
    model
)

# ------------------------------------------------------------
# IMPORTANT:
# Keep Float32.
#
# No integer quantization.
# No float16 conversion.
#
# This preserves the model output as closely as possible.
# ------------------------------------------------------------

print()
print("Conversion type: Float32")


# ============================================================
# CONVERT
# ============================================================

print()
print("=" * 80)
print("CONVERTING")
print("=" * 80)

tflite_model = converter.convert()


# ============================================================
# SAVE
# ============================================================

TFLITE_MODEL.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    TFLITE_MODEL,
    "wb"
) as f:

    f.write(
        tflite_model
    )


# ============================================================
# FILE INFORMATION
# ============================================================

file_size_mb = (
    TFLITE_MODEL.stat().st_size
    /
    (1024 * 1024)
)


print()
print("=" * 80)
print("CONVERSION COMPLETE")
print("=" * 80)

print()
print(
    "Saved:"
)

print(
    TFLITE_MODEL
)

print()
print(
    "TFLite size:",
    f"{file_size_mb:.2f} MB"
)

print()
print(
    "Keras parameters:",
    model.count_params()
)

print()
print(
    "Input:",
    model.input_shape
)

print(
    "Output:",
    model.output_shape
)