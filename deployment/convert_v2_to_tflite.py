"""
Convert the current best edema model (V2) to TensorFlow Lite.

Run this on the development PC/WSL, not on Raspberry Pi.
"""

from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]

KERAS_MODEL = (
    ROOT
    / "models"
    / "checkpoints"
    / "edema_mobilenetv3_v2"
    / "best_model.keras"
)

OUT_MODEL = (
    ROOT
    / "deployment"
    / "edema_mobilenetv3_v2_float32.tflite"
)

print("=" * 70)
print("BRAIN CT EDGE AI - V2 TFLITE CONVERSION")
print("=" * 70)
print("Keras model:", KERAS_MODEL)
print("Output:", OUT_MODEL)

if not KERAS_MODEL.exists():
    raise FileNotFoundError(f"Model not found: {KERAS_MODEL}")

model = tf.keras.models.load_model(
    str(KERAS_MODEL),
    compile=False,
)

print("Input :", model.input_shape)
print("Output:", model.output_shape)
print("Params:", model.count_params())

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Start with float32 for maximum compatibility.
# Quantization can be tested separately after the float model passes.
tflite_model = converter.convert()

OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
OUT_MODEL.write_bytes(tflite_model)

print()
print("TFLite conversion complete.")
print("Saved:", OUT_MODEL)
print("Size :", f"{OUT_MODEL.stat().st_size / (1024 * 1024):.2f} MB")
