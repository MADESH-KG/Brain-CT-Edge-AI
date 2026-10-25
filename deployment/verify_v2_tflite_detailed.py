from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

KERAS_MODEL = (
    ROOT / "models" / "checkpoints"
    / "edema_mobilenetv3_v2" / "best_model.keras"
)

TFLITE_MODEL = (
    ROOT / "deployment"
    / "edema_mobilenetv3_v2_float32.tflite"
)

IMAGE_PATH = ROOT / "test_ct.jpg"

THRESHOLD = 0.5


def sigmoid(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


print("=" * 70)
print("DETAILED KERAS vs TFLITE VERIFICATION")
print("=" * 70)

keras_model = tf.keras.models.load_model(
    str(KERAS_MODEL),
    compile=False,
)

# ------------------------------------------------------------
# REAL CT INPUT
# ------------------------------------------------------------

image = Image.open(IMAGE_PATH).convert("L")
image = image.resize((224, 224), Image.Resampling.BILINEAR)

x = np.asarray(
    image,
    dtype=np.float32
) / 255.0

x = x[..., np.newaxis]
x = x[np.newaxis, ...]

print("Input shape:", x.shape)
print("Input range:", float(x.min()), float(x.max()))

# ------------------------------------------------------------
# KERAS
# ------------------------------------------------------------

keras_logits = keras_model(
    x,
    training=False
).numpy()

keras_prob = sigmoid(
    keras_logits
)

keras_mask = (
    keras_prob >= THRESHOLD
)

# ------------------------------------------------------------
# TFLITE DEFAULT
# ------------------------------------------------------------

interpreter = tf.lite.Interpreter(
    model_path=str(TFLITE_MODEL)
)

interpreter.allocate_tensors()

inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

interpreter.set_tensor(
    inp["index"],
    x.astype(np.float32)
)

interpreter.invoke()

tflite_logits = interpreter.get_tensor(
    out["index"]
)

tflite_prob = sigmoid(
    tflite_logits
)

tflite_mask = (
    tflite_prob >= THRESHOLD
)

# ------------------------------------------------------------
# DIFFERENCE
# ------------------------------------------------------------

raw_diff = np.abs(
    keras_logits - tflite_logits
)

prob_diff = np.abs(
    keras_prob - tflite_prob
)

print()
print("Keras logits:")
print(
    "  min =",
    float(keras_logits.min()),
    "max =",
    float(keras_logits.max()),
    "mean =",
    float(keras_logits.mean())
)

print()
print("TFLite logits:")
print(
    "  min =",
    float(tflite_logits.min()),
    "max =",
    float(tflite_logits.max()),
    "mean =",
    float(tflite_logits.mean())
)

print()
print("RAW LOGIT DIFFERENCE")
print(
    "  max  =",
    float(raw_diff.max())
)
print(
    "  mean =",
    float(raw_diff.mean())
)

print()
print("SIGMOID PROBABILITY DIFFERENCE")
print(
    "  max  =",
    float(prob_diff.max())
)
print(
    "  mean =",
    float(prob_diff.mean())
)

# ------------------------------------------------------------
# MASK COMPARISON
# ------------------------------------------------------------

same_pixels = np.mean(
    keras_mask == tflite_mask
)

keras_pixels = int(
    keras_mask.sum()
)

tflite_pixels = int(
    tflite_mask.sum()
)

intersection = np.logical_and(
    keras_mask,
    tflite_mask
).sum()

union = np.logical_or(
    keras_mask,
    tflite_mask
).sum()

if union > 0:
    mask_iou = intersection / union
else:
    mask_iou = 1.0

print()
print("BINARY MASK")
print(
    "  Keras pixels  =",
    keras_pixels
)
print(
    "  TFLite pixels =",
    tflite_pixels
)
print(
    "  Pixel agreement =",
    float(same_pixels)
)
print(
    "  Mask IoU =",
    float(mask_iou)
)

print()
print("=" * 70)

if mask_iou >= 0.98:
    print("RESULT: PASS - segmentation outputs are effectively equivalent")
elif float(prob_diff.mean()) < 0.02:
    print("RESULT: CLOSE - probability outputs are very similar")
else:
    print("RESULT: DIFFERENCE NEEDS INVESTIGATION")

print("=" * 70)
