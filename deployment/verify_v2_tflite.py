"""
Verify V2 Keras vs TFLite outputs using the same random input.

Run on the development PC/WSL where TensorFlow is installed.
"""

from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]

KERAS_MODEL = (
    ROOT
    / "models"
    / "checkpoints"
    / "edema_mobilenetv3_v2"
    / "best_model.keras"
)

TFLITE_MODEL = (
    ROOT
    / "deployment"
    / "edema_mobilenetv3_v2_float32.tflite"
)

print("=" * 70)
print("BRAIN CT EDGE AI - KERAS vs TFLITE")
print("=" * 70)

keras_model = tf.keras.models.load_model(
    str(KERAS_MODEL),
    compile=False,
)

x = np.random.default_rng(42).random(
    (1, 224, 224, 1),
    dtype=np.float32,
)

keras_y = keras_model(x, training=False).numpy()

interpreter = tf.lite.Interpreter(
    model_path=str(TFLITE_MODEL),
)
interpreter.allocate_tensors()

inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

interpreter.set_tensor(
    inp["index"],
    x.astype(inp["dtype"]),
)
interpreter.invoke()

tflite_y = interpreter.get_tensor(out["index"])

diff = np.abs(keras_y - tflite_y)

print("Keras output :", keras_y.shape)
print("TFLite input :", inp["shape"], inp["dtype"])
print("TFLite output:", tflite_y.shape, tflite_y.dtype)
print("Max abs diff :", float(diff.max()))
print("Mean abs diff:", float(diff.mean()))

if np.allclose(keras_y, tflite_y, rtol=1e-3, atol=1e-4):
    print("RESULT: PASS")
else:
    print("RESULT: CHECK DIFFERENCE")
