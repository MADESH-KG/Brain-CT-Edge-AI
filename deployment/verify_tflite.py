from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]

PAIRS = [
    (
        ROOT / "models" / "stroke_mobilenetv2.keras",
        ROOT / "deployment" / "stroke_mobilenetv2_float32.tflite",
    ),
    (
        ROOT / "models" / "edema_mobilenetv3_frozen_simple_v2_tversky_final.keras",
        ROOT / "deployment" / "edema_mobilenetv3_float32.tflite",
    ),
]

rng = np.random.default_rng(42)

for keras_path, tflite_path in PAIRS:
    print("\n" + "=" * 70)
    print("VERIFY:", keras_path.name)
    print("=" * 70)

    keras_model = tf.keras.models.load_model(
        str(keras_path), compile=False
    )

    input_shape = keras_model.input_shape
    sample_shape = tuple(
        1 if x is None else x for x in input_shape
    )

    x = rng.random(sample_shape, dtype=np.float32)

    keras_output = keras_model(x, training=False).numpy()

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], x)
    interpreter.invoke()

    tflite_output = interpreter.get_tensor(
        output_details[0]["index"]
    )

    diff = np.abs(keras_output - tflite_output)

    print("Keras input :", keras_output.shape)
    print("TFLite input:", input_details[0]["shape"])
    print("TFLite output:", tflite_output.shape)
    print("Max abs diff:", float(diff.max()))
    print("Mean abs diff:", float(diff.mean()))

    if np.allclose(keras_output, tflite_output, rtol=1e-4, atol=1e-5):
        print("RESULT: PASS")
    else:
        print("RESULT: CHECK DIFFERENCE")

print("\nVerification finished.")
