from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    ROOT / "deployment" / "stroke_mobilenetv2_int8.tflite",
    ROOT / "deployment" / "edema_mobilenetv3_float32.tflite",
]

for model_path in MODELS:
    print("\n" + "=" * 70)
    print("VERIFY:", model_path.name)
    print("=" * 70)

    if not model_path.exists():
        print("RESULT: FAIL - file not found")
        continue

    try:
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        print("File size:", model_path.stat().st_size, "bytes")
        print("Input shape:", input_details[0]["shape"])
        print("Input dtype:", input_details[0]["dtype"])
        print("Input quantization:", input_details[0]["quantization"])
        print("Output shape:", output_details[0]["shape"])
        print("Output dtype:", output_details[0]["dtype"])
        print("Output quantization:", output_details[0]["quantization"])
        print("RESULT: PASS")

    except Exception as exc:
        print("RESULT: FAIL")
        print(type(exc).__name__ + ":", exc)

print("\nVerification finished.")
