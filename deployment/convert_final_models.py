from pathlib import Path
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STROKE_MODEL = PROJECT_ROOT / "models" / "stroke_mobilenetv2.keras"
EDEMA_MODEL = PROJECT_ROOT / "models" / "edema_mobilenetv3_frozen_simple_v2_tversky_final.keras"

OUTPUT_DIR = PROJECT_ROOT / "deployment"
STROKE_TFLITE = OUTPUT_DIR / "stroke_mobilenetv2_float32.tflite"
EDEMA_TFLITE = OUTPUT_DIR / "edema_mobilenetv3_float32.tflite"


def convert_model(model_path, output_path):
    print()
    print("=" * 70)
    print(f"Converting: {model_path.name}")
    print("=" * 70)

    model = tf.keras.models.load_model(
        str(model_path),
        compile=False,
    )

    print("Input :", model.input_shape)
    print("Output:", model.output_shape)
    print("Params:", model.count_params())

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Baseline conversion: keep float32 weights/activations.
    # No quantization is applied at this stage.
    tflite_model = converter.convert()

    output_path.write_bytes(tflite_model)

    print("Saved :", output_path)
    print("Size  :", f"{output_path.stat().st_size / (1024 * 1024):.2f} MB")


def main():
    print("=" * 70)
    print("BRAIN CT EDGE AI - TFLITE CONVERSION")
    print("=" * 70)

    if not STROKE_MODEL.exists():
        raise FileNotFoundError(STROKE_MODEL)

    if not EDEMA_MODEL.exists():
        raise FileNotFoundError(EDEMA_MODEL)

    convert_model(STROKE_MODEL, STROKE_TFLITE)
    convert_model(EDEMA_MODEL, EDEMA_TFLITE)

    print()
    print("=" * 70)
    print("TFLITE CONVERSION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
