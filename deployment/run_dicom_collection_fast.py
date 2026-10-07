from pathlib import Path
import csv
import time

import numpy as np
import pydicom
import tensorflow as tf
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DICOM_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "stroke_source"
    / "Brain_Stroke_CT_Dataset"
    / "Bleeding"
    / "DICOM"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "deployment"
    / "edema_mobilenetv3_final_float32.tflite"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dicom_collection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "dicom_summary.csv"

IMAGE_SIZE = (224, 224)
THRESHOLD = 0.30


def get_first_value(value, default):
    """Handle DICOM single values and MultiValue values."""
    if value is None:
        return default

    try:
        return float(value[0])
    except (TypeError, IndexError, KeyError):
        return float(value)


def preprocess_dicom(path):
    ds = pydicom.dcmread(path)

    pixels = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))

    hu = pixels * slope + intercept

    center = get_first_value(
        getattr(ds, "WindowCenter", None),
        40.0
    )

    width = get_first_value(
        getattr(ds, "WindowWidth", None),
        120.0
    )

    low = center - width / 2.0
    high = center + width / 2.0

    windowed = np.clip(hu, low, high)
    windowed = (windowed - low) / (high - low)

    image = Image.fromarray(
        (windowed * 255).astype(np.uint8)
    )

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    model_input = (
        np.asarray(image).astype(np.float32) / 255.0
    )

    model_input = model_input[..., np.newaxis]
    model_input = np.expand_dims(model_input, axis=0)

    return model_input, ds


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():

    print("=" * 80)
    print("FAST DICOM COLLECTION INFERENCE")
    print("=" * 80)

    dicom_files = sorted(
        list(DICOM_DIR.rglob("*.dcm"))
        + list(DICOM_DIR.rglob("*.dicom"))
    )

    dicom_files = sorted(set(dicom_files))

    print(f"Total DICOM files: {len(dicom_files)}")
    print(f"Model: {MODEL_PATH.name}")
    print(f"Threshold: {THRESHOLD}")
    print()

    # Load TFLite ONCE
    print("Loading TFLite model...")
    interpreter = tf.lite.Interpreter(
        model_path=str(MODEL_PATH)
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_index = input_details[0]["index"]
    output_index = output_details[0]["index"]

    print(
        "Input shape:",
        input_details[0]["shape"],
        input_details[0]["dtype"]
    )

    print(
        "Output shape:",
        output_details[0]["shape"],
        output_details[0]["dtype"]
    )

    print()
    print("Starting inference...")
    print()

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "filename",
            "success",
            "edema_detected",
            "affected_area_percent",
            "max_probability",
            "mean_probability",
            "inference_time_ms",
            "error",
        ])

        successful = 0
        failed = 0
        positives = 0

        total_start = time.perf_counter()

        for i, path in enumerate(dicom_files, start=1):

            start = time.perf_counter()

            try:

                model_input, ds = preprocess_dicom(path)

                interpreter.set_tensor(
                    input_index,
                    model_input
                )

                interpreter.invoke()

                output = interpreter.get_tensor(
                    output_index
                )

                # Model output is raw logits
                probabilities = sigmoid(output)

                probability = probabilities[0, :, :, 0]

                mask = probability >= THRESHOLD

                affected_pixels = int(mask.sum())
                total_pixels = mask.size

                affected_area_percent = (
                    affected_pixels / total_pixels
                ) * 100.0

                max_probability = float(
                    probability.max()
                )

                mean_probability = float(
                    probability.mean()
                )

                edema_detected = affected_pixels > 0

                elapsed_ms = (
                    time.perf_counter() - start
                ) * 1000.0

                writer.writerow([
                    path.name,
                    True,
                    edema_detected,
                    round(affected_area_percent, 6),
                    round(max_probability, 6),
                    round(mean_probability, 6),
                    round(elapsed_ms, 2),
                    "",
                ])

                f.flush()

                successful += 1

                if edema_detected:
                    positives += 1

                print(
                    f"[{i}/{len(dicom_files)}] "
                    f"{path.name:15} "
                    f"edema={str(edema_detected):5} "
                    f"area={affected_area_percent:7.3f}% "
                    f"time={elapsed_ms:7.1f} ms"
                )

            except Exception as e:

                failed += 1

                writer.writerow([
                    path.name,
                    False,
                    "",
                    "",
                    "",
                    "",
                    "",
                    str(e),
                ])

                f.flush()

                print(
                    f"[{i}/{len(dicom_files)}] "
                    f"{path.name:15} ERROR: {e}"
                )

    total_time = (
        time.perf_counter() - total_start
    )

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total files:        {len(dicom_files)}")
    print(f"Successful:         {successful}")
    print(f"Failed:             {failed}")
    print(f"Edema detected:     {positives}")
    print(f"Edema not detected: {successful - positives}")
    print(
        f"Total time:         {total_time / 60:.2f} minutes"
    )

    if successful:
        print(
            f"Average per file:   "
            f"{total_time / successful * 1000:.1f} ms"
        )

    print()
    print(f"CSV saved to:")
    print(CSV_PATH)
    print("=" * 80)


if __name__ == "__main__":
    main()