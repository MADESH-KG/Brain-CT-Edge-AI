import json
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import pydicom
from PIL import Image


STROKE_TFLITE = "deployment/stroke_mobilenetv2_int8.tflite"
EDEMA_TFLITE = "deployment/edema_mobilenetv3_float32.tflite"

CLASS_NAMES = ["Normal", "Ischemia", "Bleeding"]
EDEMA_THRESHOLD = 0.30

OUT_DIR = "deployment/demo_outputs"


def run_interpreter(model_path, img):
    """Run a TFLite model with float or uint8 input/output handling."""
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
    except RuntimeError:
        interpreter = tf.lite.Interpreter(
            model_path=model_path,
            experimental_op_resolver_type=(
                tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            ),
        )
        interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    x = np.expand_dims(img, axis=0)

    if inp["dtype"] == np.uint8:
        scale, zero_point = inp["quantization"]
        x = np.round(x / scale + zero_point)
        x = np.clip(x, 0, 255).astype(np.uint8)
    else:
        x = x.astype(np.float32)

    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()

    y = interpreter.get_tensor(out["index"])

    if out["dtype"] == np.uint8:
        scale, zero_point = out["quantization"]
        y = (y.astype(np.float32) - zero_point) * scale

    return y


def load_dicom_hu(dcm_path):
    """Load a CT DICOM and convert stored pixels to Hounsfield Units."""
    ds = pydicom.dcmread(str(dcm_path))
    img = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))

    hu = img * slope + intercept
    return hu, ds


def preprocess_stroke(dcm_path):
    """
    Stroke preprocessing matching the validated stroke pipeline:
    HU -> brain window C40/W120 -> 224x224 -> RGB -> float32 [0,1].
    """
    hu, _ = load_dicom_hu(dcm_path)

    center, width = 40.0, 120.0
    lo = center - width / 2.0
    hi = center + width / 2.0

    img = np.clip(hu, lo, hi)
    img = (img - lo) / (hi - lo)

    resized = tf.image.resize(
        img[..., np.newaxis],
        [224, 224],
        method="bilinear",
    ).numpy()[..., 0]

    rgb = np.repeat(resized[..., np.newaxis], 3, axis=-1)

    display = np.clip(resized * 255.0, 0, 255).astype(np.uint8)

    return rgb.astype(np.float32), display


def run_stroke_inference(dcm_path):
    """Run the final INT8 stroke classifier on one DICOM."""
    image, display = preprocess_stroke(dcm_path)

    probs = run_interpreter(STROKE_TFLITE, image)[0]
    pred_idx = int(np.argmax(probs))

    result = {
        "task": "stroke_classification",
        "model": STROKE_TFLITE,
        "input_file": str(dcm_path),
        "prediction": CLASS_NAMES[pred_idx],
        "confidence_percent": round(float(probs[pred_idx]) * 100.0, 2),
        "probabilities_percent": {
            CLASS_NAMES[i]: round(float(probs[i]) * 100.0, 2)
            for i in range(len(CLASS_NAMES))
        },
    }

    return result, display


def preprocess_edema_jpg(jpg_path):
    """
    Edema preprocessing matching the representation used by the
    PHE-SICH SubdatasetB JPG training/evaluation pipeline:
    JPG -> grayscale -> 224x224 bilinear -> [0,1].

    This function intentionally does NOT accept DICOM input.
    """
    image = Image.open(jpg_path).convert("L")
    image = np.asarray(image, dtype=np.float32) / 255.0

    image = tf.image.resize(
        image[..., np.newaxis],
        [224, 224],
        method="bilinear",
    ).numpy()

    return image.astype(np.float32)

def looks_like_ct_image(jpg_path, saturation_threshold=15.0):
    """
    Lightweight sanity check: real CT slices are near-grayscale.
    Returns False for typical color photos (most non-medical images).
    This is a heuristic, not a medical validator.
    """
    try:
        img = Image.open(jpg_path).convert("RGB")
    except Exception as e:
        raise ValueError(f"Could not read this file as an image: {e}")
    arr = np.asarray(img, dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    avg_saturation = float(np.mean(max_c - min_c))
    return avg_saturation < saturation_threshold

def run_edema_inference(jpg_path):
    """Run the final Float32 edema segmentation model on a compatible JPG."""
    if not looks_like_ct_image(jpg_path):
        raise ValueError(
            "This file does not appear to be a grayscale CT image. "
            "The edema model only accepts compatible brain CT slices."
        )
    image = preprocess_edema_jpg(jpg_path)

    logits = run_interpreter(EDEMA_TFLITE, image)[0, :, :, 0]
    probability = tf.math.sigmoid(logits).numpy()

    mask = (probability >= EDEMA_THRESHOLD).astype(np.uint8) * 255

    detected = bool(np.any(mask > 0))

    return probability, mask, detected


def save_edema_outputs(jpg_path, probability, mask):
    os.makedirs(OUT_DIR, exist_ok=True)

    base = Path(jpg_path).stem

    source = Image.open(jpg_path).convert("L")
    source = source.resize((224, 224), Image.Resampling.BILINEAR)

    source_array = np.asarray(source, dtype=np.uint8)

    probability_image = np.clip(
        probability * 255.0,
        0,
        255,
    ).astype(np.uint8)

    overlay = np.stack([source_array] * 3, axis=-1)
    overlay[mask > 0] = [255, 0, 0]

    probability_path = f"{OUT_DIR}/{base}_edema_probability.png"
    mask_path = f"{OUT_DIR}/{base}_edema_mask.png"
    overlay_path = f"{OUT_DIR}/{base}_edema_overlay.png"

    Image.fromarray(probability_image).save(probability_path)
    Image.fromarray(mask).save(mask_path)
    Image.fromarray(overlay).save(overlay_path)

    return {
        "probability_image": probability_path,
        "mask_image": mask_path,
        "overlay_image": overlay_path,
    }


def main():
    if len(sys.argv) < 3:
        print(
            "Usage:\n"
            "  Stroke DICOM:\n"
            "    python3 deployment/final_inference.py stroke <file.dcm>\n\n"
            "  Edema JPG:\n"
            "    python3 deployment/final_inference.py edema <file.jpg>"
        )
        sys.exit(1)

    task = sys.argv[1].lower()
    input_path = Path(sys.argv[2])

    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)

    if task == "stroke":
        if input_path.suffix.lower() != ".dcm":
            print("Stroke inference requires a DICOM (.dcm) file.")
            sys.exit(1)

        result, display = run_stroke_inference(input_path)

        base = input_path.stem
        ct_path = f"{OUT_DIR}/{base}_ct.png"
        json_path = f"{OUT_DIR}/{base}_stroke_result.json"

        Image.fromarray(display).save(ct_path)

        result["display_image"] = ct_path

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print(json.dumps(result, indent=2))
        print(f"\nOutputs saved under: {OUT_DIR}/")

    elif task == "edema":
        if input_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            print("Edema inference requires a compatible JPG/PNG image.")
            sys.exit(1)

        probability, mask, detected = run_edema_inference(input_path)

        output_paths = save_edema_outputs(
            input_path,
            probability,
            mask,
        )

        result = {
            "task": "edema_segmentation",
            "model": EDEMA_TFLITE,
            "input_file": str(input_path),
            "threshold": EDEMA_THRESHOLD,
            "edema_detected": detected,
            "outputs": output_paths,
        }

        base = input_path.stem
        json_path = f"{OUT_DIR}/{base}_edema_result.json"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print(json.dumps(result, indent=2))
        print(f"\nOutputs saved under: {OUT_DIR}/")

    else:
        print("Unknown task. Use 'stroke' or 'edema'.")
        sys.exit(1)


if __name__ == "__main__":
    main()
