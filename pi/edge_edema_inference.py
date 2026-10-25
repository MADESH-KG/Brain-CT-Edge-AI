#!/usr/bin/env python3
"""
Brain CT Edge AI - Raspberry Pi 3 edema inference.

Input:
    JPG / JPEG / PNG brain CT image

Model:
    MobileNetV3Small + U-Net
    V2 float32 TensorFlow Lite model

Outputs:
    - probability map
    - binary edema mask
    - CT + edema overlay
    - JSON report

Important:
    This implementation reproduces the current edema model's training
    representation: grayscale image -> 224x224 -> [0,1].

    It is intended for compatible CT image inputs and research/demo use.
    It is not a clinical diagnosis system.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    # Useful for testing the same script on a PC with TensorFlow installed.
    import tensorflow as tf
    tflite = tf.lite


IMAGE_SIZE = (224, 224)
THRESHOLD = 0.50


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def load_ct(path: Path) -> np.ndarray:
    image = Image.open(path).convert("L")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    x = np.asarray(image, dtype=np.float32) / 255.0
    x = x[..., np.newaxis]

    return x


def prepare_tflite_input(x: np.ndarray, details: dict) -> np.ndarray:
    dtype = details["dtype"]

    if dtype == np.float32:
        return x.astype(np.float32)

    if dtype in (np.uint8, np.int8):
        scale, zero_point = details["quantization"]
        if scale == 0:
            raise RuntimeError("Invalid TFLite input quantization scale.")

        q = np.round(x / scale + zero_point)

        if dtype == np.uint8:
            q = np.clip(q, 0, 255)
        else:
            q = np.clip(q, -128, 127)

        return q.astype(dtype)

    raise RuntimeError(f"Unsupported input dtype: {dtype}")


def decode_tflite_output(y: np.ndarray, details: dict) -> np.ndarray:
    dtype = details["dtype"]

    if dtype in (np.uint8, np.int8):
        scale, zero_point = details["quantization"]
        if scale == 0:
            raise RuntimeError("Invalid TFLite output quantization scale.")
        y = (y.astype(np.float32) - zero_point) * scale
    else:
        y = y.astype(np.float32)

    return y


def create_outputs(
    source: Image.Image,
    probability: np.ndarray,
    mask: np.ndarray,
    output_dir: Path,
    stem: str,
) -> dict:
    source = source.resize(IMAGE_SIZE, Image.Resampling.BILINEAR).convert("L")
    ct = np.asarray(source, dtype=np.uint8)

    probability_u8 = np.clip(
        probability * 255.0,
        0,
        255,
    ).astype(np.uint8)

    overlay = np.stack([ct, ct, ct], axis=-1)

    # Red highlight for predicted edema.
    overlay[mask > 0] = np.array([255, 0, 0], dtype=np.uint8)

    probability_path = output_dir / f"{stem}_edema_probability.png"
    mask_path = output_dir / f"{stem}_edema_mask.png"
    overlay_path = output_dir / f"{stem}_edema_overlay.png"

    Image.fromarray(probability_u8).save(probability_path)
    Image.fromarray(mask).save(mask_path)
    Image.fromarray(overlay).save(overlay_path)

    return {
        "probability_image": str(probability_path),
        "mask_image": str(mask_path),
        "overlay_image": str(overlay_path),
    }


def run(model_path: Path, image_path: Path, output_dir: Path) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    source = Image.open(image_path).convert("L")
    x = np.asarray(
        source.resize(IMAGE_SIZE, Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    x = x[..., np.newaxis]
    x_batch = x[np.newaxis, ...]

    interpreter = tflite.Interpreter(
        model_path=str(model_path),
        num_threads=4,
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    tflite_input = prepare_tflite_input(
        x_batch,
        input_details,
    )

    start = time.perf_counter()

    interpreter.set_tensor(
        input_details["index"],
        tflite_input,
    )
    interpreter.invoke()

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000.0

    raw_output = interpreter.get_tensor(
        output_details["index"],
    )

    raw_output = decode_tflite_output(
        raw_output,
        output_details,
    )

    # The Keras model outputs raw logits.
    probability = sigmoid(
        raw_output[0, :, :, 0],
    )

    mask = (
        probability >= THRESHOLD
    ).astype(np.uint8) * 255

    predicted_pixels = int(
        np.count_nonzero(mask),
    )

    total_pixels = int(mask.size)

    result = {
        "input_file": str(image_path),
        "model": str(model_path),
        "input_size": "224x224",
        "threshold": THRESHOLD,
        "edema_detected": bool(predicted_pixels > 0),
        "predicted_pixels": predicted_pixels,
        "total_pixels": total_pixels,
        "predicted_area_percent": round(
            predicted_pixels / total_pixels * 100.0,
            4,
        ),
        "max_probability": round(
            float(probability.max()),
            6,
        ),
        "mean_probability": round(
            float(probability.mean()),
            6,
        ),
        "inference_time_ms": round(
            elapsed_ms,
            2,
        ),
    }

    result["outputs"] = create_outputs(
        source=source,
        probability=probability,
        mask=mask,
        output_dir=output_dir,
        stem=image_path.stem,
    )

    result_path = (
        output_dir
        / f"{image_path.stem}_edema_result.json"
    )

    result_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    return result


def main() -> int:
    if len(sys.argv) != 3:
        print(
            "Usage:\n"
            "  python3 edge_edema_inference.py "
            "<model.tflite> <ct_image.jpg>"
        )
        return 2

    model_path = Path(sys.argv[1]).resolve()
    image_path = Path(sys.argv[2]).resolve()

    output_dir = (
        Path.cwd() / "edge_outputs"
    )

    result = run(
        model_path=model_path,
        image_path=image_path,
        output_dir=output_dir,
    )

    print(json.dumps(result, indent=2))
    print("\nInference complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
