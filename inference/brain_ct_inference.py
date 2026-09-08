"""
Brain CT Edge AI - Final Inference Pipeline

Input:
    One brain CT DICOM file.

Outputs:
    - Stroke classification
    - Stroke confidence
    - Edema probability map
    - Binary edema mask
    - CT + edema overlay
    - JSON report

Models:
    Stroke:
        models/stroke_mobilenetv2.keras

    Edema:
        models/edema_mobilenetv3_frozen_simple_v2_tversky_final.keras
"""

from pathlib import Path
import argparse
import json

import cv2
import numpy as np
import pydicom
import tensorflow as tf


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STROKE_MODEL_PATH = (
    PROJECT_ROOT / "models" / "stroke_mobilenetv2.keras"
)

EDEMA_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "edema_mobilenetv3_frozen_simple_v2_tversky_final.keras"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = 224

STROKE_CLASSES = [
    "Normal",
    "Ischemia",
    "Bleeding",
]

# V2 patient-level threshold sweep found 0.30
# as the best tested threshold.
EDEMA_THRESHOLD = 0.30


# ============================================================
# DICOM → HU
# ============================================================

def load_dicom_hu(dicom_path):
    """
    Load a DICOM CT image and convert pixel values to HU.
    """

    ds = pydicom.dcmread(str(dicom_path))

    image = ds.pixel_array.astype(np.float32)

    slope = float(
        getattr(ds, "RescaleSlope", 1)
    )

    intercept = float(
        getattr(ds, "RescaleIntercept", 0)
    )

    image = image * slope + intercept

    return image, ds


# ============================================================
# CT WINDOW
# ============================================================

def apply_window(
    image,
    window_center=40,
    window_width=120,
):
    """
    Apply brain CT window and normalize to [0, 1].
    """

    lower = (
        window_center
        - window_width / 2
    )

    upper = (
        window_center
        + window_width / 2
    )

    image = np.clip(
        image,
        lower,
        upper,
    )

    image = (
        image - lower
    ) / (
        upper - lower
    )

    return image.astype(np.float32)


# ============================================================
# STROKE PREPROCESSING
# ============================================================

def preprocess_for_stroke(hu_image):
    """
    Reproduce the preprocessing used by the
    original MobileNetV2 stroke model.

    Output:
        (1, 224, 224, 3)
    """

    image = apply_window(
        hu_image,
        window_center=40,
        window_width=120,
    )

    image = (
        image * 255.0
    ).astype(np.uint8)

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA,
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2RGB,
    )

    image = (
        image.astype(np.float32)
        / 255.0
    )

    return np.expand_dims(
        image,
        axis=0,
    )


# ============================================================
# EDEMA PREPROCESSING
# ============================================================

def preprocess_for_edema(hu_image):
    """
    Prepare grayscale CT input for the V2 edema model.

    Output:
        (1, 224, 224, 1)
    """

    image = apply_window(
        hu_image,
        window_center=40,
        window_width=120,
    )

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )

    image = image.astype(
        np.float32
    )

    return np.expand_dims(
        np.expand_dims(
            image,
            axis=-1,
        ),
        axis=0,
    )


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():

    print()
    print("=" * 70)
    print("LOADING MODELS")
    print("=" * 70)

    if not STROKE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Stroke model not found:\n{STROKE_MODEL_PATH}"
        )

    if not EDEMA_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Edema model not found:\n{EDEMA_MODEL_PATH}"
        )

    stroke_model = tf.keras.models.load_model(
        str(STROKE_MODEL_PATH),
        compile=False,
    )

    edema_model = tf.keras.models.load_model(
        str(EDEMA_MODEL_PATH),
        compile=False,
    )

    print("Stroke model loaded:")
    print("  ", STROKE_MODEL_PATH)

    print("Edema model loaded:")
    print("  ", EDEMA_MODEL_PATH)

    return stroke_model, edema_model


# ============================================================
# STROKE PREDICTION
# ============================================================

def predict_stroke(
    model,
    stroke_input,
):

    probabilities = model.predict(
        stroke_input,
        verbose=0,
    )[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = (
        STROKE_CLASSES[predicted_index]
    )

    confidence = float(
        probabilities[predicted_index]
    )

    class_probabilities = {
        STROKE_CLASSES[i]: float(
            probabilities[i]
        )
        for i in range(
            len(STROKE_CLASSES)
        )
    }

    return (
        predicted_class,
        confidence,
        class_probabilities,
    )


# ============================================================
# EDEMA PREDICTION
# ============================================================

def predict_edema(
    model,
    edema_input,
):

    logits = model.predict(
        edema_input,
        verbose=0,
    )[0, :, :, 0]

    probabilities = tf.math.sigmoid(logits).numpy()

    binary_mask = (
        probabilities
        >= EDEMA_THRESHOLD
    ).astype(
        np.uint8
    )

    predicted_pixels = int(
        binary_mask.sum()
    )

    total_pixels = (
        binary_mask.shape[0]
        * binary_mask.shape[1]
    )

    edema_percentage = (
        predicted_pixels
        / total_pixels
        * 100.0
    )

    edema_detected = (
        predicted_pixels > 0
    )

    return (
        probabilities,
        binary_mask,
        edema_detected,
        predicted_pixels,
        edema_percentage,
    )


# ============================================================
# SAVE OVERLAY
# ============================================================

def save_overlay(
    hu_image,
    binary_mask,
    output_path,
):

    # Apply brain window for visualization.
    windowed = apply_window(
        hu_image,
        window_center=40,
        window_width=120,
    )

    ct = (
        windowed * 255.0
    ).astype(
        np.uint8
    )

    ct = cv2.resize(
        ct,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA,
    )

    ct_rgb = cv2.cvtColor(
        ct,
        cv2.COLOR_GRAY2RGB,
    )

    overlay = ct_rgb.copy()

    # Highlight predicted edema.
    overlay[binary_mask > 0] = [
        255,
        0,
        0,
    ]

    blended = cv2.addWeighted(
        ct_rgb,
        0.70,
        overlay,
        0.30,
        0,
    )

    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(
            blended,
            cv2.COLOR_RGB2BGR,
        ),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Brain CT Edge AI inference"
    )

    parser.add_argument(
        "dicom",
        type=str,
        help="Path to CT DICOM file",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory",
    )

    args = parser.parse_args()

    dicom_path = Path(
        args.dicom
    ).resolve()

    if not dicom_path.exists():
        raise FileNotFoundError(
            f"DICOM file not found:\n{dicom_path}"
        )

    if args.output_dir:
        output_dir = Path(
            args.output_dir
        ).resolve()
    else:
        output_dir = (
            PROJECT_ROOT
            / "results"
            / "inference"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 70)
    print("BRAIN CT EDGE AI")
    print("=" * 70)

    print()
    print("Input DICOM:")
    print(dicom_path)

    # --------------------------------------------------------
    # Load DICOM
    # --------------------------------------------------------

    hu_image, dicom = load_dicom_hu(
        dicom_path
    )

    print()
    print("DICOM loaded")
    print("Original CT shape:", hu_image.shape)
    print(
        "HU range:",
        float(hu_image.min()),
        "to",
        float(hu_image.max()),
    )

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    stroke_model, edema_model = (
        load_models()
    )

    # --------------------------------------------------------
    # Stroke
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("STROKE CLASSIFICATION")
    print("=" * 70)

    stroke_input = (
        preprocess_for_stroke(
            hu_image
        )
    )

    (
        stroke_class,
        stroke_confidence,
        stroke_probabilities,
    ) = predict_stroke(
        stroke_model,
        stroke_input,
    )

    print()
    print(
        "Prediction:",
        stroke_class,
    )

    print(
        "Confidence:",
        f"{stroke_confidence * 100:.2f}%",
    )

    print()
    print("Class probabilities:")

    for name, probability in (
        stroke_probabilities.items()
    ):
        print(
            f"  {name:10s}: "
            f"{probability * 100:.2f}%"
        )

    # --------------------------------------------------------
    # Edema
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("EDEMA SEGMENTATION")
    print("=" * 70)

    edema_input = (
        preprocess_for_edema(
            hu_image
        )
    )

    (
        edema_probability,
        edema_mask,
        edema_detected,
        predicted_pixels,
        edema_percentage,
    ) = predict_edema(
        edema_model,
        edema_input,
    )

    print()
    print(
        "Edema detected:",
        "YES" if edema_detected else "NO",
    )

    print(
        "Threshold:",
        EDEMA_THRESHOLD,
    )

    print(
        "Predicted edema pixels:",
        predicted_pixels,
    )

    print(
        "Predicted edema percentage:",
        f"{edema_percentage:.2f}%",
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    stem = dicom_path.stem

    mask_path = (
        output_dir
        / f"{stem}_edema_mask.png"
    )

    probability_path = (
        output_dir
        / f"{stem}_edema_probability.png"
    )

    overlay_path = (
        output_dir
        / f"{stem}_edema_overlay.png"
    )

    json_path = (
        output_dir
        / f"{stem}_result.json"
    )

    cv2.imwrite(
        str(mask_path),
        edema_mask * 255,
    )

    probability_image = (
        edema_probability * 255.0
    ).clip(
        0,
        255,
    ).astype(
        np.uint8
    )

    cv2.imwrite(
        str(probability_path),
        probability_image,
    )

    save_overlay(
        hu_image,
        edema_mask,
        overlay_path,
    )

    result = {
        "input_dicom": str(
            dicom_path
        ),
        "stroke": {
            "prediction": stroke_class,
            "confidence": stroke_confidence,
            "probabilities": stroke_probabilities,
        },
        "edema": {
            "detected": edema_detected,
            "threshold": EDEMA_THRESHOLD,
            "predicted_pixels": predicted_pixels,
            "predicted_percentage": edema_percentage,
        },
        "outputs": {
            "edema_mask": str(
                mask_path
            ),
            "edema_probability": str(
                probability_path
            ),
            "edema_overlay": str(
                overlay_path
            ),
        },
    }

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    print()
    print(
        f"Stroke : {stroke_class} "
        f"({stroke_confidence * 100:.2f}%)"
    )

    print(
        "Edema  :",
        "Detected" if edema_detected else "Not detected",
    )

    print()
    print("Saved:")
    print("  ", mask_path)
    print("  ", probability_path)
    print("  ", overlay_path)
    print("  ", json_path)

    print()
    print("INFERENCE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
