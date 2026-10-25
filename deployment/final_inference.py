import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pydicom
import tensorflow as tf
from PIL import Image


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.edema_image import load_image


# ============================================================
# FINAL DEPLOYMENT MODELS
# ============================================================

STROKE_TFLITE = (
    PROJECT_ROOT
    / "deployment/stroke_mobilenetv2_int8.tflite"
)

EDEMA_TFLITE = (
    PROJECT_ROOT
    / "deployment/edema_mobilenetv3_final_float32.tflite"
)

CLASS_NAMES = [
    "Normal",
    "Ischemia",
    "Bleeding",
]

# Validated on the validation set and then evaluated on the
# untouched test set.
EDEMA_THRESHOLD = 0.30

OUT_DIR = (
    PROJECT_ROOT
    / "deployment/demo_outputs"
)


# ============================================================
# COMMON HELPERS
# ============================================================

def ensure_output_dir():
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


def first_float(value, default):
    """
    Safely extract a float from a DICOM value.

    DICOM WindowCenter / WindowWidth may be a scalar or
    a MultiValue containing multiple values.
    """
    if value is None:
        return float(default)

    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return float(default)
        value = value[0]

    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def normalize_for_display(arr):
    """
    Min-max normalize an array to uint8 for visualization.
    This is for display only, not model input.
    """
    arr = np.asarray(
        arr,
        dtype=np.float32
    )

    lo = float(arr.min())
    hi = float(arr.max())

    if hi - lo < 1e-6:
        return np.zeros_like(
            arr,
            dtype=np.uint8
        )

    normalized = (
        arr - lo
    ) / (
        hi - lo
    )

    return np.clip(
        normalized * 255.0,
        0,
        255,
    ).astype(
        np.uint8
    )


# ============================================================
# TFLITE
# ============================================================

def run_interpreter(model_path, img):
    """
    Run a TFLite model with float or integer tensor handling.
    """
    try:
        interpreter = tf.lite.Interpreter(
            model_path=str(model_path)
        )
        interpreter.allocate_tensors()

    except RuntimeError:
        interpreter = tf.lite.Interpreter(
            model_path=str(model_path),
            experimental_op_resolver_type=(
                tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
            ),
        )
        interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    x = np.expand_dims(
        img,
        axis=0
    )

    if inp["dtype"] in (
        np.uint8,
        np.int8,
    ):

        scale, zero_point = (
            inp["quantization"]
        )

        if scale == 0:
            raise RuntimeError(
                "Invalid input quantization scale."
            )

        x = np.round(
            x / scale
            +
            zero_point
        )

        if inp["dtype"] == np.uint8:

            x = np.clip(
                x,
                0,
                255,
            ).astype(
                np.uint8
            )

        else:

            x = np.clip(
                x,
                -128,
                127,
            ).astype(
                np.int8
            )

    else:

        x = x.astype(
            np.float32
        )

    interpreter.set_tensor(
        inp["index"],
        x
    )

    interpreter.invoke()

    y = interpreter.get_tensor(
        out["index"]
    )

    if out["dtype"] in (
        np.uint8,
        np.int8,
    ):

        scale, zero_point = (
            out["quantization"]
        )

        if scale == 0:
            raise RuntimeError(
                "Invalid output quantization scale."
            )

        y = (
            y.astype(np.float32)
            -
            zero_point
        ) * scale

    return y


# ============================================================
# DICOM COMMON LOADER
# ============================================================

def load_dicom_hu(dcm_path):
    """
    Load a DICOM CT image and convert pixel values to HU
    using RescaleSlope and RescaleIntercept.
    """
    ds = pydicom.dcmread(
        str(dcm_path)
    )

    if not hasattr(
        ds,
        "PixelData"
    ):
        raise ValueError(
            "The DICOM file does not contain pixel data."
        )

    img = ds.pixel_array.astype(
        np.float32
    )

    slope = float(
        getattr(
            ds,
            "RescaleSlope",
            1.0
        )
    )

    intercept = float(
        getattr(
            ds,
            "RescaleIntercept",
            0.0
        )
    )

    hu = (
        img * slope
        +
        intercept
    )

    return hu, ds


# ============================================================
# DICOM STROKE PREPROCESSING
# ============================================================

def preprocess_stroke(dcm_path):
    """
    Stroke pipeline:
    DICOM -> HU -> brain window C40/W120
    -> 224x224 -> RGB -> float32 [0,1].
    """
    hu, ds = load_dicom_hu(
        dcm_path
    )

    raw_full = normalize_for_display(
        ds.pixel_array
    )

    raw_display = cv2.resize(
        raw_full,
        (224, 224),
        interpolation=cv2.INTER_LINEAR,
    )

    center = 40.0
    width = 120.0

    lo = (
        center
        -
        width / 2.0
    )

    hi = (
        center
        +
        width / 2.0
    )

    img = np.clip(
        hu,
        lo,
        hi
    )

    img = (
        img - lo
    ) / (
        hi - lo
    )

    resized = tf.image.resize(
        img[..., np.newaxis],
        [224, 224],
        method="bilinear",
    ).numpy()[..., 0]

    rgb = np.repeat(
        resized[..., np.newaxis],
        3,
        axis=-1,
    )

    windowed_display = np.clip(
        resized * 255.0,
        0,
        255,
    ).astype(
        np.uint8
    )

    return rgb.astype(
        np.float32
    ), {
        "raw": raw_display,
        "windowed": windowed_display,
        "hu_min": float(hu.min()),
        "hu_max": float(hu.max()),
        "window_center": center,
        "window_width": width,
    }


# ============================================================
# STROKE REASON
# ============================================================

def generate_stroke_reason(
    probs,
    pred_idx,
):
    """
    Data-derived explanation.
    Not a localized clinical explanation.
    """
    pred_name = CLASS_NAMES[
        pred_idx
    ]

    confidence = (
        float(
            probs[pred_idx]
        )
        * 100.0
    )

    others = sorted(
        [
            (
                CLASS_NAMES[i],
                float(probs[i]) * 100.0,
            )
            for i in range(
                len(CLASS_NAMES)
            )
            if i != pred_idx
        ],
        key=lambda x: -x[1],
    )

    runner_up, runner_up_pct = (
        others[0]
    )

    margin = (
        confidence
        -
        runner_up_pct
    )

    if margin > 40:
        certainty = "a clear margin"

    elif margin > 15:
        certainty = "a moderate margin"

    else:
        certainty = "a narrow margin"

    return (
        f"The model classified this slice as "
        f"{pred_name} with "
        f"{confidence:.1f}% confidence, ahead of "
        f"the next most likely class "
        f"({runner_up}, {runner_up_pct:.1f}%) "
        f"by {certainty}. This reflects the "
        f"overall image-intensity pattern after "
        f"HU conversion and brain-window "
        f"preprocessing. The classifier does not "
        f"provide a localized lesion map."
    )


# ============================================================
# STROKE INFERENCE
# ============================================================

def run_stroke_inference(
    dcm_path
):
    image, stages = preprocess_stroke(
        dcm_path
    )

    start = time.perf_counter()

    probs = run_interpreter(
        STROKE_TFLITE,
        image,
    )[0]

    elapsed_ms = (
        time.perf_counter()
        -
        start
    ) * 1000.0

    pred_idx = int(
        np.argmax(probs)
    )

    result = {
        "task":
            "stroke_classification",

        "model":
            str(STROKE_TFLITE.relative_to(
                PROJECT_ROOT
            )),

        "model_name":
            "MobileNetV2 INT8",

        "input_file":
            str(dcm_path),

        "prediction":
            CLASS_NAMES[
                pred_idx
            ],

        "confidence_percent":
            round(
                float(
                    probs[pred_idx]
                ) * 100.0,
                2,
            ),

        "probabilities_percent":
            {
                CLASS_NAMES[i]:
                    round(
                        float(
                            probs[i]
                        ) * 100.0,
                        2,
                    )
                for i in range(
                    len(CLASS_NAMES)
                )
            },

        "reason":
            generate_stroke_reason(
                probs,
                pred_idx,
            ),

        "inference_time_ms":
            round(
                elapsed_ms,
                2,
            ),
    }

    return (
        result,
        stages
    )


# ============================================================
# EDEMA JPG / PNG PREPROCESSING
# ============================================================

def preprocess_edema_image(
    image_path
):
    """
    Edema JPG/PNG pipeline, shared with training and evaluation:

    JPG/PNG
       -> grayscale
       -> Pillow 224x224 bilinear
       -> divide by 255
       -> float32 [0,1]
    """
    image = load_image(image_path)

    return image.astype(
        np.float32
    ), {
        "source_type":
            "image",

        "display_image":
            np.clip(
                image[..., 0] * 255.0,
                0,
                255,
            ).astype(
                np.uint8
            ),
    }


# ============================================================
# CT IMAGE SANITY CHECK
# ============================================================

def looks_like_ct_image(
    image_path,
    saturation_threshold=15.0,
):
    """
    Lightweight grayscale sanity check.
    This is not a medical validator.
    """
    try:
        img = Image.open(
            image_path
        ).convert("RGB")

    except Exception as exc:

        raise ValueError(
            "Could not read this file as "
            f"an image: {exc}"
        )

    arr = np.asarray(
        img,
        dtype=np.float32,
    )

    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]

    max_c = np.maximum(
        np.maximum(r, g),
        b,
    )

    min_c = np.minimum(
        np.minimum(r, g),
        b,
    )

    avg_saturation = float(
        np.mean(
            max_c - min_c
        )
    )

    return (
        avg_saturation
        <
        saturation_threshold
    )


# ============================================================
# EDEMA DICOM PREPROCESSING
# ============================================================

def preprocess_edema_dicom(
    dcm_path
):
    """
    Tested DICOM edema preprocessing:

    DICOM
       -> pixel_array
       -> HU conversion
       -> DICOM C40/W120
       -> normalize to [0,1]
       -> 224x224 bilinear
       -> float32 [0,1]

    The DICOM used during the preprocessing test had:
      Window Center = 40
      Window Width  = 120
    """

    hu, ds = load_dicom_hu(
        dcm_path
    )

    # Optional modality check.
    modality = str(
        getattr(
            ds,
            "Modality",
            ""
        )
    ).upper()

    if modality and modality != "CT":
        raise ValueError(
            f"This DICOM reports Modality={modality}, "
            f"not CT."
        )

    center = first_float(
        getattr(
            ds,
            "WindowCenter",
            None
        ),
        40.0
    )

    width = first_float(
        getattr(
            ds,
            "WindowWidth",
            None
        ),
        120.0
    )

    # Safety fallback.
    if width <= 0:
        center = 40.0
        width = 120.0

    lo = (
        center
        -
        width / 2.0
    )

    hi = (
        center
        +
        width / 2.0
    )

    windowed = np.clip(
        hu,
        lo,
        hi
    )

    normalized = (
        windowed
        -
        lo
    ) / (
        hi
        -
        lo
    )

    normalized = np.clip(
        normalized,
        0.0,
        1.0,
    ).astype(
        np.float32
    )

    resized = tf.image.resize(
        normalized[..., np.newaxis],
        [224, 224],
        method="bilinear",
    ).numpy()[..., 0]

    resized = np.clip(
        resized,
        0.0,
        1.0,
    ).astype(
        np.float32
    )

    raw_display = normalize_for_display(
        ds.pixel_array
    )

    windowed_display = np.clip(
        normalized * 255.0,
        0,
        255,
    ).astype(
        np.uint8
    )

    return resized[..., np.newaxis], {
        "source_type":
            "dicom",

        "raw":
            raw_display,

        "windowed_full":
            windowed_display,

        "display_image":
            np.clip(
                resized * 255.0,
                0,
                255,
            ).astype(
                np.uint8
            ),

        "hu_min":
            float(
                hu.min()
            ),

        "hu_max":
            float(
                hu.max()
            ),

        "window_center":
            center,

        "window_width":
            width,

        "window_low":
            lo,

        "window_high":
            hi,

        "rows":
            int(
                getattr(
                    ds,
                    "Rows",
                    resized.shape[0],
                )
            ),

        "columns":
            int(
                getattr(
                    ds,
                    "Columns",
                    resized.shape[1],
                )
            ),
    }


# ============================================================
# EDEMA REASON
# ============================================================

def generate_edema_reason(
    probability,
    mask,
    threshold=EDEMA_THRESHOLD,
):
    """
    Explain only what the segmentation output shows.
    This is not a clinical/pathological explanation.
    """
    detected = bool(
        np.any(mask > 0)
    )

    overall_max = float(
        np.max(probability)
    )

    if not detected:

        return (
            f"No region reached the "
            f"{threshold * 100:.0f}% detection "
            f"threshold. The highest model "
            f"probability in the slice was "
            f"{overall_max * 100:.1f}%, below "
            f"the configured threshold."
        )

    ys, xs = np.where(
        mask > 0
    )

    cy = float(
        np.mean(ys)
    )

    cx = float(
        np.mean(xs)
    )

    h, w = mask.shape

    vert = (
        "upper"
        if cy < h / 2.0
        else "lower"
    )

    horiz = (
        "left"
        if cx < w / 2.0
        else "right"
    )

    quadrant = (
        f"{vert}-{horiz}"
    )

    area = (
        mask > 0
    )

    avg_conf = float(
        np.mean(
            probability[area]
        )
    )

    max_conf = float(
        np.max(
            probability[area]
        )
    )

    num_labels, _ = (
        cv2.connectedComponents(
            mask.astype(
                np.uint8
            )
        )
    )

    num_regions = max(
        num_labels - 1,
        1,
    )

    region_word = (
        "region"
        if num_regions == 1
        else "regions"
    )

    affected_pct = round(
        float(
            np.mean(
                mask > 0
            )
        ) * 100.0,
        2,
    )

    return (
        f"The model flagged "
        f"{num_regions} {region_word} covering "
        f"{affected_pct:.2f}% of the analyzed "
        f"slice, located in the "
        f"{quadrant} portion of the image. "
        f"Within the flagged area, the average "
        f"model probability was "
        f"{avg_conf * 100:.1f}% with a peak of "
        f"{max_conf * 100:.1f}%, above the "
        f"{threshold * 100:.0f}% threshold. "
        f"This describes the model's "
        f"segmentation output and is not a "
        f"clinical diagnosis or a statement "
        f"of medical cause."
    )


# ============================================================
# EDEMA INFERENCE
# ============================================================

def run_edema_inference(
    input_path,
    capture_input=None,
):
    """
    Final edema inference for JPG, PNG, or DICOM.
    """

    suffix = (
        input_path.suffix.lower()
    )

    # --------------------------------------------------------
    # JPG / PNG
    # --------------------------------------------------------

    if suffix in (
        ".jpg",
        ".jpeg",
        ".png",
    ):

        if not looks_like_ct_image(
            input_path
        ):
            raise ValueError(
                "This file does not appear to "
                "be a grayscale CT image. "
                "The edema model accepts "
                "compatible brain CT images."
            )

        image, stages = (
            preprocess_edema_image(
                input_path
            )
        )

    # --------------------------------------------------------
    # DICOM
    # --------------------------------------------------------

    elif suffix in (
        ".dcm",
        ".dicom",
    ):

        image, stages = (
            preprocess_edema_dicom(
                input_path
            )
        )

    else:

        raise ValueError(
            "Unsupported edema input format. "
            "Use .jpg, .jpeg, .png, .dcm, "
            "or .dicom."
        )

    # ========================================================
    # RUN TFLITE
    # ========================================================

    if capture_input is not None:
        capture_input(image)

    start = time.perf_counter()

    logits = run_interpreter(
        EDEMA_TFLITE,
        image,
    )[0, :, :, 0]

    elapsed_ms = (
        time.perf_counter()
        -
        start
    ) * 1000.0

    # Raw logits -> probability
    probability = tf.math.sigmoid(
        logits
    ).numpy()

    # Threshold
    mask = (
        probability
        >= EDEMA_THRESHOLD
    ).astype(
        np.uint8
    ) * 255

    detected = bool(
        np.any(mask > 0)
    )

    affected_percent = round(
        float(
            np.mean(
                mask > 0
            )
        ) * 100.0,
        2,
    )

    reason = generate_edema_reason(
        probability,
        mask,
    )

    return (
        probability,
        mask,
        detected,
        affected_percent,
        reason,
        round(
            elapsed_ms,
            2,
        ),
        stages,
    )


# ============================================================
# SAVE EDEMA OUTPUTS
# ============================================================

def save_edema_outputs(
    input_path,
    probability,
    mask,
    stages,
):
    ensure_output_dir()

    base = input_path.stem

    # --------------------------------------------------------
    # Model input display
    # --------------------------------------------------------

    source_array = (
        stages[
            "display_image"
        ]
    )

    # --------------------------------------------------------
    # Original / windowed images
    # --------------------------------------------------------

    output_paths = {}

    if (
        stages["source_type"]
        ==
        "dicom"
    ):

        original_path = (
            OUT_DIR
            / f"{base}_original.png"
        )

        windowed_full_path = (
            OUT_DIR
            / f"{base}_windowed_full.png"
        )

        Image.fromarray(
            stages["raw"]
        ).save(
            original_path
        )

        Image.fromarray(
            stages["windowed_full"]
        ).save(
            windowed_full_path
        )

        output_paths[
            "original_image"
        ] = str(
            original_path
        )

        output_paths[
            "windowed_image"
        ] = str(
            windowed_full_path
        )

    else:

        original = Image.open(
            input_path
        ).convert("L")

        original_array = np.asarray(
            original,
            dtype=np.uint8,
        )

        original_path = (
            OUT_DIR
            / f"{base}_original.png"
        )

        Image.fromarray(
            original_array
        ).save(
            original_path
        )

        output_paths[
            "original_image"
        ] = str(
            original_path
        )

    # --------------------------------------------------------
    # 224x224 preprocessed input
    # --------------------------------------------------------

    preprocessed_path = (
        OUT_DIR
        / f"{base}_preprocessed.png"
    )

    Image.fromarray(
        source_array
    ).save(
        preprocessed_path
    )

    output_paths[
        "preprocessed_image"
    ] = str(
        preprocessed_path
    )

    # --------------------------------------------------------
    # Probability map
    # --------------------------------------------------------

    probability_image = np.clip(
        probability * 255.0,
        0,
        255,
    ).astype(
        np.uint8
    )

    probability_path = (
        OUT_DIR
        / f"{base}_edema_probability.png"
    )

    Image.fromarray(
        probability_image
    ).save(
        probability_path
    )

    output_paths[
        "probability_image"
    ] = str(
        probability_path
    )

    # --------------------------------------------------------
    # Probability heatmap
    # --------------------------------------------------------

    heatmap_color = (
        cv2.applyColorMap(
            probability_image,
            cv2.COLORMAP_JET,
        )
    )

    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB,
    )

    source_rgb = np.stack(
        [source_array] * 3,
        axis=-1,
    )

    heatmap_blend = cv2.addWeighted(
        source_rgb,
        0.58,
        heatmap_color,
        0.42,
        0,
    )

    heatmap_path = (
        OUT_DIR
        / f"{base}_edema_heatmap.png"
    )

    Image.fromarray(
        heatmap_blend
    ).save(
        heatmap_path
    )

    output_paths[
        "heatmap_image"
    ] = str(
        heatmap_path
    )

    # --------------------------------------------------------
    # Binary mask
    # --------------------------------------------------------

    mask_path = (
        OUT_DIR
        / f"{base}_edema_mask.png"
    )

    Image.fromarray(
        mask
    ).save(
        mask_path
    )

    output_paths[
        "mask_image"
    ] = str(
        mask_path
    )

    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = source_rgb.copy()

    red_layer = np.zeros_like(
        overlay
    )

    red_layer[..., 0] = 255

    area = (
        mask > 0
    )

    overlay[area] = (
        0.45
        * overlay[area]
        +
        0.55
        * red_layer[area]
    ).astype(
        np.uint8
    )

    overlay_path = (
        OUT_DIR
        / f"{base}_edema_overlay.png"
    )

    Image.fromarray(
        overlay
    ).save(
        overlay_path
    )

    output_paths[
        "overlay_image"
    ] = str(
        overlay_path
    )

    return output_paths


# ============================================================
# CLI
# ============================================================

def print_usage():
    print(
        "Usage:\n"
        "  Complete CT analysis:\n"
        "    python deployment/final_inference.py all <file.dcm|file.png|file.jpg>\n\n"
        "\n"
        "  JPG / PNG edema:\n"
        "    python deployment/final_inference.py "
        "edema <file.jpg>\n"
        "\n"
        "  DICOM edema:\n"
        "    python deployment/final_inference.py "
        "edema <file.dcm>\n"
        "\n"
        "  DICOM stroke classification:\n"
        "    python deployment/final_inference.py "
        "stroke <file.dcm>"
    )


def main():

    if len(sys.argv) < 3:
        print_usage()
        sys.exit(1)

    task = (
        sys.argv[1]
        .lower()
    )

    input_path = Path(
        sys.argv[2]
    )

    # --------------------------------------------------------
    # Absolute path
    # --------------------------------------------------------

    if not input_path.is_absolute():

        input_path = (
            PROJECT_ROOT
            / input_path
        )

    input_path = (
        input_path.resolve()
    )

    if not input_path.exists():

        print(
            f"Input file not found:\n"
            f"{input_path}"
        )

        sys.exit(1)

    ensure_output_dir()

    if task == "all":
        from deployment.combined_inference import analyze_scan
        try:
            result = analyze_scan(input_path)
            report = OUT_DIR / f"{input_path.stem}_all_result.json"
            report.write_text(json.dumps(result, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"Combined CT analysis failed: {exc}", file=sys.stderr)
            sys.exit(1)
        print(json.dumps(result, indent=2))
        return

    # ========================================================
    # STROKE
    # ========================================================

    if task == "stroke":

        if input_path.suffix.lower() not in (
            ".dcm",
            ".dicom",
        ):

            print(
                "Stroke inference requires "
                "a DICOM (.dcm/.dicom) file."
            )

            sys.exit(1)

        result, stages = (
            run_stroke_inference(
                input_path
            )
        )

        base = input_path.stem

        raw_path = (
            OUT_DIR
            / f"{base}_stage1_raw.png"
        )

        windowed_path = (
            OUT_DIR
            / f"{base}_stage2_windowed.png"
        )

        json_path = (
            OUT_DIR
            / f"{base}_stroke_result.json"
        )

        Image.fromarray(
            stages["raw"]
        ).save(
            raw_path
        )

        Image.fromarray(
            stages["windowed"]
        ).save(
            windowed_path
        )

        result[
            "raw_image"
        ] = str(
            raw_path
        )

        result[
            "display_image"
        ] = str(
            windowed_path
        )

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

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

        print(
            f"\nOutputs saved under: "
            f"{OUT_DIR}/"
        )

        return

    # ========================================================
    # EDEMA
    # ========================================================

    if task == "edema":

        try:

            (
                probability,
                mask,
                detected,
                affected_percent,
                reason,
                inference_ms,
                stages,
            ) = run_edema_inference(
                input_path
            )

        except Exception as exc:

            print(
                f"Edema inference failed:\n{exc}"
            )

            sys.exit(1)

        output_paths = (
            save_edema_outputs(
                input_path,
                probability,
                mask,
                stages,
            )
        )

        result = {

            "task":
                "edema_segmentation",

            "model":
                str(
                    EDEMA_TFLITE.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "model_name":
                "MobileNetV3Small + U-Net V2 Float32",

            "input_file":
                str(input_path),

            "input_type":
                stages[
                    "source_type"
                ],

            "input_size":
                "224x224",

            "threshold":
                EDEMA_THRESHOLD,

            "edema_detected":
                detected,

            "affected_area_percent":
                affected_percent,

            "max_probability":
                round(
                    float(
                        np.max(
                            probability
                        )
                    ),
                    6,
                ),

            "mean_probability":
                round(
                    float(
                        np.mean(
                            probability
                        )
                    ),
                    6,
                ),

            "inference_time_ms":
                inference_ms,

            "reason":
                reason,

            "outputs":
                output_paths,
        }

        # ----------------------------------------------------
        # Add DICOM-specific information
        # ----------------------------------------------------

        if (
            stages[
                "source_type"
            ]
            ==
            "dicom"
        ):

            result[
                "dicom"
            ] = {

                "rows":
                    stages[
                        "rows"
                    ],

                "columns":
                    stages[
                        "columns"
                    ],

                "hu_min":
                    stages[
                        "hu_min"
                    ],

                "hu_max":
                    stages[
                        "hu_max"
                    ],

                "window_center":
                    stages[
                        "window_center"
                    ],

                "window_width":
                    stages[
                        "window_width"
                    ],

                "window_low":
                    stages[
                        "window_low"
                    ],

                "window_high":
                    stages[
                        "window_high"
                    ],
            }

        json_path = (
            OUT_DIR
            / f"{input_path.stem}_edema_result.json"
        )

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

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

        print(
            f"\nOutputs saved under: "
            f"{OUT_DIR}/"
        )

        return

    # ========================================================
    # UNKNOWN TASK
    # ========================================================

    print(
        f"Unknown task: {task}"
    )

    print()

    print_usage()

    sys.exit(1)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
