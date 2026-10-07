import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
import tensorflow.lite as tflite
import numpy as np

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)


# ============================================================
# CONFIGURATION
# ============================================================

KERAS_MODEL = (
    PROJECT_ROOT
    / "models/edema_mobilenetv3_final.keras"
)

TFLITE_MODEL = (
    PROJECT_ROOT
    / "deployment/edema_mobilenetv3_final_float32.tflite"
)

VAL_CSV = (
    PROJECT_ROOT
    / "dataset/edema_processed/validation.csv"
)

THRESHOLD = 0.30

# Representative validation cases:
#
# 45, 377, 431 = good positive cases
# 508, 509, 514 = difficult positive cases
# 455, 459, 480 = negative false-positive cases
#
# Additional normal positive/negative cases:
# 61, 120, 300
TEST_INDICES = [
    45,
    377,
    431,
    508,
    509,
    514,
    455,
    459,
    480,
    61,
    120,
    300,
]


# ============================================================
# PASS CRITERIA
# ============================================================

# We evaluate the actual deployed binary mask.
#
# Raw logits can differ numerically after conversion while
# still producing effectively identical segmentation masks.

MIN_PIXEL_AGREEMENT = 0.999
MIN_MASK_IOU = 0.97
MAX_MEAN_PROBABILITY_DIFF = 0.001
MAX_DICE_DIFFERENCE = 0.01
MAX_PIXEL_COUNT_RELATIVE_DIFF = 0.02


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("FINAL KERAS vs TFLITE DEPLOYMENT VERIFICATION")
print("=" * 80)

print()
print("Keras:")
print(KERAS_MODEL)

print()
print("TFLite:")
print(TFLITE_MODEL)

print()
print("Threshold:", THRESHOLD)

print()
print("Test cases:")
print(TEST_INDICES)


# ============================================================
# CHECK FILES
# ============================================================

if not KERAS_MODEL.exists():
    raise FileNotFoundError(
        f"Keras model not found:\n{KERAS_MODEL}"
    )

if not TFLITE_MODEL.exists():
    raise FileNotFoundError(
        f"TFLite model not found:\n{TFLITE_MODEL}"
    )

if not VAL_CSV.exists():
    raise FileNotFoundError(
        f"Validation CSV not found:\n{VAL_CSV}"
    )


# ============================================================
# LOAD KERAS
# ============================================================

print()
print("=" * 80)
print("LOADING KERAS")
print("=" * 80)

keras_model = tf.keras.models.load_model(
    KERAS_MODEL,
    compile=False
)

print(
    "Input:",
    keras_model.input_shape
)

print(
    "Output:",
    keras_model.output_shape
)


# ============================================================
# LOAD TFLITE
# ============================================================

print()
print("=" * 80)
print("LOADING TFLITE")
print("=" * 80)

interpreter = tflite.Interpreter(
    model_path=str(TFLITE_MODEL)
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]

print()
print("TFLite input shape:")
print(input_details[0]["shape"])

print(
    "TFLite input dtype:",
    input_details[0]["dtype"]
)

print()
print("TFLite output shape:")
print(output_details[0]["shape"])

print(
    "TFLite output dtype:",
    output_details[0]["dtype"]
)


# ============================================================
# INTERFACE CHECK
# ============================================================

expected_shape = (
    1,
    224,
    224,
    1
)

if tuple(
    input_details[0]["shape"]
) != expected_shape:

    raise RuntimeError(
        "Unexpected TFLite input shape."
    )

if tuple(
    output_details[0]["shape"]
) != expected_shape:

    raise RuntimeError(
        "Unexpected TFLite output shape."
    )

if (
    input_details[0]["dtype"]
    != np.float32
):

    raise RuntimeError(
        "TFLite input is not float32."
    )

if (
    output_details[0]["dtype"]
    != np.float32
):

    raise RuntimeError(
        "TFLite output is not float32."
    )

print()
print("Interface check: PASS")


# ============================================================
# LOAD GENERATOR
# ============================================================

print()
print("=" * 80)
print("LOADING VALIDATION DATA")
print("=" * 80)

generator = EdemaSegmentationGenerator(
    str(VAL_CSV),
    batch_size=1,
    shuffle=False,
    oversample_positive=False
)

print(
    "Validation samples:",
    len(generator.df)
)


# ============================================================
# STORAGE FOR SUMMARY
# ============================================================

case_results = []

all_passed = True


# ============================================================
# TEST EACH CASE
# ============================================================

for dataset_index in TEST_INDICES:

    print()
    print("=" * 80)
    print(
        f"CASE {dataset_index}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # LOAD INPUT
    # --------------------------------------------------------

    x, y = generator[
        dataset_index
    ]

    x = np.asarray(
        x,
        dtype=np.float32
    )

    mask = np.squeeze(
        y[0]
    )

    row = generator.df.iloc[
        dataset_index
    ]

    label = int(
        row["label"]
    )

    image_path = str(
        row["image_path"]
    )

    print()
    print("Label:", label)

    print(
        "Image:",
        image_path
    )

    # ========================================================
    # KERAS
    # ========================================================

    keras_logits = keras_model.predict(
        x,
        verbose=0
    )

    keras_logits = np.asarray(
        keras_logits,
        dtype=np.float32
    )

    keras_probabilities = (
        tf.nn.sigmoid(
            keras_logits
        ).numpy()
    )

    keras_prob = np.squeeze(
        keras_probabilities[0]
    )

    # ========================================================
    # TFLITE
    # ========================================================

    interpreter.set_tensor(
        input_index,
        x
    )

    interpreter.invoke()

    tflite_logits = interpreter.get_tensor(
        output_index
    )

    tflite_logits = np.asarray(
        tflite_logits,
        dtype=np.float32
    )

    tflite_probabilities = (
        tf.nn.sigmoid(
            tflite_logits
        ).numpy()
    )

    tflite_prob = np.squeeze(
        tflite_probabilities[0]
    )

    # ========================================================
    # PROBABILITY DIFFERENCE
    # ========================================================

    probability_diff = np.abs(
        keras_prob
        -
        tflite_prob
    )

    mean_probability_diff = float(
        probability_diff.mean()
    )

    max_probability_diff = float(
        probability_diff.max()
    )

    # ========================================================
    # BINARY MASKS
    # ========================================================

    keras_mask = (
        keras_prob >= THRESHOLD
    )

    tflite_mask = (
        tflite_prob >= THRESHOLD
    )

    keras_pixels = int(
        np.sum(keras_mask)
    )

    tflite_pixels = int(
        np.sum(tflite_mask)
    )

    # ========================================================
    # PIXEL AGREEMENT
    # ========================================================

    pixel_agreement = float(
        np.mean(
            keras_mask
            ==
            tflite_mask
        )
    )

    # ========================================================
    # MASK IOU
    # ========================================================

    intersection = int(
        np.sum(
            keras_mask
            &
            tflite_mask
        )
    )

    union = int(
        np.sum(
            keras_mask
            |
            tflite_mask
        )
    )

    if union > 0:

        mask_iou = (
            intersection
            /
            union
        )

    else:

        mask_iou = 1.0

    # ========================================================
    # GROUND TRUTH
    # ========================================================

    ground_truth = (
        mask > 0.5
    )

    true_pixels = int(
        np.sum(
            ground_truth
        )
    )

    # ========================================================
    # KERAS DICE
    # ========================================================

    keras_intersection = int(
        np.sum(
            ground_truth
            &
            keras_mask
        )
    )

    keras_union_pixels = (
        true_pixels
        +
        keras_pixels
    )

    if keras_union_pixels > 0:

        keras_dice = (
            2.0
            *
            keras_intersection
            /
            keras_union_pixels
        )

    else:

        keras_dice = 0.0

    # ========================================================
    # TFLITE DICE
    # ========================================================

    tflite_intersection = int(
        np.sum(
            ground_truth
            &
            tflite_mask
        )
    )

    tflite_union_pixels = (
        true_pixels
        +
        tflite_pixels
    )

    if tflite_union_pixels > 0:

        tflite_dice = (
            2.0
            *
            tflite_intersection
            /
            tflite_union_pixels
        )

    else:

        tflite_dice = 0.0

    dice_difference = abs(
        keras_dice
        -
        tflite_dice
    )

    # ========================================================
    # PIXEL COUNT DIFFERENCE
    # ========================================================

    if keras_pixels > 0:

        pixel_count_relative_diff = (
            abs(
                keras_pixels
                -
                tflite_pixels
            )
            /
            keras_pixels
        )

    else:

        pixel_count_relative_diff = (
            0.0
            if tflite_pixels == 0
            else 1.0
        )

    # ========================================================
    # RAW LOGIT INFORMATION
    # ========================================================

    raw_logit_difference = np.abs(
        keras_logits
        -
        tflite_logits
    )

    raw_max_diff = float(
        raw_logit_difference.max()
    )

    raw_mean_diff = float(
        raw_logit_difference.mean()
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print()
    print("-" * 80)

    print(
        "Keras predicted pixels:",
        keras_pixels
    )

    print(
        "TFLite predicted pixels:",
        tflite_pixels
    )

    print(
        "Ground-truth pixels:",
        true_pixels
    )

    print()

    print(
        "Mean probability diff:",
        f"{mean_probability_diff:.8f}"
    )

    print(
        "Max probability diff:",
        f"{max_probability_diff:.8f}"
    )

    print()

    print(
        "Pixel agreement:",
        f"{pixel_agreement:.8f}"
    )

    print(
        "Keras/TFLite mask IoU:",
        f"{mask_iou:.8f}"
    )

    print()

    print(
        "Keras Dice:",
        f"{keras_dice:.8f}"
    )

    print(
        "TFLite Dice:",
        f"{tflite_dice:.8f}"
    )

    print(
        "Dice difference:",
        f"{dice_difference:.8f}"
    )

    print()

    print(
        "Relative pixel-count difference:",
        f"{pixel_count_relative_diff:.8f}"
    )

    print()

    print(
        "Raw-logit mean difference:",
        f"{raw_mean_diff:.8f}"
    )

    print(
        "Raw-logit max difference:",
        f"{raw_max_diff:.8f}"
    )

    # ========================================================
    # CASE PASS/FAIL
    # ========================================================

    case_passed = True

    if (
        pixel_agreement
        <
        MIN_PIXEL_AGREEMENT
    ):
        case_passed = False

    if (
        mask_iou
        <
        MIN_MASK_IOU
    ):
        case_passed = False

    if (
        mean_probability_diff
        >
        MAX_MEAN_PROBABILITY_DIFF
    ):
        case_passed = False

    if (
        dice_difference
        >
        MAX_DICE_DIFFERENCE
    ):
        case_passed = False

    if (
        pixel_count_relative_diff
        >
        MAX_PIXEL_COUNT_RELATIVE_DIFF
    ):
        case_passed = False

    if case_passed:

        print()
        print(
            "CASE RESULT: PASS"
        )

    else:

        print()
        print(
            "CASE RESULT: FAIL"
        )

        all_passed = False

    case_results.append({

        "index":
            dataset_index,

        "label":
            label,

        "keras_pixels":
            keras_pixels,

        "tflite_pixels":
            tflite_pixels,

        "pixel_agreement":
            pixel_agreement,

        "mask_iou":
            mask_iou,

        "mean_probability_diff":
            mean_probability_diff,

        "max_probability_diff":
            max_probability_diff,

        "keras_dice":
            keras_dice,

        "tflite_dice":
            tflite_dice,

        "dice_difference":
            dice_difference,

        "pixel_count_relative_diff":
            pixel_count_relative_diff,

        "raw_mean_diff":
            raw_mean_diff,

        "raw_max_diff":
            raw_max_diff,

        "passed":
            case_passed,
    })


# ============================================================
# OVERALL SUMMARY
# ============================================================

print()
print("=" * 80)
print("OVERALL SUMMARY")
print("=" * 80)

print()

passed_count = sum(
    int(
        result["passed"]
    )
    for result in case_results
)

failed_count = (
    len(case_results)
    -
    passed_count
)

print(
    "Cases tested:",
    len(case_results)
)

print(
    "Cases passed:",
    passed_count
)

print(
    "Cases failed:",
    failed_count
)

print()

print(
    "Minimum pixel agreement:",
    f"{min(
        r["pixel_agreement"]
        for r in case_results
    ):.8f}"
)

print(
    "Minimum mask IoU:",
    f"{min(
        r["mask_iou"]
        for r in case_results
    ):.8f}"
)

print(
    "Maximum mean probability diff:",
    f"{max(
        r["mean_probability_diff"]
        for r in case_results
    ):.8f}"
)

print(
    "Maximum Dice difference:",
    f"{max(
        r["dice_difference"]
        for r in case_results
    ):.8f}"
)


# ============================================================
# FINAL DECISION
# ============================================================

print()
print("=" * 80)
print("FINAL TFLITE VERIFICATION")
print("=" * 80)

if all_passed:

    print()
    print(
        "PASS"
    )

    print()
    print(
        "The final TFLite model produces "
        "effectively equivalent segmentation "
        "to the final Keras model."
    )

    print()
    print(
        "The TFLite model can proceed "
        "to application integration."
    )

else:

    print()
    print(
        "FAIL"
    )

    print()
    print(
        "At least one representative case "
        "exceeded the deployment tolerance."
    )

    print()
    print(
        "Do not integrate the TFLite model yet."
    )

print()
print("=" * 80)