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
import pandas as pd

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

TEST_CSV = (
    PROJECT_ROOT
    / "dataset/edema_processed/test.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "deployment/final_tflite_full_test_comparison.csv"
)

THRESHOLD = 0.30
BATCH_SIZE = 8


# ============================================================
# ACCEPTANCE CRITERIA
# ============================================================

# These evaluate practical deployment equivalence.
MIN_MEAN_PIXEL_AGREEMENT = 0.999
MIN_MEAN_MASK_IOU = 0.99
MAX_MEAN_PROBABILITY_DIFF = 0.001
MAX_MEAN_DICE_DIFF = 0.005


# ============================================================
# HEADER
# ============================================================

print("=" * 90)
print("FULL KERAS vs TFLITE TEST-SET VERIFICATION")
print("=" * 90)

print()
print("Keras model:")
print(KERAS_MODEL)

print()
print("TFLite model:")
print(TFLITE_MODEL)

print()
print("Test CSV:")
print(TEST_CSV)

print()
print("Threshold:", THRESHOLD)

print()
print("Acceptance criteria:")
print(
    f"Mean pixel agreement >= "
    f"{MIN_MEAN_PIXEL_AGREEMENT}"
)

print(
    f"Mean mask IoU >= "
    f"{MIN_MEAN_MASK_IOU}"
)

print(
    f"Mean probability difference <= "
    f"{MAX_MEAN_PROBABILITY_DIFF}"
)

print(
    f"Mean Dice difference <= "
    f"{MAX_MEAN_DICE_DIFF}"
)


# ============================================================
# CHECK FILES
# ============================================================

for path in [
    KERAS_MODEL,
    TFLITE_MODEL,
    TEST_CSV,
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


# ============================================================
# LOAD KERAS
# ============================================================

print()
print("=" * 90)
print("LOADING KERAS MODEL")
print("=" * 90)

keras_model = tf.keras.models.load_model(
    KERAS_MODEL,
    compile=False
)

print()
print("Input :", keras_model.input_shape)
print("Output:", keras_model.output_shape)
print("Params:", keras_model.count_params())


# ============================================================
# LOAD TFLITE
# ============================================================

print()
print("=" * 90)
print("LOADING TFLITE MODEL")
print("=" * 90)

interpreter = tflite.Interpreter(
    model_path=str(TFLITE_MODEL)
)

interpreter.allocate_tensors()

input_details = (
    interpreter.get_input_details()
)

output_details = (
    interpreter.get_output_details()
)

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]

print()
print(
    "Input shape:",
    input_details[0]["shape"]
)

print(
    "Output shape:",
    output_details[0]["shape"]
)

print(
    "Input dtype:",
    input_details[0]["dtype"]
)

print(
    "Output dtype:",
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
# LOAD TEST DATA
# ============================================================

print()
print("=" * 90)
print("LOADING TEST DATA")
print("=" * 90)

generator = EdemaSegmentationGenerator(
    str(TEST_CSV),
    batch_size=BATCH_SIZE,
    shuffle=False,
    oversample_positive=False
)

print()
print(
    "Test samples:",
    len(generator.df)
)

print(
    "Positive samples:",
    len(generator.positive_indices)
)

print(
    "Negative samples:",
    len(generator.negative_indices)
)


# ============================================================
# STORAGE
# ============================================================

results = []

total_pixels = 0

exact_mask_cases = 0

pixel_agreement_values = []
mask_iou_values = []

mean_probability_diff_values = []
max_probability_diff_values = []

dice_difference_values = []

relative_pixel_diff_values = []

keras_total_predicted = 0
tflite_total_predicted = 0


# ============================================================
# PROCESS TEST SET
# ============================================================

print()
print("=" * 90)
print("RUNNING FULL TEST COMPARISON")
print("=" * 90)

processed = 0


for batch_index in range(
    len(generator)
):

    # --------------------------------------------------------
    # Load batch
    # --------------------------------------------------------

    x, y = generator[
        batch_index
    ]

    x = np.asarray(
        x,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Keras prediction for whole batch
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # TFLite prediction one image at a time
    # --------------------------------------------------------

    for j in range(
        len(x)
    ):

        dataset_index = (
            batch_index * BATCH_SIZE
            + j
        )

        if dataset_index >= len(generator.df):
            continue

        current_x = x[
            j:j + 1
        ]

        current_y = y[
            j:j + 1
        ]

        # ====================================================
        # KERAS
        # ====================================================

        keras_probability = np.squeeze(
            keras_probabilities[j]
        )

        # ====================================================
        # TFLITE
        # ====================================================

        interpreter.set_tensor(
            input_index,
            current_x
        )

        interpreter.invoke()

        tflite_logits = (
            interpreter.get_tensor(
                output_index
            )
        )

        tflite_logits = np.asarray(
            tflite_logits,
            dtype=np.float32
        )

        tflite_probability = np.squeeze(
            tf.nn.sigmoid(
                tflite_logits
            ).numpy()[0]
        )

        # ====================================================
        # PROBABILITY DIFFERENCE
        # ====================================================

        probability_difference = np.abs(
            keras_probability
            -
            tflite_probability
        )

        mean_probability_diff = float(
            probability_difference.mean()
        )

        max_probability_diff = float(
            probability_difference.max()
        )

        # ====================================================
        # BINARY MASKS
        # ====================================================

        keras_mask = (
            keras_probability
            >= THRESHOLD
        )

        tflite_mask = (
            tflite_probability
            >= THRESHOLD
        )

        keras_pixels = int(
            np.sum(
                keras_mask
            )
        )

        tflite_pixels = int(
            np.sum(
                tflite_mask
            )
        )

        keras_total_predicted += (
            keras_pixels
        )

        tflite_total_predicted += (
            tflite_pixels
        )

        # ====================================================
        # PIXEL AGREEMENT
        # ====================================================

        pixel_agreement = float(
            np.mean(
                keras_mask
                ==
                tflite_mask
            )
        )

        total_pixels += (
            keras_mask.size
        )

        pixel_agreement_values.append(
            pixel_agreement
        )

        # ====================================================
        # MASK IOU
        # ====================================================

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

        mask_iou_values.append(
            mask_iou
        )

        # ====================================================
        # EXACT MASK
        # ====================================================

        masks_equal = bool(
            np.array_equal(
                keras_mask,
                tflite_mask
            )
        )

        if masks_equal:

            exact_mask_cases += 1

        # ====================================================
        # GROUND TRUTH
        # ====================================================

        ground_truth = (
            np.squeeze(
                current_y[0]
            )
            > 0.5
        )

        true_pixels = int(
            np.sum(
                ground_truth
            )
        )

        # ====================================================
        # KERAS DICE
        # ====================================================

        keras_intersection = int(
            np.sum(
                ground_truth
                &
                keras_mask
            )
        )

        keras_denominator = (
            true_pixels
            +
            keras_pixels
        )

        if keras_denominator > 0:

            keras_dice = (
                2.0
                * keras_intersection
                /
                keras_denominator
            )

        else:

            keras_dice = 0.0

        # ====================================================
        # TFLITE DICE
        # ====================================================

        tflite_intersection = int(
            np.sum(
                ground_truth
                &
                tflite_mask
            )
        )

        tflite_denominator = (
            true_pixels
            +
            tflite_pixels
        )

        if tflite_denominator > 0:

            tflite_dice = (
                2.0
                * tflite_intersection
                /
                tflite_denominator
            )

        else:

            tflite_dice = 0.0

        dice_difference = abs(
            keras_dice
            -
            tflite_dice
        )

        dice_difference_values.append(
            dice_difference
        )

        # ====================================================
        # RELATIVE PIXEL COUNT DIFFERENCE
        # ====================================================

        if keras_pixels > 0:

            relative_pixel_diff = (
                abs(
                    keras_pixels
                    -
                    tflite_pixels
                )
                /
                keras_pixels
            )

        else:

            relative_pixel_diff = (
                0.0
                if tflite_pixels == 0
                else 1.0
            )

        relative_pixel_diff_values.append(
            relative_pixel_diff
        )

        # ====================================================
        # LABEL / PATH
        # ====================================================

        row = generator.df.iloc[
            dataset_index
        ]

        label = int(
            row["label"]
        )

        patient_id = str(
            row["patient_id"]
        )

        image_path = str(
            row["image_path"]
        )

        # ====================================================
        # SAVE RESULT
        # ====================================================

        results.append({

            "index":
                dataset_index,

            "patient_id":
                patient_id,

            "label":
                label,

            "keras_pixels":
                keras_pixels,

            "tflite_pixels":
                tflite_pixels,

            "pixel_difference":
                abs(
                    keras_pixels
                    -
                    tflite_pixels
                ),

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

            "relative_pixel_diff":
                relative_pixel_diff,

            "masks_equal":
                masks_equal,

            "image_path":
                image_path,
        })

        processed += 1

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (
        (batch_index + 1) % 10 == 0
        or
        batch_index == len(generator) - 1
    ):

        print(
            f"Processed "
            f"{processed}/"
            f"{len(generator.df)}"
        )


# ============================================================
# DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# OVERALL METRICS
# ============================================================

mean_pixel_agreement = float(
    np.mean(
        pixel_agreement_values
    )
)

minimum_pixel_agreement = float(
    np.min(
        pixel_agreement_values
    )
)

mean_mask_iou = float(
    np.mean(
        mask_iou_values
    )
)

minimum_mask_iou = float(
    np.min(
        mask_iou_values
    )
)

mean_probability_diff = float(
    np.mean(
        mean_probability_diff_values
    )
)

# Recalculate from stored values
mean_probability_diff = float(
    results_df[
        "mean_probability_diff"
    ].mean()
)

max_probability_diff = float(
    results_df[
        "max_probability_diff"
    ].max()
)

mean_dice_difference = float(
    results_df[
        "dice_difference"
    ].mean()
)

max_dice_difference = float(
    results_df[
        "dice_difference"
    ].max()
)

mean_relative_pixel_diff = float(
    results_df[
        "relative_pixel_diff"
    ].mean()
)

max_relative_pixel_diff = float(
    results_df[
        "relative_pixel_diff"
    ].max()
)

exact_mask_percentage = (
    exact_mask_cases
    /
    processed
    *
    100.0
)

total_pixel_mismatch_percentage = (
    1.0
    -
    np.sum(
        results_df[
            "pixel_agreement"
        ].values
        * 224
        * 224
    )
    /
    (
        processed
        * 224
        * 224
    )
)
total_pixel_mismatch_percentage *= 100.0


# ============================================================
# WORST CASES
# ============================================================

worst_iou = results_df.sort_values(
    "mask_iou"
).head(10)

worst_probability = results_df.sort_values(
    "max_probability_diff",
    ascending=False
).head(10)

worst_pixel_difference = results_df.sort_values(
    "pixel_difference",
    ascending=False
).head(10)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print()
print("=" * 90)
print("FULL TEST COMPARISON RESULTS")
print("=" * 90)

print()
print(
    "Images tested:",
    processed
)

print(
    "Pixels compared:",
    processed * 224 * 224
)

print()

print(
    "Mean pixel agreement:",
    f"{mean_pixel_agreement:.10f}"
)

print(
    "Minimum pixel agreement:",
    f"{minimum_pixel_agreement:.10f}"
)

print(
    "Mean Keras/TFLite mask IoU:",
    f"{mean_mask_iou:.10f}"
)

print(
    "Minimum Keras/TFLite mask IoU:",
    f"{minimum_mask_iou:.10f}"
)

print()

print(
    "Exact binary mask matches:",
    exact_mask_cases,
    f"/ {processed}"
)

print(
    "Exact mask percentage:",
    f"{exact_mask_percentage:.4f}%"
)

print()

print(
    "Mean probability difference:",
    f"{mean_probability_diff:.10f}"
)

print(
    "Maximum probability difference:",
    f"{max_probability_diff:.10f}"
)

print()

print(
    "Mean Dice difference:",
    f"{mean_dice_difference:.10f}"
)

print(
    "Maximum Dice difference:",
    f"{max_dice_difference:.10f}"
)

print()

print(
    "Mean relative pixel-count difference:",
    f"{mean_relative_pixel_diff:.10f}"
)

print(
    "Maximum relative pixel-count difference:",
    f"{max_relative_pixel_diff:.10f}"
)

print()

print(
    "Total Keras predicted pixels:",
    keras_total_predicted
)

print(
    "Total TFLite predicted pixels:",
    tflite_total_predicted
)

print(
    "Total predicted-pixel difference:",
    abs(
        keras_total_predicted
        -
        tflite_total_predicted
    )
)


# ============================================================
# WORST MASK IOU
# ============================================================

print()
print("=" * 90)
print("10 WORST KERAS/TFLITE MASK IOU CASES")
print("=" * 90)

print()

print(
    worst_iou[
        [
            "index",
            "patient_id",
            "label",
            "keras_pixels",
            "tflite_pixels",
            "pixel_agreement",
            "mask_iou",
            "dice_difference",
        ]
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.8f}"
    )
)


# ============================================================
# WORST PIXEL DIFFERENCES
# ============================================================

print()
print("=" * 90)
print("10 LARGEST PREDICTED-PIXEL DIFFERENCES")
print("=" * 90)

print()

print(
    worst_pixel_difference[
        [
            "index",
            "patient_id",
            "label",
            "keras_pixels",
            "tflite_pixels",
            "pixel_difference",
            "mask_iou",
            "pixel_agreement",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# FINAL DECISION
# ============================================================

print()
print("=" * 90)
print("FINAL TFLITE DECISION")
print("=" * 90)

overall_pass = True

if (
    mean_pixel_agreement
    <
    MIN_MEAN_PIXEL_AGREEMENT
):

    overall_pass = False

if (
    mean_mask_iou
    <
    MIN_MEAN_MASK_IOU
):

    overall_pass = False

if (
    mean_probability_diff
    >
    MAX_MEAN_PROBABILITY_DIFF
):

    overall_pass = False

if (
    mean_dice_difference
    >
    MAX_MEAN_DICE_DIFF
):

    overall_pass = False


print()

if overall_pass:

    print(
        "PASS"
    )

    print()
    print(
        "The final TFLite model is "
        "practically equivalent to the "
        "final Keras model on the full "
        "test set."
    )

else:

    print(
        "REVIEW REQUIRED"
    )

    print()
    print(
        "The full test comparison did not "
        "meet at least one acceptance criterion."
    )

    print()
    print(
        "Inspect the worst-case rows above "
        "before deployment."
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 90)
print("COMPLETE")
print("=" * 90)

print()
print(
    "Comparison CSV:"
)

print(
    OUTPUT_CSV
)

print()
print(
    "No model was modified."
)

print(
    "No training was performed."
)