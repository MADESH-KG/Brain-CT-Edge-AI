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
import numpy as np
import pandas as pd
from PIL import Image

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT
    / "models/checkpoints/edema_mobilenetv3_v2/best_model.keras"
)

VAL_CSV = (
    PROJECT_ROOT
    / "dataset/edema_processed/validation.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "v2_case_diagnostics.csv"
)

THRESHOLD = 0.30


# ============================================================
# CASES TO DIAGNOSE
# ============================================================

# Best positive cases
BEST_POSITIVE = [
    45,
    377,
    431,
]

# Genuine difficult positive cases
DIFFICULT_POSITIVE = [
    508,
    509,
    514,
]

# Negative false-positive cases
NEGATIVE_FALSE_POSITIVE = [
    455,
    459,
    480,
]


CASE_CATEGORIES = {}

for index in BEST_POSITIVE:
    CASE_CATEGORIES[index] = "BEST_POSITIVE"

for index in DIFFICULT_POSITIVE:
    CASE_CATEGORIES[index] = "DIFFICULT_POSITIVE"

for index in NEGATIVE_FALSE_POSITIVE:
    CASE_CATEGORIES[index] = "NEGATIVE_FALSE_POSITIVE"


CASE_INDICES = list(
    CASE_CATEGORIES.keys()
)


# ============================================================
# HEADER
# ============================================================

print("=" * 90)
print("V2 CASE DIAGNOSTIC")
print("=" * 90)

print()
print("Model:")
print(MODEL_PATH)

print()
print("Validation CSV:")
print(VAL_CSV)

print()
print("Threshold:")
print(THRESHOLD)

print()
print("Cases:")
print(CASE_INDICES)


# ============================================================
# CHECK FILES
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

if not VAL_CSV.exists():
    raise FileNotFoundError(
        f"Validation CSV not found:\n{VAL_CSV}"
    )


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 90)
print("LOADING MODEL")
print("=" * 90)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print()
print("Model loaded.")

print(
    "Input shape :",
    model.input_shape
)

print(
    "Output shape:",
    model.output_shape
)


# ============================================================
# LOAD CSV DIRECTLY
# ============================================================

print()
print("=" * 90)
print("LOADING VALIDATION CSV")
print("=" * 90)

df = pd.read_csv(
    VAL_CSV
)

print()
print(
    "Total validation rows:",
    len(df)
)


# ============================================================
# CREATE GENERATOR
# ============================================================

generator = EdemaSegmentationGenerator(
    str(VAL_CSV),
    batch_size=1,
    shuffle=False,
    oversample_positive=False
)


# ============================================================
# DIAGNOSTIC RESULTS
# ============================================================

results = []


# ============================================================
# PROCESS EACH CASE
# ============================================================

print()
print("=" * 90)
print("ANALYZING SELECTED CASES")
print("=" * 90)


for case_index in CASE_INDICES:

    category = CASE_CATEGORIES[
        case_index
    ]

    print()
    print("#" * 90)
    print(
        f"CASE {case_index} | {category}"
    )
    print("#" * 90)

    # --------------------------------------------------------
    # CSV row
    # --------------------------------------------------------

    row = df.iloc[
        case_index
    ]

    image_path_raw = str(
        row["image_path"]
    )

    mask_path_raw = str(
        row["mask_path"]
    )

    label = int(
        row["label"]
    )

    # --------------------------------------------------------
    # Resolve Windows path
    # --------------------------------------------------------

    image_path = (
        PROJECT_ROOT
        / image_path_raw.replace(
            "\\",
            "/"
        )
    )

    mask_path = (
        PROJECT_ROOT
        / mask_path_raw.replace(
            "\\",
            "/"
        )
    )

    # --------------------------------------------------------
    # Print paths
    # --------------------------------------------------------

    print()
    print("Category:")
    print(category)

    print()
    print("Label:")
    print(label)

    print()
    print("Image:")
    print(image_path)

    print()
    print("Mask:")
    print(mask_path)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not image_path.exists():

        print()
        print(
            "ERROR: Image file does not exist."
        )

        continue

    if not mask_path.exists():

        print()
        print(
            "ERROR: Mask file does not exist."
        )

        continue

    # ========================================================
    # RAW IMAGE ANALYSIS
    # ========================================================

    raw_image = Image.open(
        image_path
    ).convert("L")

    raw_array = np.asarray(
        raw_image
    ).astype(
        np.float32
    )

    print()
    print(
        "-" * 70
    )

    print(
        "RAW IMAGE STATISTICS"
    )

    print(
        "-" * 70
    )

    print(
        "Raw size:",
        raw_image.size
    )

    print(
        "Raw dtype:",
        raw_array.dtype
    )

    print(
        "Raw min:",
        float(raw_array.min())
    )

    print(
        "Raw max:",
        float(raw_array.max())
    )

    print(
        "Raw mean:",
        float(raw_array.mean())
    )

    print(
        "Raw std:",
        float(raw_array.std())
    )

    print(
        "Raw median:",
        float(np.median(raw_array))
    )

    print(
        "Raw p01:",
        float(np.percentile(raw_array, 1))
    )

    print(
        "Raw p05:",
        float(np.percentile(raw_array, 5))
    )

    print(
        "Raw p25:",
        float(np.percentile(raw_array, 25))
    )

    print(
        "Raw p50:",
        float(np.percentile(raw_array, 50))
    )

    print(
        "Raw p75:",
        float(np.percentile(raw_array, 75))
    )

    print(
        "Raw p95:",
        float(np.percentile(raw_array, 95))
    )

    print(
        "Raw p99:",
        float(np.percentile(raw_array, 99))
    )

    nonzero_percentage = (
        np.count_nonzero(raw_array)
        /
        raw_array.size
        *
        100.0
    )

    print(
        "Non-zero pixels:",
        f"{nonzero_percentage:.2f}%"
    )

    # ========================================================
    # RAW MASK ANALYSIS
    # ========================================================

    raw_mask = Image.open(
        mask_path
    ).convert("L")

    raw_mask_array = np.asarray(
        raw_mask
    )

    raw_mask_pixels = int(
        np.sum(
            raw_mask_array > 0
        )
    )

    print()
    print(
        "-" * 70
    )

    print(
        "RAW MASK STATISTICS"
    )

    print(
        "-" * 70
    )

    print(
        "Mask size:",
        raw_mask.size
    )

    print(
        "Mask min:",
        int(raw_mask_array.min())
    )

    print(
        "Mask max:",
        int(raw_mask_array.max())
    )

    print(
        "Raw mask pixels:",
        raw_mask_pixels
    )

    # ========================================================
    # GET MODEL INPUT FROM GENERATOR
    # ========================================================

    # Because generator batch_size=1 and shuffle=False,
    # generator[case_index] corresponds to dataframe row
    # case_index.

    x, y = generator[
        case_index
    ]

    image_input = np.asarray(
        x[0]
    ).astype(
        np.float32
    )

    mask_input = np.asarray(
        y[0]
    ).astype(
        np.float32
    )

    # Remove channel dimension
    image_input_2d = np.squeeze(
        image_input
    )

    mask_input_2d = np.squeeze(
        mask_input
    )

    # ========================================================
    # PREPROCESSED IMAGE STATISTICS
    # ========================================================

    print()
    print(
        "-" * 70
    )

    print(
        "MODEL INPUT STATISTICS"
    )

    print(
        "-" * 70
    )

    print(
        "Input shape:",
        image_input.shape
    )

    print(
        "Input min:",
        float(image_input.min())
    )

    print(
        "Input max:",
        float(image_input.max())
    )

    print(
        "Input mean:",
        float(image_input.mean())
    )

    print(
        "Input std:",
        float(image_input.std())
    )

    print(
        "Input median:",
        float(np.median(image_input))
    )

    print(
        "Input p01:",
        float(np.percentile(image_input, 1))
    )

    print(
        "Input p05:",
        float(np.percentile(image_input, 5))
    )

    print(
        "Input p25:",
        float(np.percentile(image_input, 25))
    )

    print(
        "Input p50:",
        float(np.percentile(image_input, 50))
    )

    print(
        "Input p75:",
        float(np.percentile(image_input, 75))
    )

    print(
        "Input p95:",
        float(np.percentile(image_input, 95))
    )

    print(
        "Input p99:",
        float(np.percentile(image_input, 99))
    )

    input_nonzero_percentage = (
        np.count_nonzero(image_input)
        /
        image_input.size
        *
        100.0
    )

    print(
        "Input non-zero pixels:",
        f"{input_nonzero_percentage:.2f}%"
    )

    # ========================================================
    # VERIFY MASK
    # ========================================================

    true_pixels = int(
        np.sum(
            mask_input_2d > 0.5
        )
    )

    print()
    print(
        "Generator mask pixels:",
        true_pixels
    )

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    print()
    print(
        "Running model prediction..."
    )

    logits = model.predict(
        x,
        verbose=0
    )

    logits_2d = np.squeeze(
        logits[0]
    )

    probabilities = tf.nn.sigmoid(
        logits
    ).numpy()

    probability_2d = np.squeeze(
        probabilities[0]
    )

    binary_prediction = (
        probability_2d
        >= THRESHOLD
    ).astype(
        np.float32
    )

    predicted_pixels = int(
        np.sum(
            binary_prediction
        )
    )

    # ========================================================
    # LOGIT STATISTICS
    # ========================================================

    print()
    print(
        "-" * 70
    )

    print(
        "RAW LOGIT STATISTICS"
    )

    print(
        "-" * 70
    )

    print(
        "Logit min:",
        float(logits_2d.min())
    )

    print(
        "Logit max:",
        float(logits_2d.max())
    )

    print(
        "Logit mean:",
        float(logits_2d.mean())
    )

    print(
        "Logit std:",
        float(logits_2d.std())
    )

    print(
        "Logit median:",
        float(np.median(logits_2d))
    )

    # ========================================================
    # PROBABILITY STATISTICS
    # ========================================================

    print()
    print(
        "-" * 70
    )

    print(
        "PROBABILITY STATISTICS"
    )

    print(
        "-" * 70
    )

    print(
        "Probability min:",
        float(probability_2d.min())
    )

    print(
        "Probability max:",
        float(probability_2d.max())
    )

    print(
        "Probability mean:",
        float(probability_2d.mean())
    )

    print(
        "Probability std:",
        float(probability_2d.std())
    )

    print(
        "Probability p50:",
        float(np.percentile(
            probability_2d,
            50
        ))
    )

    print(
        "Probability p90:",
        float(np.percentile(
            probability_2d,
            90
        ))
    )

    print(
        "Probability p95:",
        float(np.percentile(
            probability_2d,
            95
        ))
    )

    print(
        "Probability p99:",
        float(np.percentile(
            probability_2d,
            99
        ))
    )

    # ========================================================
    # PIXELS ABOVE THRESHOLDS
    # ========================================================

    print()
    print(
        "-" * 70
    )

    print(
        "PIXELS ABOVE PROBABILITY THRESHOLDS"
    )

    print(
        "-" * 70
    )

    threshold_counts = {}

    for t in [
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
    ]:

        count = int(
            np.sum(
                probability_2d >= t
            )
        )

        threshold_counts[
            t
        ] = count

        print(
            f">= {t:.2f}: {count}"
        )

    # ========================================================
    # DICE / IOU
    # ========================================================

    ground_truth = (
        mask_input_2d > 0.5
    ).astype(
        np.float32
    )

    intersection = float(
        np.sum(
            ground_truth
            *
            binary_prediction
        )
    )

    predicted_area = float(
        np.sum(
            binary_prediction
        )
    )

    ground_truth_area = float(
        np.sum(
            ground_truth
        )
    )

    union = (
        ground_truth_area
        +
        predicted_area
        -
        intersection
    )

    if ground_truth_area > 0:

        dice = (
            2.0 * intersection
            + 1e-6
        ) / (
            ground_truth_area
            +
            predicted_area
            +
            1e-6
        )

        iou = (
            intersection
            + 1e-6
        ) / (
            union
            + 1e-6
        )

    else:

        dice = 0.0
        iou = 0.0

    # ========================================================
    # FINAL CASE SUMMARY
    # ========================================================

    print()
    print(
        "-" * 70
    )

    print(
        "CASE SUMMARY"
    )

    print(
        "-" * 70
    )

    print(
        "Category:",
        category
    )

    print(
        "Index:",
        case_index
    )

    print(
        "Label:",
        label
    )

    print(
        "Ground-truth pixels:",
        int(ground_truth_area)
    )

    print(
        "Predicted pixels:",
        int(predicted_area)
    )

    print(
        "Intersection:",
        int(intersection)
    )

    print(
        "Dice:",
        f"{dice:.6f}"
    )

    print(
        "IoU:",
        f"{iou:.6f}"
    )

    # ========================================================
    # STORE RESULT
    # ========================================================

    result = {

        "index":
            case_index,

        "category":
            category,

        "label":
            label,

        "raw_width":
            raw_image.size[0],

        "raw_height":
            raw_image.size[1],

        "raw_min":
            float(raw_array.min()),

        "raw_max":
            float(raw_array.max()),

        "raw_mean":
            float(raw_array.mean()),

        "raw_std":
            float(raw_array.std()),

        "raw_median":
            float(np.median(raw_array)),

        "raw_p01":
            float(np.percentile(
                raw_array,
                1
            )),

        "raw_p05":
            float(np.percentile(
                raw_array,
                5
            )),

        "raw_p95":
            float(np.percentile(
                raw_array,
                95
            )),

        "raw_p99":
            float(np.percentile(
                raw_array,
                99
            )),

        "raw_nonzero_percent":
            nonzero_percentage,

        "input_min":
            float(image_input.min()),

        "input_max":
            float(image_input.max()),

        "input_mean":
            float(image_input.mean()),

        "input_std":
            float(image_input.std()),

        "input_median":
            float(np.median(image_input)),

        "input_p01":
            float(np.percentile(
                image_input,
                1
            )),

        "input_p05":
            float(np.percentile(
                image_input,
                5
            )),

        "input_p95":
            float(np.percentile(
                image_input,
                95
            )),

        "input_p99":
            float(np.percentile(
                image_input,
                99
            )),

        "input_nonzero_percent":
            input_nonzero_percentage,

        "true_pixels":
            int(ground_truth_area),

        "predicted_pixels":
            int(predicted_area),

        "intersection":
            int(intersection),

        "dice":
            float(dice),

        "iou":
            float(iou),

        "logit_min":
            float(logits_2d.min()),

        "logit_max":
            float(logits_2d.max()),

        "logit_mean":
            float(logits_2d.mean()),

        "logit_std":
            float(logits_2d.std()),

        "probability_min":
            float(probability_2d.min()),

        "probability_max":
            float(probability_2d.max()),

        "probability_mean":
            float(probability_2d.mean()),

        "probability_std":
            float(probability_2d.std()),

        "probability_p50":
            float(np.percentile(
                probability_2d,
                50
            )),

        "probability_p90":
            float(np.percentile(
                probability_2d,
                90
            )),

        "probability_p95":
            float(np.percentile(
                probability_2d,
                95
            )),

        "probability_p99":
            float(np.percentile(
                probability_2d,
                99
            )),

        "pixels_ge_010":
            threshold_counts[0.10],

        "pixels_ge_020":
            threshold_counts[0.20],

        "pixels_ge_030":
            threshold_counts[0.30],

        "pixels_ge_040":
            threshold_counts[0.40],

        "pixels_ge_050":
            threshold_counts[0.50],

        "pixels_ge_060":
            threshold_counts[0.60],

        "pixels_ge_070":
            threshold_counts[0.70],

        "pixels_ge_080":
            threshold_counts[0.80],

        "pixels_ge_090":
            threshold_counts[0.90],

        "image_path":
            image_path_raw,

        "mask_path":
            mask_path_raw,
    }

    results.append(
        result
    )


# ============================================================
# SAVE CSV
# ============================================================

print()
print("=" * 90)
print("SAVING DIAGNOSTIC RESULTS")
print("=" * 90)

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)

print()
print(
    "Saved:"
)

print(
    OUTPUT_CSV
)


# ============================================================
# COMPARISON TABLE
# ============================================================

print()
print("=" * 90)
print("COMPARISON TABLE")
print("=" * 90)

columns = [
    "index",
    "category",
    "label",
    "raw_mean",
    "raw_std",
    "input_mean",
    "input_std",
    "true_pixels",
    "predicted_pixels",
    "logit_min",
    "logit_max",
    "logit_mean",
    "probability_max",
    "pixels_ge_030",
    "pixels_ge_050",
    "dice",
    "iou",
]

print()

print(
    results_df[
        columns
    ].to_string(
        index=False
    )
)


# ============================================================
# GROUP SUMMARY
# ============================================================

print()
print("=" * 90)
print("GROUP SUMMARY")
print("=" * 90)

for category in [
    "BEST_POSITIVE",
    "DIFFICULT_POSITIVE",
    "NEGATIVE_FALSE_POSITIVE",
]:

    group = results_df[
        results_df["category"]
        == category
    ]

    print()
    print(
        category
    )

    print(
        "Mean raw intensity:",
        f"{group['raw_mean'].mean():.6f}"
    )

    print(
        "Mean raw std:",
        f"{group['raw_std'].mean():.6f}"
    )

    print(
        "Mean model input:",
        f"{group['input_mean'].mean():.6f}"
    )

    print(
        "Mean input std:",
        f"{group['input_std'].mean():.6f}"
    )

    print(
        "Mean max probability:",
        f"{group['probability_max'].mean():.6f}"
    )

    print(
        "Mean predicted pixels:",
        f"{group['predicted_pixels'].mean():.2f}"
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 90)
print("DIAGNOSTIC COMPLETE")
print("=" * 90)

print()
print(
    "Diagnostic CSV:"
)

print(
    OUTPUT_CSV
)

print()
print(
    "No model files were modified."
)

print(
    "No training was performed."
)