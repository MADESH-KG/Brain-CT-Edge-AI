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

TEST_CSV = (
    PROJECT_ROOT
    / "dataset/edema_processed/test.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "v2_test_patient_results.csv"
)

THRESHOLD = 0.30
BATCH_SIZE = 8
SMOOTH = 1e-6


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("V2 FINAL TEST-SET EVALUATION")
print("=" * 80)

print()
print("Model:")
print(MODEL_PATH)

print()
print("Test CSV:")
print(TEST_CSV)

print()
print("Threshold:", THRESHOLD)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 80)
print("LOADING MODEL")
print("=" * 80)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded.")
print("Input :", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# LOAD TEST CSV
# ============================================================

df = pd.read_csv(
    TEST_CSV
)

print()
print("=" * 80)
print("TEST DATA")
print("=" * 80)

print(
    "Test samples:",
    len(df)
)

print(
    "Test patients:",
    df["patient_id"].nunique()
)

print(
    "Patient IDs:",
    sorted(
        df["patient_id"].astype(str).unique()
    )
)


# ============================================================
# GENERATOR
# ============================================================

generator = EdemaSegmentationGenerator(
    str(TEST_CSV),
    batch_size=BATCH_SIZE,
    shuffle=False,
    oversample_positive=False
)


# ============================================================
# GLOBAL METRICS
# ============================================================

positive_dice_values = []
positive_iou_values = []

positive_detected = 0
positive_with_mask = 0

negative_fp_images = 0
negative_images = 0

positive_true_pixels = []
positive_predicted_pixels = []

all_results = []


# ============================================================
# PATIENT METRICS
# ============================================================

patient_data = {}


# ============================================================
# RUN TEST
# ============================================================

print()
print("=" * 80)
print("RUNNING TEST SET")
print("=" * 80)

for batch_index in range(len(generator)):

    x, y = generator[batch_index]

    logits = model.predict(
        x,
        verbose=0
    )

    probabilities = tf.nn.sigmoid(
        logits
    ).numpy()

    start = batch_index * BATCH_SIZE

    for j in range(len(x)):

        dataset_index = start + j

        if dataset_index >= len(df):
            continue

        patient_id = str(
            df.iloc[dataset_index]["patient_id"]
        )

        label = int(
            df.iloc[dataset_index]["label"]
        )

        mask = np.squeeze(y[j])

        probability = np.squeeze(
            probabilities[j]
        )

        prediction = (
            probability >= THRESHOLD
        ).astype(np.float32)

        true_pixels = float(
            np.sum(mask > 0.5)
        )

        predicted_pixels = float(
            np.sum(prediction)
        )

        intersection = float(
            np.sum(
                (mask > 0.5) * prediction
            )
        )

        union = (
            true_pixels
            + predicted_pixels
            - intersection
        )

        # ----------------------------------------------------
        # Positive sample
        # ----------------------------------------------------

        if label == 1 and true_pixels > 0:

            positive_with_mask += 1

            dice = (
                2.0 * intersection
                + SMOOTH
            ) / (
                true_pixels
                + predicted_pixels
                + SMOOTH
            )

            iou = (
                intersection
                + SMOOTH
            ) / (
                union
                + SMOOTH
            )

            positive_dice_values.append(dice)
            positive_iou_values.append(iou)

            positive_true_pixels.append(
                true_pixels
            )

            positive_predicted_pixels.append(
                predicted_pixels
            )

            if predicted_pixels > 0:
                positive_detected += 1

        # ----------------------------------------------------
        # Negative sample
        # ----------------------------------------------------

        if label == 0:

            negative_images += 1

            if predicted_pixels > 0:
                negative_fp_images += 1

        # ----------------------------------------------------
        # Patient entry
        # ----------------------------------------------------

        if patient_id not in patient_data:

            patient_data[patient_id] = {
                "positive_dice": [],
                "positive_iou": [],
                "positive_mask_slices": 0,
                "positive_detected": 0,
                "negative_slices": 0,
                "negative_fp": 0,
            }

        p = patient_data[patient_id]

        if label == 1 and true_pixels > 0:

            p["positive_mask_slices"] += 1

            p["positive_dice"].append(dice)

            p["positive_iou"].append(iou)

            if predicted_pixels > 0:
                p["positive_detected"] += 1

        elif label == 0:

            p["negative_slices"] += 1

            if predicted_pixels > 0:
                p["negative_fp"] += 1

        all_results.append({
            "index": dataset_index,
            "patient_id": patient_id,
            "label": label,
            "true_pixels": true_pixels,
            "predicted_pixels": predicted_pixels,
            "max_probability": float(
                probability.max()
            ),
        })

    if (
        (batch_index + 1) % 10 == 0
        or batch_index == len(generator) - 1
    ):

        print(
            f"Processed {min((batch_index + 1) * BATCH_SIZE, len(df))}/{len(df)}"
        )


# ============================================================
# GLOBAL RESULTS
# ============================================================

positive_dice = float(
    np.mean(
        positive_dice_values
    )
)

positive_iou = float(
    np.mean(
        positive_iou_values
    )
)

detection_rate = (
    positive_detected
    /
    positive_with_mask
)

fp_rate = (
    negative_fp_images
    /
    negative_images
)


# ============================================================
# PATIENT TABLE
# ============================================================

patient_rows = []

for patient_id in sorted(
    patient_data.keys(),
    key=lambda x: int(x)
):

    p = patient_data[patient_id]

    if len(p["positive_dice"]) > 0:

        mean_dice = float(
            np.mean(
                p["positive_dice"]
            )
        )

        mean_iou = float(
            np.mean(
                p["positive_iou"]
            )
        )

        patient_detection = (
            p["positive_detected"]
            /
            p["positive_mask_slices"]
        )

    else:

        mean_dice = np.nan
        mean_iou = np.nan
        patient_detection = np.nan

    if p["negative_slices"] > 0:

        patient_fp = (
            p["negative_fp"]
            /
            p["negative_slices"]
        )

    else:

        patient_fp = np.nan

    patient_rows.append({
        "patient_id": patient_id,
        "positive_mask_slices":
            p["positive_mask_slices"],
        "mean_positive_dice":
            mean_dice,
        "mean_positive_iou":
            mean_iou,
        "positive_detection_rate":
            patient_detection,
        "negative_false_positive_rate":
            patient_fp,
    })


patient_df = pd.DataFrame(
    patient_rows
)

patient_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print()
print("=" * 80)
print("FINAL TEST RESULTS")
print("=" * 80)

print()
print(
    "Positive mask slices:",
    positive_with_mask
)

print(
    "Positive Dice:",
    f"{positive_dice:.6f}"
)

print(
    "Positive IoU:",
    f"{positive_iou:.6f}"
)

print(
    "Positive detection rate:",
    f"{detection_rate:.6f}"
)

print(
    "Negative false-positive rate:",
    f"{fp_rate:.6f}"
)

print(
    "Mean positive true pixels:",
    f"{np.mean(positive_true_pixels):.2f}"
)

print(
    "Mean positive predicted pixels:",
    f"{np.mean(positive_predicted_pixels):.2f}"
)


# ============================================================
# PATIENT RESULTS
# ============================================================

print()
print("=" * 80)
print("TEST PATIENT RESULTS")
print("=" * 80)

print()

print(
    patient_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# SUMMARY
# ============================================================

valid_patient_df = patient_df.dropna(
    subset=["mean_positive_dice"]
)

print()
print("=" * 80)
print("TEST PATIENT SUMMARY")
print("=" * 80)

print()

print(
    "Test patients:",
    len(patient_df)
)

print(
    "Patients with positive masks:",
    len(valid_patient_df)
)

print(
    "Mean patient Dice:",
    f"{valid_patient_df['mean_positive_dice'].mean():.6f}"
)

print(
    "Median patient Dice:",
    f"{valid_patient_df['mean_positive_dice'].median():.6f}"
)

print(
    "Worst patient Dice:",
    f"{valid_patient_df['mean_positive_dice'].min():.6f}"
)

print(
    "Best patient Dice:",
    f"{valid_patient_df['mean_positive_dice'].max():.6f}"
)


# ============================================================
# SAVE COMPLETE
# ============================================================

print()
print("=" * 80)
print("TEST EVALUATION COMPLETE")
print("=" * 80)

print()
print(
    "Saved:"
)

print(
    OUTPUT_CSV
)

print()
print(
    "Model was not modified."
)

print(
    "Training was not performed."
)
