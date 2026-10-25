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

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)


# ============================================================
# CONFIGURATION
# ============================================================

V2_MODEL = (
    PROJECT_ROOT
    / "models/checkpoints/edema_mobilenetv3_v2/best_model.keras"
)

V5_MODEL = (
    PROJECT_ROOT
    / "models/checkpoints/edema_mobilenetv3_v5/best_model.keras"
)

VAL_CSV = (
    PROJECT_ROOT
    / "dataset/edema_processed/validation.csv"
)

THRESHOLDS = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]

BATCH_SIZE = 8

SMOOTH = 1e-6


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("V2 vs V5 EDEMA SEGMENTATION THRESHOLD COMPARISON")
print("=" * 80)

print()
print("V2 model:")
print(V2_MODEL)

print()
print("V5 model:")
print(V5_MODEL)

print()
print("Validation CSV:")
print(VAL_CSV)


# ============================================================
# CHECK FILES
# ============================================================

if not V2_MODEL.exists():
    raise FileNotFoundError(
        f"V2 model not found:\n{V2_MODEL}"
    )

if not V5_MODEL.exists():
    raise FileNotFoundError(
        f"V5 model not found:\n{V5_MODEL}"
    )

if not VAL_CSV.exists():
    raise FileNotFoundError(
        f"Validation CSV not found:\n{VAL_CSV}"
    )


# ============================================================
# LOAD MODELS
# ============================================================

print()
print("=" * 80)
print("LOADING MODELS")
print("=" * 80)

print()
print("Loading V2...")

model_v2 = tf.keras.models.load_model(
    V2_MODEL,
    compile=False
)

print("V2 loaded.")
print("Input :", model_v2.input_shape)
print("Output:", model_v2.output_shape)

print()
print("Loading V5...")

model_v5 = tf.keras.models.load_model(
    V5_MODEL,
    compile=False
)

print("V5 loaded.")
print("Input :", model_v5.input_shape)
print("Output:", model_v5.output_shape)


# ============================================================
# LOAD VALIDATION GENERATOR
# ============================================================

print()
print("=" * 80)
print("LOADING VALIDATION DATASET")
print("=" * 80)

generator = EdemaSegmentationGenerator(
    str(VAL_CSV),
    batch_size=BATCH_SIZE,
    shuffle=False,
    oversample_positive=False
)

print()
print("Validation samples:", len(generator.df))

print(
    "Positive samples:",
    len(generator.positive_indices)
)

print(
    "Negative samples:",
    len(generator.negative_indices)
)


# ============================================================
# PREDICT COMPLETE VALIDATION SET
# ============================================================

print()
print("=" * 80)
print("GENERATING PREDICTIONS")
print("=" * 80)

print()
print("This may take several minutes...")


# Store probabilities and masks
all_predictions_v2 = []
all_predictions_v5 = []
all_masks = []
all_labels = []


for batch_index in range(len(generator)):

    x, y = generator[batch_index]

    # --------------------------------------------------------
    # V2
    # --------------------------------------------------------

    logits_v2 = model_v2.predict(
        x,
        verbose=0
    )

    probabilities_v2 = tf.nn.sigmoid(
        logits_v2
    ).numpy()

    # --------------------------------------------------------
    # V5
    # --------------------------------------------------------

    logits_v5 = model_v5.predict(
        x,
        verbose=0
    )

    probabilities_v5 = tf.nn.sigmoid(
        logits_v5
    ).numpy()

    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    all_predictions_v2.append(
        probabilities_v2
    )

    all_predictions_v5.append(
        probabilities_v5
    )

    all_masks.append(y)

    # Get labels from dataframe
    start = batch_index * BATCH_SIZE
    end = min(
        start + len(x),
        len(generator.df)
    )

    labels = generator.df.iloc[
        start:end
    ]["label"].values

    all_labels.extend(labels)

    if (batch_index + 1) % 10 == 0:
        print(
            f"Processed "
            f"{min((batch_index + 1) * BATCH_SIZE, len(generator.df))}"
            f"/{len(generator.df)}"
        )


# ============================================================
# COMBINE ARRAYS
# ============================================================

pred_v2 = np.concatenate(
    all_predictions_v2,
    axis=0
)

pred_v5 = np.concatenate(
    all_predictions_v5,
    axis=0
)

masks = np.concatenate(
    all_masks,
    axis=0
)

labels = np.array(
    all_labels
)


print()
print("Prediction generation complete.")

print("Prediction shape:", pred_v2.shape)
print("Mask shape:", masks.shape)


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    probabilities,
    masks,
    labels,
    threshold
):

    positive_dices = []
    positive_ious = []

    positive_predicted_pixels = []

    positive_detected = 0

    negative_fp_images = 0

    negative_predicted_pixels = []

    positive_count = 0
    negative_count = 0

    for i in range(
        len(probabilities)
    ):

        prediction = (
            probabilities[i, :, :, 0]
            >= threshold
        ).astype(np.float32)

        mask = (
            masks[i, :, :, 0]
            > 0.5
        ).astype(np.float32)

        predicted_pixels = np.sum(
            prediction
        )

        true_pixels = np.sum(
            mask
        )

        intersection = np.sum(
            prediction * mask
        )

        union = (
            true_pixels
            + predicted_pixels
            - intersection
        )

        # ----------------------------------------------------
        # POSITIVE IMAGE
        # ----------------------------------------------------

        if labels[i] == 1:

            positive_count += 1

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

            positive_dices.append(
                dice
            )

            positive_ious.append(
                iou
            )

            positive_predicted_pixels.append(
                predicted_pixels
            )

            if predicted_pixels > 0:
                positive_detected += 1

        # ----------------------------------------------------
        # NEGATIVE IMAGE
        # ----------------------------------------------------

        else:

            negative_count += 1

            negative_predicted_pixels.append(
                predicted_pixels
            )

            if predicted_pixels > 0:
                negative_fp_images += 1

    # --------------------------------------------------------
    # FINAL METRICS
    # --------------------------------------------------------

    positive_dice = np.mean(
        positive_dices
    )

    positive_iou = np.mean(
        positive_ious
    )

    detection_rate = (
        positive_detected
        / positive_count
    )

    fp_rate = (
        negative_fp_images
        / negative_count
    )

    mean_positive_pixels = np.mean(
        positive_predicted_pixels
    )

    mean_negative_pixels = np.mean(
        negative_predicted_pixels
    )

    max_negative_pixels = np.max(
        negative_predicted_pixels
    )

    return {
        "dice": positive_dice,
        "iou": positive_iou,
        "detection": detection_rate,
        "fp_rate": fp_rate,
        "mean_positive_pixels": mean_positive_pixels,
        "mean_negative_pixels": mean_negative_pixels,
        "max_negative_pixels": max_negative_pixels,
    }


# ============================================================
# RUN THRESHOLD COMPARISON
# ============================================================

results_v2 = []
results_v5 = []


print()
print("=" * 80)
print("V2 RESULTS")
print("=" * 80)

for threshold in THRESHOLDS:

    metrics = calculate_metrics(
        pred_v2,
        masks,
        labels,
        threshold
    )

    results_v2.append(
        metrics
    )

    print(
        f"Threshold {threshold:.2f} | "
        f"Dice {metrics['dice']:.4f} | "
        f"IoU {metrics['iou']:.4f} | "
        f"Detection {metrics['detection']:.4f} | "
        f"FP {metrics['fp_rate']:.4f}"
    )


print()
print("=" * 80)
print("V5 RESULTS")
print("=" * 80)

for threshold in THRESHOLDS:

    metrics = calculate_metrics(
        pred_v5,
        masks,
        labels,
        threshold
    )

    results_v5.append(
        metrics
    )

    print(
        f"Threshold {threshold:.2f} | "
        f"Dice {metrics['dice']:.4f} | "
        f"IoU {metrics['iou']:.4f} | "
        f"Detection {metrics['detection']:.4f} | "
        f"FP {metrics['fp_rate']:.4f}"
    )


# ============================================================
# FIND BEST THRESHOLD
# ============================================================

best_v2_index = np.argmax(
    [x["dice"] for x in results_v2]
)

best_v5_index = np.argmax(
    [x["dice"] for x in results_v5]
)


best_v2 = results_v2[
    best_v2_index
]

best_v5 = results_v5[
    best_v5_index
]


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("BEST V2")
print("=" * 80)

print(
    "Threshold:",
    THRESHOLDS[best_v2_index]
)

print(
    "Positive Dice:",
    f"{best_v2['dice']:.6f}"
)

print(
    "Positive IoU:",
    f"{best_v2['iou']:.6f}"
)

print(
    "Detection:",
    f"{best_v2['detection']:.6f}"
)

print(
    "False-positive rate:",
    f"{best_v2['fp_rate']:.6f}"
)


print()
print("=" * 80)
print("BEST V5")
print("=" * 80)

print(
    "Threshold:",
    THRESHOLDS[best_v5_index]
)

print(
    "Positive Dice:",
    f"{best_v5['dice']:.6f}"
)

print(
    "Positive IoU:",
    f"{best_v5['iou']:.6f}"
)

print(
    "Detection:",
    f"{best_v5['detection']:.6f}"
)

print(
    "False-positive rate:",
    f"{best_v5['fp_rate']:.6f}"
)


# ============================================================
# WINNER
# ============================================================

print()
print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

if best_v2["dice"] >= best_v5["dice"]:

    print()
    print("WINNER: V2")

    print(
        f"V2 Dice: {best_v2['dice']:.6f}"
    )

    print(
        f"V5 Dice: {best_v5['dice']:.6f}"
    )

else:

    print()
    print("WINNER: V5")

    print(
        f"V5 Dice: {best_v5['dice']:.6f}"
    )

    print(
        f"V2 Dice: {best_v2['dice']:.6f}"
    )


print()
print("=" * 80)
print("THRESHOLD COMPARISON COMPLETE")
print("=" * 80)