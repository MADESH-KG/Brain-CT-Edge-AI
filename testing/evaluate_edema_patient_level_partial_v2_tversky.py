import sys
import os
import csv

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import numpy as np
import tensorflow as tf

from preprocessing.edema_segmentation_generator import (
    load_image,
    load_mask
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    "models/checkpoints/edema_mobilenetv3_partial_v2_tversky/best_model.keras"
)

CSV_PATH = (
    "dataset/edema_processed/validation.csv"
)

OUTPUT_DIR = (
    "testing/results/edema_validation"
)

THRESHOLD = 0.5


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD VALIDATION CSV
# ============================================================

print("=" * 70)
print("PATIENT-LEVEL EDEMA EVALUATION")
print("=" * 70)

print()
print("Loading validation dataset...")

with open(
    CSV_PATH,
    newline=""
) as f:

    reader = csv.DictReader(f)

    rows = list(reader)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("Loading best model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print(
    "Model parameters:",
    model.count_params()
)


# ============================================================
# GROUP SLICES BY PATIENT
# ============================================================

patients = {}

for row in rows:

    patient_id = str(
        row["patient_id"]
    )

    if patient_id not in patients:

        patients[patient_id] = []

    patients[patient_id].append(
        row
    )


print()
print(
    "Validation slices:",
    len(rows)
)

print(
    "Validation patients:",
    len(patients)
)


# ============================================================
# PATIENT EVALUATION
# ============================================================

patient_results = []


for patient_id, patient_rows in patients.items():

    print()
    print(
        f"Evaluating Patient {patient_id} "
        f"({len(patient_rows)} slices)..."
    )


    total_gt_pixels = 0
    total_pred_pixels = 0
    total_intersection = 0
    total_union = 0

    positive_gt_slices = 0
    positive_pred_slices = 0


    for row in patient_rows:

        # ----------------------------------------------------
        # LOAD IMAGE AND MASK
        # ----------------------------------------------------

        image = load_image(
            row["image_path"]
        )

        mask = load_mask(
            row["mask_path"]
        )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        x = np.expand_dims(
            image,
            axis=0
        )

        logits = model.predict(
            x,
            verbose=0
        )

        probability = (
            tf.nn.sigmoid(
                logits
            )
            .numpy()[0, :, :, 0]
        )


        prediction = (
            probability >= THRESHOLD
        )

        ground_truth = (
            mask[:, :, 0] > 0
        )


        # ----------------------------------------------------
        # PIXEL COUNTS
        # ----------------------------------------------------

        gt_pixels = int(
            ground_truth.sum()
        )

        pred_pixels = int(
            prediction.sum()
        )

        intersection = int(
            np.logical_and(
                ground_truth,
                prediction
            ).sum()
        )

        union = int(
            np.logical_or(
                ground_truth,
                prediction
            ).sum()
        )


        total_gt_pixels += (
            gt_pixels
        )

        total_pred_pixels += (
            pred_pixels
        )

        total_intersection += (
            intersection
        )

        total_union += (
            union
        )


        if gt_pixels > 0:

            positive_gt_slices += 1


        if pred_pixels > 0:

            positive_pred_slices += 1


    # ========================================================
    # PATIENT-LEVEL DICE
    # ========================================================

    if (
        total_gt_pixels == 0
        and
        total_pred_pixels == 0
    ):

        patient_dice = 1.0

    else:

        patient_dice = (
            2.0 * total_intersection
            /
            (
                total_gt_pixels
                +
                total_pred_pixels
                +
                1e-8
            )
        )


    # ========================================================
    # PATIENT-LEVEL IOU
    # ========================================================

    if total_union == 0:

        patient_iou = 1.0

    else:

        patient_iou = (
            total_intersection
            /
            (
                total_union
                +
                1e-8
            )
        )


    patient_results.append(
        {
            "patient_id": patient_id,
            "slices": len(patient_rows),
            "gt_positive_slices": positive_gt_slices,
            "pred_positive_slices": positive_pred_slices,
            "gt_pixels": total_gt_pixels,
            "pred_pixels": total_pred_pixels,
            "intersection": total_intersection,
            "dice": patient_dice,
            "iou": patient_iou
        }
    )


    print(
        f"  GT positive slices : "
        f"{positive_gt_slices}"
    )

    print(
        f"  Pred positive slices: "
        f"{positive_pred_slices}"
    )

    print(
        f"  GT pixels           : "
        f"{total_gt_pixels}"
    )

    print(
        f"  Pred pixels         : "
        f"{total_pred_pixels}"
    )

    print(
        f"  Patient Dice        : "
        f"{patient_dice:.4f}"
    )

    print(
        f"  Patient IoU         : "
        f"{patient_iou:.4f}"
    )


# ============================================================
# SUMMARY
# ============================================================

patient_dice_scores = np.asarray(
    [
        r["dice"]
        for r in patient_results
    ]
)

patient_iou_scores = np.asarray(
    [
        r["iou"]
        for r in patient_results
    ]
)


print()
print("=" * 70)
print("PATIENT-LEVEL SUMMARY")
print("=" * 70)

print()
print(
    "Patients evaluated:",
    len(patient_results)
)

print(
    "Mean patient Dice:",
    f"{patient_dice_scores.mean():.4f}"
)

print(
    "Median patient Dice:",
    f"{np.median(patient_dice_scores):.4f}"
)

print(
    "Mean patient IoU:",
    f"{patient_iou_scores.mean():.4f}"
)

print(
    "Median patient IoU:",
    f"{np.median(patient_iou_scores):.4f}"
)

print(
    "Dice >= 0.50:",
    f"{np.mean(patient_dice_scores >= 0.50) * 100:.2f}%"
)

print(
    "Dice >= 0.75:",
    f"{np.mean(patient_dice_scores >= 0.75) * 100:.2f}%"
)


# ============================================================
# SORTED PATIENT RESULTS
# ============================================================

print()
print("=" * 70)
print("PATIENT RESULTS")
print("=" * 70)

sorted_results = sorted(
    patient_results,
    key=lambda r: r["dice"]
)


for r in sorted_results:

    print(
        f"Patient={r['patient_id']} | "
        f"Slices={r['slices']:3d} | "
        f"GT+={r['gt_positive_slices']:2d} | "
        f"Pred+={r['pred_positive_slices']:2d} | "
        f"Dice={r['dice']:.4f} | "
        f"IoU={r['iou']:.4f}"
    )


# ============================================================
# SAVE CSV
# ============================================================

output_csv = os.path.join(
    OUTPUT_DIR,
    "patient_level_results_partial_v2_tversky.csv"
)

with open(
    output_csv,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=patient_results[0].keys()
    )

    writer.writeheader()

    writer.writerows(
        patient_results
    )


print()
print(
    "Saved:",
    output_csv
)

print()
print("=" * 70)
print("PATIENT-LEVEL EVALUATION COMPLETE")
print("=" * 70)