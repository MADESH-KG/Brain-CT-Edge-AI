import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from preprocessing.edema_segmentation_generator import EdemaSegmentationGenerator

ROOT = Path(__file__).resolve().parents[1]
VAL_CSV = ROOT / "dataset/edema_processed/validation.csv"
MODEL_PATH = ROOT / "models/edema_mobilenetv3_final.keras"
OUT_CSV = ROOT / "deployment/validation_threshold_summary.csv"

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
              0.45, 0.50, 0.60, 0.70]
BATCH_SIZE = 8

for path in (VAL_CSV, MODEL_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")

print("Loading current final model...", flush=True)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Input:", model.input_shape, "Output:", model.output_shape)

generator = EdemaSegmentationGenerator(
    str(VAL_CSV),
    batch_size=BATCH_SIZE,
    shuffle=False,
    oversample_positive=False,
)

stats = {
    t: {
        "positive_dice": [],
        "positive_iou": [],
        "positive_detected": 0,
        "positive_count": 0,
        "negative_count": 0,
        "negative_fp_samples": 0,
        "negative_fp_pixels": 0,
        "total_images": 0,
    }
    for t in THRESHOLDS
}

for batch_index in range(len(generator)):
    images, masks = generator[batch_index]
    images = np.asarray(images, dtype=np.float32)
    masks = np.asarray(masks, dtype=np.float32)

    logits = model(images, training=False).numpy()
    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(logits[..., 0], -80, 80))
    )
    ground_truths = masks[..., 0] > 0.5

    for threshold in THRESHOLDS:
        record = stats[threshold]

        for prob, gt in zip(probabilities, ground_truths):
            pred = prob >= threshold
            tp = int(np.logical_and(pred, gt).sum())
            fp = int(np.logical_and(pred, ~gt).sum())
            fn = int(np.logical_and(~pred, gt).sum())
            gt_pixels = int(gt.sum())
            pred_pixels = int(pred.sum())

            record["total_images"] += 1

            if gt_pixels > 0:
                dice = 2 * tp / (2 * tp + fp + fn)
                union = tp + fp + fn
                iou = tp / union if union else 0.0

                record["positive_dice"].append(dice)
                record["positive_iou"].append(iou)
                record["positive_count"] += 1
                record["positive_detected"] += int(pred_pixels > 0)
            else:
                record["negative_count"] += 1
                record["negative_fp_samples"] += int(pred_pixels > 0)
                record["negative_fp_pixels"] += fp

    if (batch_index + 1) % 20 == 0:
        print(
            f"Processed {min((batch_index + 1) * BATCH_SIZE, len(generator.df))}"
            f"/{len(generator.df)} validation images",
            flush=True,
        )

rows = []

for threshold in THRESHOLDS:
    s = stats[threshold]
    positives = s["positive_count"]
    negatives = s["negative_count"]

    row = {
        "threshold": threshold,
        "total_images": s["total_images"],
        "positive_samples": positives,
        "positive_mean_dice": round(float(np.mean(s["positive_dice"])), 6)
            if positives else 0.0,
        "positive_mean_iou": round(float(np.mean(s["positive_iou"])), 6)
            if positives else 0.0,
        "positive_detection_count": s["positive_detected"],
        "negative_samples": negatives,
        "negative_samples_with_false_positives": s["negative_fp_samples"],
        "negative_false_positive_sample_rate_percent": round(
            100 * s["negative_fp_samples"] / negatives, 4
        ) if negatives else 0.0,
        "negative_false_positive_pixels_total": s["negative_fp_pixels"],
    }
    rows.append(row)

with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("\n--- VALIDATION THRESHOLD COMPARISON ---")
for row in rows:
    print(
        f"Threshold={row['threshold']:.2f} | "
        f"Dice={row['positive_mean_dice']:.4f} | "
        f"Positive detections={row['positive_detection_count']}/"
        f"{row['positive_samples']} | "
        f"Negative FP samples="
        f"{row['negative_samples_with_false_positives']}/"
        f"{row['negative_samples']} | "
        f"Negative FP rate="
        f"{row['negative_false_positive_sample_rate_percent']:.2f}% | "
        f"FP pixels={row['negative_false_positive_pixels_total']}"
    )

print("\nSaved:", OUT_CSV)
print("Research evaluation only; not for clinical diagnosis.")