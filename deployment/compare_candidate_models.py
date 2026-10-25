import csv
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from preprocessing.edema_segmentation_generator import EdemaSegmentationGenerator

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "dataset/edema_processed/test.csv"
THRESHOLD = 0.30
BATCH_SIZE = 8

CANDIDATES = [
    ("current_final", ROOT / "models/edema_mobilenetv3_final.keras"),
    ("v5", ROOT / "models/edema_mobilenetv3_v5_final.keras"),
]

for path in [TEST_CSV, *[p for _, p in CANDIDATES]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")

all_rows = []
summary_rows = []

for model_name, model_path in CANDIDATES:
    print(f"\nLoading {model_name}: {model_path}", flush=True)
    model = tf.keras.models.load_model(model_path, compile=False)
    print("Input:", model.input_shape, "Output:", model.output_shape, flush=True)

    generator = EdemaSegmentationGenerator(
        str(TEST_CSV),
        batch_size=BATCH_SIZE,
        shuffle=False,
        oversample_positive=False,
    )

    positive_dice = []
    positive_detected = 0
    positive_count = 0
    negative_count = 0
    negative_fp_samples = 0
    negative_fp_pixels = 0
    total_inference_ms = 0.0
    total_images = 0

    for batch_index in range(len(generator)):
        images, masks = generator[batch_index]
        images = np.asarray(images, dtype=np.float32)
        masks = np.asarray(masks, dtype=np.float32)

        start = time.perf_counter()
        logits = model(images, training=False).numpy()
        batch_ms = (time.perf_counter() - start) * 1000
        per_image_ms = batch_ms / len(images)
        total_inference_ms += batch_ms
        total_images += len(images)

        probabilities = 1.0 / (
            1.0 + np.exp(-np.clip(logits, -80, 80))
        )
        predictions = probabilities[..., 0] >= THRESHOLD
        ground_truths = masks[..., 0] > 0.5

        for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            tp = int(np.logical_and(pred, gt).sum())
            fp = int(np.logical_and(pred, ~gt).sum())
            fn = int(np.logical_and(~pred, gt).sum())

            gt_pixels = int(gt.sum())
            pred_pixels = int(pred.sum())
            sample_index = batch_index * BATCH_SIZE + i

            dice = ""
            iou = ""

            if gt_pixels > 0:
                positive_count += 1
                denom = 2 * tp + fp + fn
                d = 2 * tp / denom if denom else 0.0
                u = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
                positive_dice.append(d)
                positive_detected += int(pred_pixels > 0)
                dice = round(d, 6)
                iou = round(u, 6)
            else:
                negative_count += 1
                negative_fp_samples += int(pred_pixels > 0)
                negative_fp_pixels += fp

            all_rows.append({
                "model": model_name,
                "sample_index": sample_index,
                "ground_truth_pixels": gt_pixels,
                "predicted_pixels": pred_pixels,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "dice": dice,
                "iou": iou,
                "inference_ms_approx": round(per_image_ms, 3),
            })

        if (batch_index + 1) % 20 == 0:
            print(
                f"{model_name}: processed {min((batch_index + 1) * BATCH_SIZE, len(generator.df))}"
                f"/{len(generator.df)} images",
                flush=True,
            )

    mean_dice = float(np.mean(positive_dice)) if positive_dice else 0.0
    fp_rate = 100.0 * negative_fp_samples / negative_count if negative_count else 0.0
    mean_ms = total_inference_ms / total_images if total_images else 0.0

    summary = {
        "model": model_name,
        "total_images": total_images,
        "positive_samples": positive_count,
        "positive_mean_dice": round(mean_dice, 6),
        "positive_detection_count": positive_detected,
        "negative_samples": negative_count,
        "negative_samples_with_false_positives": negative_fp_samples,
        "negative_false_positive_sample_rate_percent": round(fp_rate, 4),
        "negative_false_positive_pixels_total": negative_fp_pixels,
        "mean_model_time_per_image_ms": round(mean_ms, 3),
        "threshold": THRESHOLD,
    }
    summary_rows.append(summary)
    print("\nSummary:", summary, flush=True)
    del model

per_image_path = ROOT / "deployment/candidate_model_per_image.csv"
summary_path = ROOT / "deployment/candidate_model_summary.csv"

with per_image_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
    writer.writeheader()
    writer.writerows(all_rows)

with summary_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)

print("\n--- FINAL MODEL COMPARISON ---")
for row in summary_rows:
    print(
        f"{row['model']}: mean positive Dice={row['positive_mean_dice']:.4f}, "
        f"positive detections={row['positive_detection_count']}/{row['positive_samples']}, "
        f"negative FP samples={row['negative_samples_with_false_positives']}/"
        f"{row['negative_samples']}, mean model time={row['mean_model_time_per_image_ms']:.2f} ms"
    )

print("Per-image results:", per_image_path)
print("Summary results:", summary_path)
print("Research evaluation only; not for clinical diagnosis.")