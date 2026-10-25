import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model

# ============================================================
# Paths
# ============================================================

MODEL_PATH = "models/checkpoints/edema_mobilenetv3_v2/best_model.keras"
TEST_CSV = "dataset/edema_processed/test.csv"

THRESHOLD = 0.50
IMAGE_SIZE = (224, 224)

# ============================================================
# Load model
# ============================================================

print("Loading V2 model...")
model = load_model(MODEL_PATH, compile=False)

print("Model loaded:", model.name)
print("Parameters:", model.count_params())

# ============================================================
# Load test CSV
# ============================================================

df = pd.read_csv(TEST_CSV)

positive_df = df[df["label"] == 1].reset_index(drop=True)

print("\nTest dataset:")
print("Total:", len(df))
print("Positive:", len(positive_df))
print("Negative:", len(df) - len(positive_df))

# ============================================================
# Helper functions
# ============================================================

def load_image(path):
    path = str(path).replace("\\", os.sep)

    image = tf.keras.utils.load_img(
        path,
        color_mode="grayscale",
        target_size=IMAGE_SIZE
    )

    image = tf.keras.utils.img_to_array(image)
    image = image.astype(np.float32) / 255.0

    return image


def load_mask(path):
    path = str(path).replace("\\", os.sep)

    mask = tf.keras.utils.load_img(
        path,
        color_mode="grayscale",
        target_size=IMAGE_SIZE,
        interpolation="nearest"
    )

    mask = tf.keras.utils.img_to_array(mask)
    mask = (mask > 0).astype(np.float32)

    return mask


def dice_score(y_true, y_pred):
    y_true = y_true.astype(np.float32)
    y_pred = y_pred.astype(np.float32)

    intersection = np.sum(y_true * y_pred)

    return (
        2.0 * intersection + 1e-6
    ) / (
        np.sum(y_true) + np.sum(y_pred) + 1e-6
    )


def iou_score(y_true, y_pred):
    y_true = y_true.astype(np.float32)
    y_pred = y_pred.astype(np.float32)

    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred) - intersection

    return (
        intersection + 1e-6
    ) / (
        union + 1e-6
    )

# ============================================================
# Evaluation
# ============================================================

dice_scores = []
iou_scores = []

gt_pixels_list = []
pred_pixels_list = []

max_probs = []

print("\nEvaluating positive test cases...")
print("----------------------------------------")

for i, row in positive_df.iterrows():

    image = load_image(row["image_path"])
    mask = load_mask(row["mask_path"])

    # Add batch dimension
    image_batch = np.expand_dims(image, axis=0)

    # Raw logits
    logits = model.predict(
        image_batch,
        verbose=0
    )

    # Convert logits -> probability
    probability = tf.sigmoid(logits[0]).numpy()

    # Binary prediction
    prediction = (
        probability >= THRESHOLD
    ).astype(np.float32)

    dice = dice_score(mask, prediction)
    iou = iou_score(mask, prediction)

    gt_pixels = int(np.sum(mask))
    pred_pixels = int(np.sum(prediction))

    dice_scores.append(dice)
    iou_scores.append(iou)

    gt_pixels_list.append(gt_pixels)
    pred_pixels_list.append(pred_pixels)

    max_probs.append(float(np.max(probability)))

    print(
        f"{i+1:3d}/{len(positive_df)} "
        f"Patient={row['patient_id']} "
        f"Slice={row['slice_id']} "
        f"Dice={dice:.4f} "
        f"IoU={iou:.4f} "
        f"GT={gt_pixels} "
        f"Pred={pred_pixels}"
    )

# ============================================================
# Final statistics
# ============================================================

dice_scores = np.array(dice_scores)
iou_scores = np.array(iou_scores)

print("\n========================================")
print("V2 POSITIVE TEST RESULTS")
print("========================================")

print(f"Positive cases:       {len(dice_scores)}")
print(f"Mean Dice:            {np.mean(dice_scores):.6f}")
print(f"Median Dice:          {np.median(dice_scores):.6f}")
print(f"Std Dice:             {np.std(dice_scores):.6f}")

print(f"\nMean IoU:             {np.mean(iou_scores):.6f}")
print(f"Median IoU:           {np.median(iou_scores):.6f}")

print(f"\nMean GT pixels:       {np.mean(gt_pixels_list):.2f}")
print(f"Mean predicted pixels:{np.mean(pred_pixels_list):.2f}")

print(f"\nMean max probability: {np.mean(max_probs):.6f}")

print("\nDice distribution:")
print(f"Dice >= 0.50:         {np.mean(dice_scores >= 0.50) * 100:.2f}%")
print(f"Dice >= 0.30:         {np.mean(dice_scores >= 0.30) * 100:.2f}%")
print(f"Dice >= 0.10:         {np.mean(dice_scores >= 0.10) * 100:.2f}%")

print("\n========================================")
