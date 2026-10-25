import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf

MODEL_PATH = "models/checkpoints/edema_mobilenetv3_v2/best_model.keras"
CSV_PATH = "dataset/edema_processed/validation.csv"

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
df = pd.read_csv(CSV_PATH)

def resolve_path(path):
    path = str(path).replace("\\", "/")
    return path

def load_image(path):
    path = resolve_path(path)
    img = Image.open(path).convert("L")
    img = img.resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0

def load_mask(path):
    path = resolve_path(path)
    mask = Image.open(path).convert("L")
    mask = mask.resize((224, 224), Image.Resampling.NEAREST)
    mask = np.asarray(mask, dtype=np.float32)
    return (mask > 0).astype(np.float32)

def dice(y, p):
    inter = np.sum(y * p)
    return (2.0 * inter + 1e-6) / (np.sum(y) + np.sum(p) + 1e-6)

def iou(y, p):
    inter = np.sum(y * p)
    union = np.sum(y) + np.sum(p) - inter
    return (inter + 1e-6) / (union + 1e-6)

results = []

print("Loading and evaluating V2 model...")
print("Total validation samples:", len(df))

for i, row in df.iterrows():

    x = load_image(row["image_path"])[..., None]
    y = load_mask(row["mask_path"])

    logits = model.predict(x[None, ...], verbose=0)[0, ..., 0]
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -100, 100)))

    pred = (prob >= 0.5).astype(np.float32)

    results.append({
        "label": int(row["label"]),
        "soft_dice": dice(y, prob),
        "soft_iou": iou(y, prob),
        "binary_dice": dice(y, pred),
        "binary_iou": iou(y, pred),
        "true_pixels": int(np.sum(y)),
        "pred_pixels": int(np.sum(pred)),
        "max_prob": float(np.max(prob)),
        "mean_prob": float(np.mean(prob)),
    })

    if (i + 1) % 50 == 0:
        print(f"Processed {i+1}/{len(df)}")

r = pd.DataFrame(results)

def report(name, data):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print("Samples:", len(data))
    print("Soft Dice :", data.soft_dice.mean())
    print("Soft IoU  :", data.soft_iou.mean())
    print("Binary Dice:", data.binary_dice.mean())
    print("Binary IoU :", data.binary_iou.mean())
    print("Mean true pixels:", data.true_pixels.mean())
    print("Mean predicted pixels:", data.pred_pixels.mean())
    print("Samples with prediction:", (data.pred_pixels > 0).sum())
    print("Max probability mean:", data.max_prob.mean())
    print("Mean probability:", data.mean_prob.mean())

report("ALL 527 VALIDATION IMAGES", r)

positive = r[r.label == 1]
negative = r[r.label == 0]

report("POSITIVE / EDEMA IMAGES", positive)
report("NEGATIVE / NO EDEMA IMAGES", negative)

print("\n" + "=" * 60)
print("NEGATIVE FALSE-POSITIVE ANALYSIS")
print("=" * 60)

print("Negative images:", len(negative))
print("Predicted pixels > 0:", (negative.pred_pixels > 0).sum())
print("Predicted pixels > 10:", (negative.pred_pixels > 10).sum())
print("Predicted pixels > 50:", (negative.pred_pixels > 50).sum())
print("Predicted pixels > 100:", (negative.pred_pixels > 100).sum())
print("Predicted pixels > 500:", (negative.pred_pixels > 500).sum())

print("\nTop 10 negative images by predicted pixels:")
print(
    negative
    .sort_values("pred_pixels", ascending=False)
    .head(10)[
        ["pred_pixels", "max_prob", "mean_prob", "binary_dice", "binary_iou"]
    ]
)

r.to_csv("v2_validation_results.csv", index=False)

print("\nSaved: v2_validation_results.csv")
