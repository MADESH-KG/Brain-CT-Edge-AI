import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image

MODEL_PATH = "models/checkpoints/edema_mobilenetv3_v2/best_model.keras"
CSV_PATH = "dataset/edema_processed/validation.csv"
OUT_DIR = "outputs/v2_positive_diagnosis"

os.makedirs(OUT_DIR, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
df = pd.read_csv(CSV_PATH)

positive = df[df["label"] == 1].reset_index(drop=True)

# Select 5 positive cases spread through validation set
indices = np.linspace(0, len(positive) - 1, 5, dtype=int)

def resolve_path(path):
    return str(path).replace("\\", "/")

def load_image(path):
    img = Image.open(resolve_path(path)).convert("L")
    img = img.resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0

def load_mask(path):
    mask = Image.open(resolve_path(path)).convert("L")
    mask = mask.resize((224, 224), Image.Resampling.NEAREST)
    return (np.asarray(mask) > 0).astype(np.float32)

def dice(y, p):
    inter = np.sum(y * p)
    return (2 * inter + 1e-6) / (
        np.sum(y) + np.sum(p) + 1e-6
    )

for n, idx in enumerate(indices, 1):

    row = positive.iloc[idx]

    image = load_image(row["image_path"])
    mask = load_mask(row["mask_path"])

    logits = model.predict(
        image[None, ..., None],
        verbose=0
    )[0, ..., 0]

    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -100, 100)))
    pred = (prob >= 0.5).astype(np.float32)

    score = dice(mask, pred)

    overlay = np.dstack([
        image,
        image,
        image
    ])

    # Ground truth = red
    overlay[mask > 0] = [1.0, 0.0, 0.0]

    # Prediction = green
    overlay[pred > 0] = [0.0, 1.0, 0.0]

    # Overlap = yellow
    overlap = (mask > 0) & (pred > 0)
    overlay[overlap] = [1.0, 1.0, 0.0]

    fig, ax = plt.subplots(1, 5, figsize=(20, 4))

    ax[0].imshow(image, cmap="gray")
    ax[0].set_title("Original CT")

    ax[1].imshow(mask, cmap="gray")
    ax[1].set_title("Ground Truth")

    ax[2].imshow(prob, cmap="hot", vmin=0, vmax=1)
    ax[2].set_title("Probability")

    ax[3].imshow(pred, cmap="gray")
    ax[3].set_title(f"Prediction\nDice={score:.3f}")

    ax[4].imshow(overlay)
    ax[4].set_title("GT + Prediction")

    for a in ax:
        a.axis("off")

    plt.tight_layout()

    filename = f"{OUT_DIR}/positive_{n}_row_{idx}_dice_{score:.3f}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Created: {filename}")
    print(f"  Ground truth pixels: {int(mask.sum())}")
    print(f"  Predicted pixels:    {int(pred.sum())}")
    print(f"  Dice:                {score:.4f}")

print("\nDone.")
print("Output directory:", OUT_DIR)
