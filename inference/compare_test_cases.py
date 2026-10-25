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
import matplotlib.pyplot as plt

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    "models/checkpoints/edema_mobilenetv3_v2/"
    "best_model.keras"
)

CSV_PATH = (
    "dataset/edema_processed/test.csv"
)

OUTPUT_DIR = Path(
    "outputs/test_case_comparisons_v2"
)

THRESHOLD = 0.5

NUM_CASES = 5


# ============================================================
# SETUP
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 70)
print("BRAIN CT EDEMA - TEST CASE COMPARISON")
print("=" * 70)

print()
print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded.")
print("Input :", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("Loading test dataset...")

generator = EdemaSegmentationGenerator(
    CSV_PATH,
    batch_size=1,
    shuffle=False,
    oversample_positive=False
)

print("Total test samples:", len(generator.df))
print("Positive samples  :", len(generator.positive_indices))
print("Negative samples  :", len(generator.negative_indices))


# ============================================================
# SELECT POSITIVE TEST CASES
# ============================================================

positive_indices = [
    int(i)
    for i in generator.positive_indices[:NUM_CASES]
]

print()
print("Selected positive test indices:")
print(positive_indices)


# ============================================================
# PROCESS CASES
# ============================================================

summary = []

for case_no, index in enumerate(
    positive_indices,
    start=1
):

    print()
    print("=" * 70)
    print(f"CASE {case_no}")
    print("=" * 70)

    row = generator.df.iloc[index]

    print("Dataset index:", index)
    print("Label:", row["label"])

    print("Image:", row["image_path"])
    print("Mask :", row["mask_path"])

    # --------------------------------------------------------
    # LOAD IMAGE + MASK
    # --------------------------------------------------------

    x, y_true = generator[index]

    image = np.squeeze(x)
    mask = np.squeeze(y_true)

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    logits = model.predict(
        x,
        verbose=0
    )

    logits = np.squeeze(logits)

    probability = tf.nn.sigmoid(
        logits
    ).numpy()

    binary_mask = (
        probability >= THRESHOLD
    ).astype(np.float32)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    true_pixels = int(
        np.sum(mask > 0.5)
    )

    predicted_pixels = int(
        np.sum(binary_mask)
    )

    probability_max = float(
        probability.max()
    )

    probability_mean = float(
        probability.mean()
    )

    intersection = np.sum(
        mask * binary_mask
    )

    dice = (
        2.0 * intersection + 1e-6
    ) / (
        np.sum(mask)
        +
        np.sum(binary_mask)
        +
        1e-6
    )

    union = (
        np.sum(mask)
        +
        np.sum(binary_mask)
        -
        intersection
    )

    iou = (
        intersection + 1e-6
    ) / (
        union + 1e-6
    )

    print()
    print("Ground truth pixels :", true_pixels)
    print("Predicted pixels    :", predicted_pixels)
    print("Max probability     :", probability_max)
    print("Mean probability    :", probability_mean)
    print("Dice                :", float(dice))
    print("IoU                 :", float(iou))

    # --------------------------------------------------------
    # OVERLAY
    # --------------------------------------------------------

    overlay = np.stack(
        [image, image, image],
        axis=-1
    )

    # Ground truth in red
    overlay[mask > 0.5, 0] = 1.0
    overlay[mask > 0.5, 1] *= 0.35
    overlay[mask > 0.5, 2] *= 0.35

    # Prediction in green
    overlay[binary_mask > 0.5, 1] = 1.0
    overlay[binary_mask > 0.5, 0] *= 0.35
    overlay[binary_mask > 0.5, 2] *= 0.35

    # --------------------------------------------------------
    # FIGURE
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(25, 5)
    )

    axes[0].imshow(
        image,
        cmap="gray"
    )

    axes[0].set_title(
        "Original CT"
    )

    axes[0].axis("off")

    axes[1].imshow(
        mask,
        cmap="gray"
    )

    axes[1].set_title(
        "Ground Truth"
    )

    axes[1].axis("off")

    axes[2].imshow(
        probability,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[2].set_title(
        "Edema Probability"
    )

    axes[2].axis("off")

    axes[3].imshow(
        binary_mask,
        cmap="gray"
    )

    axes[3].set_title(
        f"Prediction @ {THRESHOLD}"
    )

    axes[3].axis("off")

    axes[4].imshow(
        overlay
    )

    axes[4].set_title(
        f"Overlay | Dice={dice:.3f}"
    )

    axes[4].axis("off")

    fig.suptitle(
        f"Test Case {case_no} | "
        f"Index {index}",
        fontsize=14
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR /
        f"test_case_{case_no}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        "Saved:",
        output_path
    )

    summary.append([
        case_no,
        index,
        true_pixels,
        predicted_pixels,
        probability_max,
        probability_mean,
        float(dice),
        float(iou)
    ])


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print(
    "Case | Index | GT Pixels | Pred Pixels | "
    "Max Prob | Mean Prob | Dice | IoU"
)

for row in summary:

    print(
        f"{row[0]:4d} | "
        f"{row[1]:5d} | "
        f"{row[2]:9d} | "
        f"{row[3]:11d} | "
        f"{row[4]:8.4f} | "
        f"{row[5]:9.6f} | "
        f"{row[6]:.4f} | "
        f"{row[7]:.4f}"
    )

print()
print("Output directory:")
print(OUTPUT_DIR)

print()
print("=" * 70)
print("DONE")
print("=" * 70)
