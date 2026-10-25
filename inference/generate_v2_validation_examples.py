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
    PROJECT_ROOT
    / "models/checkpoints/edema_mobilenetv3_v2/best_model.keras"
)

VAL_CSV = (
    PROJECT_ROOT
    / "dataset/edema_processed/validation.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "validation_examples_v2"
)

THRESHOLD = 0.30

BATCH_SIZE = 8

SMOOTH = 1e-6


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("V2 VALIDATION VISUAL EXAMPLES")
print("=" * 80)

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
print("Output directory:")
print(OUTPUT_DIR)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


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

print()
print("Model loaded successfully.")

print(
    "Input :",
    model.input_shape
)

print(
    "Output:",
    model.output_shape
)


# ============================================================
# LOAD VALIDATION DATASET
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
print(
    "Validation samples:",
    len(generator.df)
)

print(
    "Positive samples:",
    len(generator.positive_indices)
)

print(
    "Negative samples:",
    len(generator.negative_indices)
)


# ============================================================
# STORAGE
# ============================================================

all_results = []

all_images = []
all_masks = []
all_predictions = []
all_probabilities = []


# ============================================================
# RUN PREDICTIONS
# ============================================================

print()
print("=" * 80)
print("RUNNING VALIDATION PREDICTIONS")
print("=" * 80)

sample_counter = 0


for batch_index in range(len(generator)):

    # --------------------------------------------------------
    # Load batch
    # --------------------------------------------------------

    x, y = generator[batch_index]

    # --------------------------------------------------------
    # Model prediction
    # --------------------------------------------------------

    logits = model.predict(
        x,
        verbose=0
    )

    probabilities = tf.nn.sigmoid(
        logits
    ).numpy()

    # --------------------------------------------------------
    # Process every image in batch
    # --------------------------------------------------------

    for j in range(len(x)):

        dataset_index = (
            batch_index * BATCH_SIZE + j
        )

        if dataset_index >= len(generator.df):
            continue

        # ----------------------------------------------------
        # Image
        # ----------------------------------------------------

        image = np.squeeze(
            x[j]
        )

        # ----------------------------------------------------
        # Ground truth
        # ----------------------------------------------------

        mask = np.squeeze(
            y[j]
        )

        # ----------------------------------------------------
        # Probability
        # ----------------------------------------------------

        probability = np.squeeze(
            probabilities[j]
        )

        # ----------------------------------------------------
        # Binary prediction
        # ----------------------------------------------------

        binary_prediction = (
            probability >= THRESHOLD
        ).astype(np.float32)

        # ----------------------------------------------------
        # Pixel counts
        # ----------------------------------------------------

        true_pixels = float(
            np.sum(mask > 0.5)
        )

        predicted_pixels = float(
            np.sum(binary_prediction)
        )

        # ----------------------------------------------------
        # Intersection
        # ----------------------------------------------------

        intersection = float(
            np.sum(
                (mask > 0.5)
                *
                binary_prediction
            )
        )

        # ----------------------------------------------------
        # Union
        # ----------------------------------------------------

        union = (
            true_pixels
            +
            predicted_pixels
            -
            intersection
        )

        # ----------------------------------------------------
        # Dice / IoU
        # ----------------------------------------------------

        if true_pixels > 0:

            dice = (
                2.0 * intersection
                + SMOOTH
            ) / (
                true_pixels
                +
                predicted_pixels
                +
                SMOOTH
            )

            iou = (
                intersection
                + SMOOTH
            ) / (
                union
                + SMOOTH
            )

        else:

            dice = 0.0
            iou = 0.0

        # ----------------------------------------------------
        # Probability statistics
        # ----------------------------------------------------

        max_probability = float(
            probability.max()
        )

        mean_probability = float(
            probability.mean()
        )

        # ----------------------------------------------------
        # Dataset label
        # ----------------------------------------------------

        label = int(
            generator.df.iloc[
                dataset_index
            ]["label"]
        )

        # ----------------------------------------------------
        # Paths
        # ----------------------------------------------------

        image_path = str(
            generator.df.iloc[
                dataset_index
            ]["image_path"]
        )

        mask_path = str(
            generator.df.iloc[
                dataset_index
            ]["mask_path"]
        )

        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        result = {

            "index":
                dataset_index,

            "label":
                label,

            "dice":
                dice,

            "iou":
                iou,

            "true_pixels":
                true_pixels,

            "predicted_pixels":
                predicted_pixels,

            "max_probability":
                max_probability,

            "mean_probability":
                mean_probability,

            "image_path":
                image_path,

            "mask_path":
                mask_path,
        }

        all_results.append(
            result
        )

        # ----------------------------------------------------
        # Save arrays
        # ----------------------------------------------------

        all_images.append(
            image
        )

        all_masks.append(
            mask
        )

        all_predictions.append(
            binary_prediction
        )

        all_probabilities.append(
            probability
        )

        sample_counter += 1

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (
        (batch_index + 1) % 10 == 0
        or
        batch_index == len(generator) - 1
    ):

        print(
            f"Processed "
            f"{sample_counter}/"
            f"{len(generator.df)}"
        )


# ============================================================
# SPLIT POSITIVE / NEGATIVE
# ============================================================

positive_results = [
    r
    for r in all_results
    if r["label"] == 1
]

negative_results = [
    r
    for r in all_results
    if r["label"] == 0
]


# ============================================================
# IMPORTANT:
# ONLY POSITIVE SAMPLES WITH REAL MASK PIXELS
# ============================================================

valid_positive_results = [
    r
    for r in positive_results
    if r["true_pixels"] > 0
]


empty_mask_positive_results = [
    r
    for r in positive_results
    if r["true_pixels"] == 0
]


# ============================================================
# BEST POSITIVE CASES
# ============================================================

best_positive = sorted(
    valid_positive_results,
    key=lambda x: x["dice"],
    reverse=True
)[:3]


# ============================================================
# DIFFICULT POSITIVE CASES
#
# These MUST have:
# label = 1
# ground truth pixels > 0
#
# Therefore they are genuine edema cases.
# ============================================================

difficult_positive = sorted(
    valid_positive_results,
    key=lambda x: x["dice"]
)[:3]


# ============================================================
# WORST NEGATIVE CASES
#
# Negative images with largest predicted regions.
# ============================================================

worst_negative = sorted(
    negative_results,
    key=lambda x: x["predicted_pixels"],
    reverse=True
)[:3]


# ============================================================
# SELECTED CASES
# ============================================================

selected_cases = []


for result in best_positive:

    selected_cases.append(
        (
            "BEST_POSITIVE",
            result
        )
    )


for result in difficult_positive:

    selected_cases.append(
        (
            "DIFFICULT_POSITIVE",
            result
        )
    )


for result in worst_negative:

    selected_cases.append(
        (
            "NEGATIVE_FALSE_POSITIVE",
            result
        )
    )


# ============================================================
# PRINT SELECTED CASES
# ============================================================

print()
print("=" * 80)
print("SELECTED CASES")
print("=" * 80)


for category, result in selected_cases:

    print()
    print("-" * 80)

    print(
        category
    )

    print(
        "Index:",
        result["index"]
    )

    print(
        "Label:",
        result["label"]
    )

    print(
        "Dice:",
        f"{result['dice']:.6f}"
    )

    print(
        "IoU:",
        f"{result['iou']:.6f}"
    )

    print(
        "True pixels:",
        int(result["true_pixels"])
    )

    print(
        "Predicted pixels:",
        int(result["predicted_pixels"])
    )

    print(
        "Max probability:",
        f"{result['max_probability']:.6f}"
    )

    print(
        "Mean probability:",
        f"{result['mean_probability']:.6f}"
    )

    print(
        "Image:",
        result["image_path"]
    )

    print(
        "Mask:",
        result["mask_path"]
    )


# ============================================================
# EMPTY POSITIVE MASK INFORMATION
# ============================================================

print()
print("=" * 80)
print("POSITIVE LABELS WITH EMPTY MASKS")
print("=" * 80)

print(
    "Count:",
    len(empty_mask_positive_results)
)

if len(empty_mask_positive_results) > 0:

    print()
    print(
        "These samples have label=1 but "
        "zero ground-truth mask pixels."
    )

    for result in empty_mask_positive_results:

        print(
            "Index:",
            result["index"],
            "| Image:",
            result["image_path"]
        )


# ============================================================
# VISUALIZATION FUNCTION
# ============================================================

def create_visualization(
    category,
    result
):

    index = result["index"]

    image = all_images[index]

    mask = all_masks[index]

    prediction = all_predictions[index]

    probability = all_probabilities[index]

    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(25, 5)
    )

    # --------------------------------------------------------
    # Original CT
    # --------------------------------------------------------

    axes[0].imshow(
        image,
        cmap="gray"
    )

    axes[0].set_title(
        "Original CT"
    )

    axes[0].axis("off")

    # --------------------------------------------------------
    # Ground Truth
    # --------------------------------------------------------

    axes[1].imshow(
        mask,
        cmap="gray"
    )

    axes[1].set_title(
        "Ground Truth Edema"
    )

    axes[1].axis("off")

    # --------------------------------------------------------
    # Probability
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Binary prediction
    # --------------------------------------------------------

    axes[3].imshow(
        prediction,
        cmap="gray"
    )

    axes[3].set_title(
        f"Prediction >= {THRESHOLD}"
    )

    axes[3].axis("off")

    # --------------------------------------------------------
    # CT + prediction
    # --------------------------------------------------------

    axes[4].imshow(
        image,
        cmap="gray"
    )

    axes[4].imshow(
        prediction,
        alpha=0.45,
        cmap="Reds"
    )

    axes[4].set_title(
        "CT + Predicted Edema"
    )

    axes[4].axis("off")

    # --------------------------------------------------------
    # Main title
    # --------------------------------------------------------

    fig.suptitle(
        (
            f"{category} | "
            f"Index {index} | "
            f"Dice {result['dice']:.4f} | "
            f"IoU {result['iou']:.4f}"
        ),
        fontsize=14
    )

    plt.tight_layout()

    # --------------------------------------------------------
    # Output filename
    # --------------------------------------------------------

    output_file = (
        OUTPUT_DIR
        /
        f"{category.lower()}_{index}.png"
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Saved:",
        output_file
    )


# ============================================================
# CREATE VISUALIZATIONS
# ============================================================

print()
print("=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)


for category, result in selected_cases:

    create_visualization(
        category,
        result
    )


# ============================================================
# SAVE SUMMARY FILE
# ============================================================

summary_file = (
    OUTPUT_DIR
    / "validation_summary.txt"
)


with open(
    summary_file,
    "w"
) as f:

    f.write(
        "V2 VALIDATION VISUAL EXAMPLES\n"
    )

    f.write(
        "=" * 80
        + "\n"
    )

    f.write(
        f"Model: {MODEL_PATH}\n"
    )

    f.write(
        f"Threshold: {THRESHOLD}\n"
    )

    f.write(
        f"Validation samples: "
        f"{len(generator.df)}\n"
    )

    f.write(
        f"Positive labels: "
        f"{len(positive_results)}\n"
    )

    f.write(
        f"Negative labels: "
        f"{len(negative_results)}\n"
    )

    f.write(
        f"Positive labels with non-empty masks: "
        f"{len(valid_positive_results)}\n"
    )

    f.write(
        f"Positive labels with empty masks: "
        f"{len(empty_mask_positive_results)}\n"
    )

    f.write(
        "\n"
    )

    # --------------------------------------------------------
    # Selected cases
    # --------------------------------------------------------

    for category, result in selected_cases:

        f.write(
            "=" * 80
            + "\n"
        )

        f.write(
            f"{category}\n"
        )

        f.write(
            f"Index: "
            f"{result['index']}\n"
        )

        f.write(
            f"Label: "
            f"{result['label']}\n"
        )

        f.write(
            f"Dice: "
            f"{result['dice']:.6f}\n"
        )

        f.write(
            f"IoU: "
            f"{result['iou']:.6f}\n"
        )

        f.write(
            f"True pixels: "
            f"{int(result['true_pixels'])}\n"
        )

        f.write(
            f"Predicted pixels: "
            f"{int(result['predicted_pixels'])}\n"
        )

        f.write(
            f"Max probability: "
            f"{result['max_probability']:.6f}\n"
        )

        f.write(
            f"Mean probability: "
            f"{result['mean_probability']:.6f}\n"
        )

        f.write(
            f"Image: "
            f"{result['image_path']}\n"
        )

        f.write(
            f"Mask: "
            f"{result['mask_path']}\n"
        )

        f.write(
            "\n"
        )

    # --------------------------------------------------------
    # Empty mask positives
    # --------------------------------------------------------

    f.write(
        "=" * 80
        + "\n"
    )

    f.write(
        "POSITIVE LABELS WITH EMPTY MASKS\n"
    )

    f.write(
        "=" * 80
        + "\n"
    )

    f.write(
        f"Count: "
        f"{len(empty_mask_positive_results)}\n"
    )

    f.write(
        "\n"
    )

    for result in empty_mask_positive_results:

        f.write(
            f"Index: "
            f"{result['index']}\n"
        )

        f.write(
            f"Image: "
            f"{result['image_path']}\n"
        )

        f.write(
            f"Mask: "
            f"{result['mask_path']}\n"
        )

        f.write(
            "\n"
        )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 80)
print("VALIDATION VISUALIZATION COMPLETE")
print("=" * 80)

print()
print(
    "Output directory:"
)

print(
    OUTPUT_DIR
)

print()
print(
    "Generated:"
)

print(
    " - 3 best positive cases"
)

print(
    " - 3 genuine difficult positive cases"
)

print(
    " - 3 negative false-positive cases"
)

print(
    " - validation_summary.txt"
)

print()
print(
    "IMPORTANT:"
)

print(
    "Difficult positive cases contain "
    "real ground-truth edema pixels."
)

print(
    "Threshold:",
    THRESHOLD
)