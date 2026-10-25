"""
Brain CT Edema Segmentation - V4

Architecture:
    MobileNetV3Small + U-Net

Input:
    224 x 224 grayscale CT image
    values in [0, 1]

Output:
    224 x 224 raw logits

V4 changes:
    - Stable Weighted BCE + Dice loss
    - Positive pixel weight = 5.0
    - Learning rate = 1e-5
    - Positive slice oversampling = 0.5
    - Trainable MobileNetV3Small encoder
    - Positive-validation Dice used for best-model selection
    - Negative false-positive monitoring
    - NaN protection
    - Separate V4 checkpoints
"""

# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import json
import math
import time

import numpy as np
import tensorflow as tf

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)

from models.edema_unet import (
    build_edema_unet
)


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 8

EPOCHS = 25

LEARNING_RATE = 1e-5

POSITIVE_WEIGHT = 5.0

POSITIVE_RATIO = 0.5

THRESHOLD = 0.50

SMOOTH = 1e-6

EARLY_STOPPING_PATIENCE = 7

LR_REDUCTION_PATIENCE = 3

LR_REDUCTION_FACTOR = 0.5

MIN_LEARNING_RATE = 1e-7


# ============================================================
# DATA PATHS
# ============================================================

TRAIN_CSV = (
    PROJECT_ROOT
    /
    "dataset/edema_processed/train.csv"
)

VAL_CSV = (
    PROJECT_ROOT
    /
    "dataset/edema_processed/validation.csv"
)


# ============================================================
# V4 OUTPUT PATHS
# ============================================================

CHECKPOINT_DIR = (
    PROJECT_ROOT
    /
    "models/checkpoints/edema_mobilenetv3_v4"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BEST_MODEL = (
    CHECKPOINT_DIR
    /
    "best_model.keras"
)

FINAL_MODEL = (
    PROJECT_ROOT
    /
    "models/edema_mobilenetv3_v4_final.keras"
)

HISTORY_FILE = (
    CHECKPOINT_DIR
    /
    "training_history.json"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

np.random.seed(SEED)

tf.random.set_seed(SEED)


# ============================================================
# GPU CONFIGURATION
# ============================================================

print()
print("=" * 70)
print("TENSORFLOW / GPU INFORMATION")
print("=" * 70)

gpus = tf.config.list_physical_devices("GPU")

print()
print(
    "GPUs detected:",
    len(gpus)
)

for gpu in gpus:

    print(
        "GPU:",
        gpu
    )

    try:

        tf.config.experimental.set_memory_growth(
            gpu,
            True
        )

    except RuntimeError:

        pass


# ============================================================
# DICE COEFFICIENT
# ============================================================

def dice_coefficient(
    y_true,
    y_pred
):
    """
    Soft Dice coefficient.

    y_pred contains raw logits.
    Sigmoid is applied internally.
    """

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    probabilities = tf.nn.sigmoid(
        y_pred
    )

    y_true_flat = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    probability_flat = tf.reshape(
        probabilities,
        [
            tf.shape(probabilities)[0],
            -1
        ]
    )

    intersection = tf.reduce_sum(
        y_true_flat * probability_flat,
        axis=1
    )

    denominator = (
        tf.reduce_sum(
            y_true_flat,
            axis=1
        )
        +
        tf.reduce_sum(
            probability_flat,
            axis=1
        )
    )

    dice = (
        2.0 * intersection
        +
        SMOOTH
    ) / (
        denominator
        +
        SMOOTH
    )

    return tf.reduce_mean(
        dice
    )


# ============================================================
# IOU COEFFICIENT
# ============================================================

def iou_score(
    y_true,
    y_pred
):
    """
    Soft IoU score.

    y_pred contains raw logits.
    """

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    probabilities = tf.nn.sigmoid(
        y_pred
    )

    y_true_flat = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    probability_flat = tf.reshape(
        probabilities,
        [
            tf.shape(probabilities)[0],
            -1
        ]
    )

    intersection = tf.reduce_sum(
        y_true_flat * probability_flat,
        axis=1
    )

    union = (
        tf.reduce_sum(
            y_true_flat,
            axis=1
        )
        +
        tf.reduce_sum(
            probability_flat,
            axis=1
        )
        -
        intersection
    )

    iou = (
        intersection
        +
        SMOOTH
    ) / (
        union
        +
        SMOOTH
    )

    return tf.reduce_mean(
        iou
    )


# ============================================================
# V4 LOSS
# ============================================================

def segmentation_loss(
    y_true,
    y_pred
):
    """
    Stable Weighted BCE with logits + Dice loss.

    y_true:
        Binary edema mask.

    y_pred:
        RAW LOGITS.

    Positive pixels receive POSITIVE_WEIGHT.

    Final loss:

        Weighted BCE + Dice Loss
    """

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    # ========================================================
    # 1. WEIGHTED BCE
    # ========================================================

    weights = (
        1.0
        +
        (
            POSITIVE_WEIGHT - 1.0
        )
        *
        y_true
    )

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true,
        logits=y_pred
    )

    weighted_bce = tf.reduce_mean(
        weights * bce
    )

    # ========================================================
    # 2. DICE LOSS
    # ========================================================

    probabilities = tf.nn.sigmoid(
        y_pred
    )

    y_true_flat = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    probability_flat = tf.reshape(
        probabilities,
        [
            tf.shape(probabilities)[0],
            -1
        ]
    )

    intersection = tf.reduce_sum(
        y_true_flat * probability_flat,
        axis=1
    )

    denominator = (
        tf.reduce_sum(
            y_true_flat,
            axis=1
        )
        +
        tf.reduce_sum(
            probability_flat,
            axis=1
        )
    )

    dice = (
        2.0 * intersection
        +
        SMOOTH
    ) / (
        denominator
        +
        SMOOTH
    )

    dice_loss = tf.reduce_mean(
        1.0 - dice
    )

    # ========================================================
    # 3. TOTAL LOSS
    # ========================================================

    total_loss = (
        weighted_bce
        +
        dice_loss
    )

    return total_loss


# ============================================================
# BINARY DICE
# ============================================================

def binary_dice(
    y_true,
    y_pred
):
    """
    Binary Dice coefficient at THRESHOLD.
    """

    y_true = (
        np.asarray(y_true)
        >
        0.5
    )

    y_pred = (
        np.asarray(y_pred)
        >=
        THRESHOLD
    )

    intersection = np.logical_and(
        y_true,
        y_pred
    ).sum()

    true_pixels = y_true.sum()

    predicted_pixels = y_pred.sum()

    denominator = (
        true_pixels
        +
        predicted_pixels
    )

    if denominator == 0:

        if true_pixels == 0:

            return 1.0

        return 0.0

    return (
        2.0
        *
        intersection
        /
        denominator
    )


# ============================================================
# BINARY IOU
# ============================================================

def binary_iou(
    y_true,
    y_pred
):
    """
    Binary IoU at THRESHOLD.
    """

    y_true = (
        np.asarray(y_true)
        >
        0.5
    )

    y_pred = (
        np.asarray(y_pred)
        >=
        THRESHOLD
    )

    intersection = np.logical_and(
        y_true,
        y_pred
    ).sum()

    union = np.logical_or(
        y_true,
        y_pred
    ).sum()

    if union == 0:

        if y_true.sum() == 0:

            return 1.0

        return 0.0

    return (
        intersection
        /
        union
    )


# ============================================================
# CHECK DATA FILES
# ============================================================

print()
print("=" * 70)
print("CHECKING DATA FILES")
print("=" * 70)

print()
print(
    "Training CSV:",
    TRAIN_CSV
)

print(
    "Exists:",
    TRAIN_CSV.exists()
)

print()
print(
    "Validation CSV:",
    VAL_CSV
)

print(
    "Exists:",
    VAL_CSV.exists()
)

if not TRAIN_CSV.exists():

    raise FileNotFoundError(
        f"Training CSV not found:\n{TRAIN_CSV}"
    )

if not VAL_CSV.exists():

    raise FileNotFoundError(
        f"Validation CSV not found:\n{VAL_CSV}"
    )


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print()
print("=" * 70)
print("LOADING TRAINING DATA")
print("=" * 70)

train_generator = (
    EdemaSegmentationGenerator(
        csv_path=TRAIN_CSV,
        batch_size=BATCH_SIZE,
        shuffle=True,
        oversample_positive=True,
        positive_ratio=POSITIVE_RATIO
    )
)

print()
print(
    "Original training samples:",
    len(train_generator.df)
)

print(
    "Positive training samples:",
    len(train_generator.positive_indices)
)

print(
    "Negative training samples:",
    len(train_generator.negative_indices)
)

print(
    "Balanced training samples:",
    len(train_generator.indices)
)

print(
    "Training batches:",
    len(train_generator)
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print()
print("=" * 70)
print("LOADING VALIDATION DATA")
print("=" * 70)

validation_generator = (
    EdemaSegmentationGenerator(
        csv_path=VAL_CSV,
        batch_size=BATCH_SIZE,
        shuffle=False,
        oversample_positive=False,
        positive_ratio=POSITIVE_RATIO
    )
)

print()
print(
    "Validation samples:",
    len(validation_generator.df)
)

print(
    "Validation positive samples:",
    len(validation_generator.positive_indices)
)

print(
    "Validation negative samples:",
    len(validation_generator.negative_indices)
)

print(
    "Validation batches:",
    len(validation_generator)
)


# ============================================================
# VERIFY TRAINING BATCH
# ============================================================

print()
print("=" * 70)
print("VERIFYING TRAINING BATCH")
print("=" * 70)

train_x, train_y = (
    train_generator[0]
)

print()
print(
    "Input shape:",
    train_x.shape
)

print(
    "Mask shape:",
    train_y.shape
)

print(
    "Input dtype:",
    train_x.dtype
)

print(
    "Mask dtype:",
    train_y.dtype
)

print(
    "Input minimum:",
    float(train_x.min())
)

print(
    "Input maximum:",
    float(train_x.max())
)

print(
    "Mask minimum:",
    float(train_y.min())
)

print(
    "Mask maximum:",
    float(train_y.max())
)

print(
    "Mask pixels:",
    int(train_y.sum())
)


# ============================================================
# DATA VALIDATION
# ============================================================

expected_shape = (
    IMAGE_SIZE[0],
    IMAGE_SIZE[1],
    1
)

if train_x.shape[1:] != expected_shape:

    raise ValueError(
        "Unexpected training image shape: "
        +
        str(train_x.shape)
        +
        "\nExpected: "
        +
        str(
            (
                BATCH_SIZE,
                IMAGE_SIZE[0],
                IMAGE_SIZE[1],
                1
            )
        )
    )

if train_y.shape[1:] != expected_shape:

    raise ValueError(
        "Unexpected training mask shape: "
        +
        str(train_y.shape)
    )

if not np.isfinite(train_x).all():

    raise ValueError(
        "Training CT contains NaN or Inf values."
    )

if not np.isfinite(train_y).all():

    raise ValueError(
        "Training mask contains NaN or Inf values."
    )

if train_x.min() < 0.0:

    raise ValueError(
        "Training CT values are below 0."
    )

if train_x.max() > 1.0:

    raise ValueError(
        "Training CT values are above 1."
    )

unique_mask_values = set(
    train_y.flatten().tolist()
)

if not unique_mask_values.issubset(
    {
        0.0,
        1.0
    }
):

    raise ValueError(
        "Mask contains values other than 0 and 1: "
        +
        str(unique_mask_values)
    )

print()
print(
    "Training batch verification: PASSED"
)


# ============================================================
# BUILD MODEL
# ============================================================

print()
print("=" * 70)
print("BUILDING PRETRAINED MODEL")
print("=" * 70)

print()
print(
    "Using ImageNet-pretrained "
    "MobileNetV3Small encoder."
)

model = build_edema_unet(
    input_shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        1
    ),
    weights="imagenet"
)


# ============================================================
# FINE-TUNE ENCODER
# ============================================================

print()
print("=" * 70)
print("FINE-TUNING PRETRAINED ENCODER")
print("=" * 70)

encoder = model.get_layer(
    "MobileNetV3Small_Encoder"
)

encoder.trainable = True

print()
print(
    "Encoder:",
    encoder.name
)

print(
    "Encoder trainable:",
    encoder.trainable
)


# ============================================================
# MODEL INFORMATION
# ============================================================

print()
print("=" * 70)
print("MODEL INFORMATION")
print("=" * 70)

print()
print(
    "Model:",
    model.name
)

print(
    "Input shape:",
    model.input_shape
)

print(
    "Output shape:",
    model.output_shape
)

print(
    "Total parameters:",
    model.count_params()
)

trainable_parameters = (
    np.sum(
        [
            np.prod(
                variable.shape
            )
            for variable
            in model.trainable_weights
        ]
    )
)

non_trainable_parameters = (
    np.sum(
        [
            np.prod(
                variable.shape
            )
            for variable
            in model.non_trainable_weights
        ]
    )
)

print(
    "Trainable parameters:",
    int(trainable_parameters)
)

print(
    "Non-trainable parameters:",
    int(non_trainable_parameters)
)


# ============================================================
# COMPILE MODEL
# ============================================================

print()
print("=" * 70)
print("COMPILING MODEL")
print("=" * 70)

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)

model.compile(
    optimizer=optimizer,
    loss=segmentation_loss,
    metrics=[
        dice_coefficient,
        iou_score
    ]
)

print()
print(
    "Optimizer:",
    "Adam"
)

print(
    "Learning rate:",
    LEARNING_RATE
)

print(
    "Loss:",
    "Weighted BCE with logits + Dice"
)

print(
    "Positive pixel weight:",
    POSITIVE_WEIGHT
)

print(
    "Positive slice ratio:",
    POSITIVE_RATIO
)

print(
    "Metrics:",
    "Soft Dice + Soft IoU"
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

print()
print("=" * 70)
print("TRAINING CONFIGURATION")
print("=" * 70)

print()
print(
    "Image size:",
    IMAGE_SIZE
)

print(
    "Batch size:",
    BATCH_SIZE
)

print(
    "Epochs:",
    EPOCHS
)

print(
    "Learning rate:",
    LEARNING_RATE
)

print(
    "Positive pixel weight:",
    POSITIVE_WEIGHT
)

print(
    "Positive slice ratio:",
    POSITIVE_RATIO
)

print(
    "Prediction threshold:",
    THRESHOLD
)

print(
    "Training batches:",
    len(train_generator)
)

print(
    "Validation batches:",
    len(validation_generator)
)

print(
    "GPU count:",
    len(gpus)
)

print()
print(
    "Best model:",
    BEST_MODEL
)

print(
    "Final model:",
    FINAL_MODEL
)


# ============================================================
# LOSS / METRIC SANITY CHECK
# ============================================================

print()
print("=" * 70)
print("LOSS / METRIC SANITY CHECK")
print("=" * 70)

initial_predictions = model(
    train_x,
    training=False
)

initial_loss = segmentation_loss(
    train_y,
    initial_predictions
)

initial_dice = dice_coefficient(
    train_y,
    initial_predictions
)

initial_iou = iou_score(
    train_y,
    initial_predictions
)

print()
print(
    "Initial loss:",
    float(initial_loss.numpy())
)

print(
    "Initial Dice:",
    float(initial_dice.numpy())
)

print(
    "Initial IoU:",
    float(initial_iou.numpy())
)

if not np.isfinite(
    float(initial_loss.numpy())
):

    raise ValueError(
        "Initial loss is NaN or Inf."
    )

if not np.isfinite(
    float(initial_dice.numpy())
):

    raise ValueError(
        "Initial Dice is NaN or Inf."
    )

if not np.isfinite(
    float(initial_iou.numpy())
):

    raise ValueError(
        "Initial IoU is NaN or Inf."
    )

print()
print(
    "Loss/metric sanity check: PASSED"
)


# ============================================================
# VALIDATION EVALUATION
# ============================================================

def evaluate_validation_set(
    model,
    generator
):
    """
    Evaluate validation set using binary predictions.

    Separates:
        Positive slices
        Negative slices

    This prevents the large number of negative slices
    from hiding poor positive-slice performance.
    """

    positive_dice_values = []

    positive_iou_values = []

    positive_pred_pixels = []

    positive_true_pixels = []

    positive_any_prediction = 0

    positive_count = 0

    negative_any_prediction = 0

    negative_pred_pixels = []

    negative_count = 0

    max_negative_pixels = 0

    max_negative_probability = 0.0

    # --------------------------------------------------------
    # Validation is not oversampled and shuffle=False.
    # Therefore generator order follows the validation CSV.
    # --------------------------------------------------------

    total_samples = len(
        generator.df
    )

    batch_size = generator.batch_size

    for batch_index in range(
        len(generator)
    ):

        batch_x, batch_y = (
            generator[batch_index]
        )

        logits = model(
            batch_x,
            training=False
        )

        probabilities = tf.nn.sigmoid(
            logits
        ).numpy()

        batch_start = (
            batch_index
            *
            batch_size
        )

        batch_end = min(
            batch_start
            +
            len(batch_x),
            total_samples
        )

        batch_labels = (
            generator.df
            .iloc[
                batch_start:batch_end
            ]["label"]
            .to_numpy()
        )

        for sample_index in range(
            len(batch_x)
        ):

            true_mask = (
                batch_y[
                    sample_index,
                    ...,
                    0
                ]
                >
                0.5
            )

            probability_map = (
                probabilities[
                    sample_index,
                    ...,
                    0
                ]
            )

            predicted_mask = (
                probability_map
                >=
                THRESHOLD
            )

            true_pixels = int(
                true_mask.sum()
            )

            predicted_pixels = int(
                predicted_mask.sum()
            )

            # ------------------------------------------------
            # Determine positive/negative from GT mask.
            # ------------------------------------------------

            is_positive = (
                true_pixels > 0
            )

            if is_positive:

                positive_count += 1

                positive_true_pixels.append(
                    true_pixels
                )

                positive_pred_pixels.append(
                    predicted_pixels
                )

                if predicted_pixels > 0:

                    positive_any_prediction += 1

                positive_dice_values.append(
                    binary_dice(
                        true_mask,
                        predicted_mask
                    )
                )

                positive_iou_values.append(
                    binary_iou(
                        true_mask,
                        predicted_mask
                    )
                )

            else:

                negative_count += 1

                negative_pred_pixels.append(
                    predicted_pixels
                )

                if predicted_pixels > 0:

                    negative_any_prediction += 1

                if (
                    predicted_pixels
                    >
                    max_negative_pixels
                ):

                    max_negative_pixels = (
                        predicted_pixels
                    )

                sample_max_probability = (
                    float(
                        probability_map.max()
                    )
                )

                if (
                    sample_max_probability
                    >
                    max_negative_probability
                ):

                    max_negative_probability = (
                        sample_max_probability
                    )

    # ========================================================
    # FINAL METRICS
    # ========================================================

    mean_positive_dice = (
        float(
            np.mean(
                positive_dice_values
            )
        )
        if positive_dice_values
        else 0.0
    )

    mean_positive_iou = (
        float(
            np.mean(
                positive_iou_values
            )
        )
        if positive_iou_values
        else 0.0
    )

    mean_positive_pred_pixels = (
        float(
            np.mean(
                positive_pred_pixels
            )
        )
        if positive_pred_pixels
        else 0.0
    )

    mean_positive_true_pixels = (
        float(
            np.mean(
                positive_true_pixels
            )
        )
        if positive_true_pixels
        else 0.0
    )

    mean_negative_pred_pixels = (
        float(
            np.mean(
                negative_pred_pixels
            )
        )
        if negative_pred_pixels
        else 0.0
    )

    negative_fp_rate = (
        float(
            negative_any_prediction
            /
            negative_count
        )
        if negative_count > 0
        else 0.0
    )

    return {
        "positive_dice": mean_positive_dice,
        "positive_iou": mean_positive_iou,
        "mean_positive_pred_pixels": (
            mean_positive_pred_pixels
        ),
        "mean_positive_true_pixels": (
            mean_positive_true_pixels
        ),
        "positive_images_with_prediction": (
            positive_any_prediction
        ),
        "positive_images": (
            positive_count
        ),
        "negative_fp_rate": (
            negative_fp_rate
        ),
        "negative_images_with_prediction": (
            negative_any_prediction
        ),
        "negative_images": (
            negative_count
        ),
        "mean_negative_pred_pixels": (
            mean_negative_pred_pixels
        ),
        "max_negative_pred_pixels": (
            max_negative_pixels
        ),
        "max_negative_probability": (
            max_negative_probability
        )
    }


# ============================================================
# CUSTOM POSITIVE VALIDATION CALLBACK
# ============================================================

class PositiveValidationCallback(
    tf.keras.callbacks.Callback
):
    """
    Evaluate positive validation Dice after each epoch.

    Best model is selected using positive Dice.

    This avoids selecting a model based only on the
    majority of negative slices.
    """

    def __init__(
        self,
        validation_generator,
        best_model_path,
        patience=7
    ):

        super().__init__()

        self.validation_generator = (
            validation_generator
        )

        self.best_model_path = (
            Path(best_model_path)
        )

        self.patience = int(
            patience
        )

        self.best_positive_dice = (
            -np.inf
        )

        self.best_epoch = 0

        self.wait = 0

        self.results = []

        self.start_time = None

    def on_train_begin(
        self,
        logs=None
    ):

        self.start_time = time.time()

        print()
        print(
            "=" * 70
        )

        print(
            "POSITIVE VALIDATION MONITORING"
        )

        print(
            "=" * 70
        )

    def on_epoch_end(
        self,
        epoch,
        logs=None
    ):

        logs = logs or {}

        epoch_number = (
            epoch + 1
        )

        print()
        print(
            "-" * 70
        )

        print(
            "Evaluating validation set..."
        )

        metrics = evaluate_validation_set(
            self.model,
            self.validation_generator
        )

        positive_dice = (
            metrics[
                "positive_dice"
            ]
        )

        positive_iou = (
            metrics[
                "positive_iou"
            ]
        )

        print()
        print(
            f"Epoch {epoch_number}"
        )

        print(
            f"Positive Dice: "
            f"{positive_dice:.6f}"
        )

        print(
            f"Positive IoU: "
            f"{positive_iou:.6f}"
        )

        print(
            "Mean positive predicted pixels:",
            f"{metrics['mean_positive_pred_pixels']:.2f}"
        )

        print(
            "Mean positive true pixels:",
            f"{metrics['mean_positive_true_pixels']:.2f}"
        )

        print(
            "Positive images with prediction:",
            f"{metrics['positive_images_with_prediction']}/"
            f"{metrics['positive_images']}"
        )

        print(
            "Negative false-positive rate:",
            f"{metrics['negative_fp_rate']:.4f}"
        )

        print(
            "Negative images with prediction:",
            f"{metrics['negative_images_with_prediction']}/"
            f"{metrics['negative_images']}"
        )

        print(
            "Max negative predicted pixels:",
            metrics[
                "max_negative_pred_pixels"
            ]
        )

        print(
            "Max negative probability:",
            f"{metrics['max_negative_probability']:.6f}"
        )

        # ----------------------------------------------------
        # Store result
        # ----------------------------------------------------

        result = {
            "epoch": epoch_number,
            **metrics
        }

        self.results.append(
            result
        )

        # ----------------------------------------------------
        # Check NaN
        # ----------------------------------------------------

        if not np.isfinite(
            positive_dice
        ):

            print()
            print(
                "WARNING: Positive Dice is NaN/Inf."
            )

            self.wait += 1

        else:

            # ------------------------------------------------
            # Best model
            # ------------------------------------------------

            if (
                positive_dice
                >
                self.best_positive_dice
            ):

                self.best_positive_dice = (
                    positive_dice
                )

                self.best_epoch = (
                    epoch_number
                )

                self.wait = 0

                print()
                print(
                    "NEW BEST POSITIVE DICE!"
                )

                print(
                    f"Best Dice: "
                    f"{positive_dice:.6f}"
                )

                print(
                    f"Best IoU: "
                    f"{positive_iou:.6f}"
                )

                print()
                print(
                    "Saving best model..."
                )

                self.model.save(
                    self.best_model_path
                )

                print(
                    "Best model saved:"
                )

                print(
                    self.best_model_path
                )

            else:

                self.wait += 1

                print()
                print(
                    "No positive Dice improvement."
                )

                print(
                    "Patience:",
                    f"{self.wait}/{self.patience}"
                )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if self.wait >= self.patience:

            print()
            print(
                "=" * 70
            )

            print(
                "EARLY STOPPING"
            )

            print(
                "=" * 70
            )

            print(
                "Best positive Dice:",
                f"{self.best_positive_dice:.6f}"
            )

            print(
                "Best epoch:",
                self.best_epoch
            )

            self.model.stop_training = True


# ============================================================
# CALLBACKS
# ============================================================

positive_validation_callback = (
    PositiveValidationCallback(
        validation_generator=validation_generator,
        best_model_path=BEST_MODEL,
        patience=EARLY_STOPPING_PATIENCE
    )
)


reduce_lr_callback = (
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=LR_REDUCTION_FACTOR,
        patience=LR_REDUCTION_PATIENCE,
        min_lr=MIN_LEARNING_RATE,
        verbose=1
    )
)


# ============================================================
# START TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING V4 TRAINING")
print("=" * 70)

training_start_time = time.time()

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    callbacks=[
        positive_validation_callback,
        reduce_lr_callback
    ],
    verbose=1
)


# ============================================================
# TRAINING TIME
# ============================================================

training_time = (
    time.time()
    -
    training_start_time
)

print()
print(
    "=" * 70
)

print(
    "TRAINING FINISHED"
)

print(
    "=" * 70
)

print()
print(
    "Training time:",
    f"{training_time / 60.0:.2f} minutes"
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print()
print("=" * 70)
print("SAVING FINAL MODEL")
print("=" * 70)

model.save(
    FINAL_MODEL
)

print()
print(
    "Final model saved:"
)

print(
    FINAL_MODEL
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_data = {}

for key, values in history.history.items():

    history_data[key] = [
        float(value)
        if np.isfinite(value)
        else None
        for value in values
    ]

history_data[
    "positive_validation"
] = (
    positive_validation_callback.results
)

history_data[
    "best_positive_dice"
] = (
    float(
        positive_validation_callback.best_positive_dice
    )
)

history_data[
    "best_positive_epoch"
] = (
    int(
        positive_validation_callback.best_epoch
    )
)

history_data[
    "training_time_seconds"
] = (
    float(training_time)
)

history_data[
    "configuration"
] = {
    "image_size": list(
        IMAGE_SIZE
    ),
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "positive_weight": POSITIVE_WEIGHT,
    "positive_ratio": POSITIVE_RATIO,
    "threshold": THRESHOLD,
    "loss": (
        "Weighted BCE with logits + Dice"
    ),
    "architecture": (
        "MobileNetV3Small + U-Net"
    ),
    "encoder_trainable": True
}


with open(
    HISTORY_FILE,
    "w"
) as file:

    json.dump(
        history_data,
        file,
        indent=4
    )


print()
print(
    "Training history saved:"
)

print(
    HISTORY_FILE
)


# ============================================================
# FINAL BEST MODEL SUMMARY
# ============================================================

print()
print("=" * 70)
print("V4 TRAINING SUMMARY")
print("=" * 70)

print()

print(
    "Best positive Dice:",
    f"{positive_validation_callback.best_positive_dice:.6f}"
)

print(
    "Best epoch:",
    positive_validation_callback.best_epoch
)

print()
print(
    "Best model:",
    BEST_MODEL
)

print(
    "Final model:",
    FINAL_MODEL
)


# ============================================================
# LOAD BEST MODEL FOR FINAL VALIDATION
# ============================================================

print()
print("=" * 70)
print("FINAL BEST-MODEL VALIDATION")
print("=" * 70)

if BEST_MODEL.exists():

    print()
    print(
        "Loading best model..."
    )

    best_model = tf.keras.models.load_model(
        BEST_MODEL,
        custom_objects={
            "segmentation_loss":
                segmentation_loss,
            "dice_coefficient":
                dice_coefficient,
            "iou_score":
                iou_score
        },
        compile=False
    )

    final_metrics = (
        evaluate_validation_set(
            best_model,
            validation_generator
        )
    )

    print()
    print(
        "BEST MODEL RESULTS"
    )

    print(
        "Positive Dice:",
        f"{final_metrics['positive_dice']:.6f}"
    )

    print(
        "Positive IoU:",
        f"{final_metrics['positive_iou']:.6f}"
    )

    print(
        "Mean positive predicted pixels:",
        f"{final_metrics['mean_positive_pred_pixels']:.2f}"
    )

    print(
        "Mean positive true pixels:",
        f"{final_metrics['mean_positive_true_pixels']:.2f}"
    )

    print(
        "Positive images with prediction:",
        f"{final_metrics['positive_images_with_prediction']}/"
        f"{final_metrics['positive_images']}"
    )

    print(
        "Negative false-positive rate:",
        f"{final_metrics['negative_fp_rate']:.4f}"
    )

    print(
        "Negative images with prediction:",
        f"{final_metrics['negative_images_with_prediction']}/"
        f"{final_metrics['negative_images']}"
    )

    print(
        "Max negative predicted pixels:",
        final_metrics[
            "max_negative_pred_pixels"
        ]
    )

    print(
        "Max negative probability:",
        f"{final_metrics['max_negative_probability']:.6f}"
    )

else:

    print()
    print(
        "WARNING:"
    )

    print(
        "Best model file was not found."
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("V4 COMPLETE")
print("=" * 70)