"""
Brain CT Edge AI
V3 - MobileNetV3Small + U-Net

Purpose:
    Train a lightweight Brain CT edema segmentation model.

Architecture:
    224x224 grayscale CT
        ↓
    Grayscale → RGB
        ↓
    ImageNet MobileNetV3Small encoder
        ↓
    U-Net decoder
        ↓
    Raw edema logits

V3 changes:
    - MobileNetV3Small encoder remains trainable
    - Weighted BCE with logits
    - Focal Tversky loss
    - Positive pixel weight = 10
    - Positive-slice oversampling = 0.5
    - Learning rate = 5e-5
    - Positive-only validation Dice
    - Positive-only validation IoU
    - Negative false-positive analysis
    - Best model selected using positive validation Dice
    - Early stopping based on positive validation Dice
"""

# ============================================================
# IMPORTS
# ============================================================

import os
import sys
import json
from pathlib import Path

import numpy as np


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )


# ============================================================
# ENVIRONMENT
# ============================================================

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"

# Disable automatic XLA JIT.
os.environ["TF_XLA_FLAGS"] = (
    "--tf_xla_auto_jit=0"
)


# ============================================================
# TENSORFLOW
# ============================================================

import tensorflow as tf

tf.config.optimizer.set_jit(False)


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

    except Exception as e:

        print(
            "Could not enable memory growth:",
            e
        )


# ============================================================
# PROJECT IMPORTS
# ============================================================

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)

from models.edema_unet import (
    build_edema_unet
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 8

EPOCHS = 25

LEARNING_RATE = 5e-5

POSITIVE_WEIGHT = 10.0

POSITIVE_RATIO = 0.5

# Focal Tversky parameters.
#
# Higher beta means false negatives are penalized more.
ALPHA = 0.3
BETA = 0.7
GAMMA = 0.75

# Prediction threshold used for binary evaluation.
THRESHOLD = 0.50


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
# OUTPUT PATHS
# ============================================================

# IMPORTANT:
# Use a V3 directory so the V2 checkpoint is not overwritten.

CHECKPOINT_DIR = (
    PROJECT_ROOT
    /
    "models/checkpoints/edema_mobilenetv3_v3"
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
    "models/edema_mobilenetv3_v3_final.keras"
)

HISTORY_FILE = (
    CHECKPOINT_DIR
    /
    "training_history.json"
)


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

    smooth = tf.constant(
        1e-6,
        dtype=tf.float32
    )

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

    y_true = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    probabilities = tf.reshape(
        probabilities,
        [
            tf.shape(probabilities)[0],
            -1
        ]
    )

    intersection = tf.reduce_sum(
        y_true * probabilities,
        axis=1
    )

    denominator = (
        tf.reduce_sum(
            y_true,
            axis=1
        )
        +
        tf.reduce_sum(
            probabilities,
            axis=1
        )
    )

    dice = (
        2.0 * intersection
        +
        smooth
    ) / (
        denominator
        +
        smooth
    )

    return tf.reduce_mean(
        dice
    )


# ============================================================
# IOU SCORE
# ============================================================

def iou_score(
    y_true,
    y_pred
):
    """
    Soft IoU.

    y_pred contains raw logits.
    """

    smooth = tf.constant(
        1e-6,
        dtype=tf.float32
    )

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

    y_true = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    probabilities = tf.reshape(
        probabilities,
        [
            tf.shape(probabilities)[0],
            -1
        ]
    )

    intersection = tf.reduce_sum(
        y_true * probabilities,
        axis=1
    )

    union = (
        tf.reduce_sum(
            y_true,
            axis=1
        )
        +
        tf.reduce_sum(
            probabilities,
            axis=1
        )
        -
        intersection
    )

    iou = (
        intersection
        +
        smooth
    ) / (
        union
        +
        smooth
    )

    return tf.reduce_mean(
        iou
    )


# ============================================================
# FOCAL TVERSKY + WEIGHTED BCE LOSS
# ============================================================

def segmentation_loss(
    y_true,
    y_pred
):
    """
    Weighted BCE with logits + Focal Tversky loss.

    y_pred contains RAW LOGITS.

    Weighted BCE:
        Positive pixels receive POSITIVE_WEIGHT.

    Focal Tversky:
        alpha = false-positive weight
        beta  = false-negative weight
        gamma = focal exponent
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
    # 2. FOCAL TVERSKY
    # ========================================================

    probabilities = tf.nn.sigmoid(
        y_pred
    )

    smooth = 1e-6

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

    true_positive = tf.reduce_sum(
        y_true_flat * probability_flat,
        axis=1
    )

    false_positive = tf.reduce_sum(
        (1.0 - y_true_flat) * probability_flat,
        axis=1
    )

    false_negative = tf.reduce_sum(
        y_true_flat * (1.0 - probability_flat),
        axis=1
    )

    tversky = (
        true_positive
        +
        smooth
    ) / (
        true_positive
        +
        ALPHA * false_positive
        +
        BETA * false_negative
        +
        smooth
    )

    focal_tversky = tf.pow(
        1.0 - tversky,
        GAMMA
    )

    focal_tversky_loss = tf.reduce_mean(
        focal_tversky
    )

    # ========================================================
    # 3. COMBINED LOSS
    # ========================================================

    return (
        weighted_bce
        +
        focal_tversky_loss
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
        str(TRAIN_CSV),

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
        str(VAL_CSV),

        batch_size=BATCH_SIZE,

        shuffle=False,

        oversample_positive=False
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
# BASIC DATA VALIDATION
# ============================================================

if train_x.shape[1:] != (
    IMAGE_SIZE[0],
    IMAGE_SIZE[1],
    1
):

    raise ValueError(
        "Unexpected training image shape: "
        +
        str(train_x.shape)
    )

if train_y.shape[1:] != (
    IMAGE_SIZE[0],
    IMAGE_SIZE[1],
    1
):

    raise ValueError(
        "Unexpected training mask shape: "
        +
        str(train_y.shape)
    )

if train_x.min() < 0.0 or train_x.max() > 1.0:

    raise ValueError(
        "Training CT values are outside [0,1]."
    )

unique_mask_values = set(
    train_y.flatten().tolist()
)

if not unique_mask_values.issubset(
    {0.0, 1.0}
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
# FINE-TUNE MOBILENET ENCODER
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

print(
    "Trainable parameters:",
    sum(
        w.shape.num_elements()
        for w in model.trainable_weights
    )
)

print(
    "Non-trainable parameters:",
    sum(
        w.shape.num_elements()
        for w in model.non_trainable_weights
    )
)


# ============================================================
# COMPILE MODEL
# ============================================================

print()
print("=" * 70)
print("COMPILING MODEL")
print("=" * 70)

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss=segmentation_loss,

    metrics=[
        dice_coefficient,
        iou_score
    ]
)

print()
print(
    "Optimizer: Adam"
)

print(
    "Learning rate:",
    LEARNING_RATE
)

print(
    "Loss: Weighted BCE with logits + Focal Tversky"
)

print(
    "Tversky alpha:",
    ALPHA
)

print(
    "Tversky beta:",
    BETA
)

print(
    "Tversky gamma:",
    GAMMA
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
    "Metrics: Soft Dice + Soft IoU"
)


# ============================================================
# POSITIVE-ONLY VALIDATION
# ============================================================

def calculate_binary_metrics(
    y_true,
    probabilities,
    threshold=0.5
):
    """
    Calculate binary Dice and IoU.

    Inputs:
        y_true:
            [N,H,W,1]

        probabilities:
            [N,H,W,1]

    Returns:
        mean Dice
        mean IoU
        predicted pixel count
        number of samples with prediction
    """

    y_true = (
        np.asarray(y_true)
        >
        0.5
    )

    probabilities = np.asarray(
        probabilities
    )

    predictions = (
        probabilities
        >= threshold
    )

    dice_values = []
    iou_values = []

    predicted_pixel_counts = []

    non_empty_predictions = 0

    for i in range(
        len(y_true)
    ):

        true_mask = y_true[i]

        pred_mask = predictions[i]

        true_mask = true_mask.reshape(-1)

        pred_mask = pred_mask.reshape(-1)

        intersection = np.logical_and(
            true_mask,
            pred_mask
        ).sum()

        true_pixels = true_mask.sum()

        pred_pixels = pred_mask.sum()

        union = np.logical_or(
            true_mask,
            pred_mask
        ).sum()

        dice = (
            2.0 * intersection + 1e-6
        ) / (
            true_pixels
            +
            pred_pixels
            +
            1e-6
        )

        iou = (
            intersection + 1e-6
        ) / (
            union + 1e-6
        )

        dice_values.append(
            float(dice)
        )

        iou_values.append(
            float(iou)
        )

        predicted_pixel_counts.append(
            int(pred_pixels)
        )

        if pred_pixels > 0:

            non_empty_predictions += 1

    return (
        float(np.mean(dice_values)),
        float(np.mean(iou_values)),
        float(np.mean(predicted_pixel_counts)),
        int(non_empty_predictions)
    )


def evaluate_validation_set(
    model,
    generator
):
    """
    Evaluate the entire validation set.

    Separates:
        Positive CT slices
        Negative CT slices

    Positive images are identified from the
    ground-truth mask itself.
    """

    all_true = []
    all_probabilities = []

    print()
    print(
        "Running validation prediction..."
    )

    predictions = model.predict(
        generator,
        verbose=0
    )

    for batch_index in range(
        len(generator)
    ):

        _, batch_y = generator[
            batch_index
        ]

        start = (
            batch_index
            *
            generator.batch_size
        )

        end = min(
            start
            +
            len(batch_y),
            len(predictions)
        )

        batch_predictions = (
            predictions[start:end]
        )

        all_true.append(
            batch_y
        )

        all_probabilities.append(
            batch_predictions
        )

    y_true = np.concatenate(
        all_true,
        axis=0
    )

    probabilities = np.concatenate(
        all_probabilities,
        axis=0
    )

    # --------------------------------------------------------
    # Identify positive and negative images.
    # --------------------------------------------------------

    positive_indices = []

    negative_indices = []

    for i in range(
        len(y_true)
    ):

        mask_pixels = (
            y_true[i].sum()
        )

        if mask_pixels > 0:

            positive_indices.append(i)

        else:

            negative_indices.append(i)

    # --------------------------------------------------------
    # Positive cases.
    # --------------------------------------------------------

    positive_true = (
        y_true[
            positive_indices
        ]
    )

    positive_probabilities = (
        probabilities[
            positive_indices
        ]
    )

    if len(
        positive_indices
    ) > 0:

        (
            positive_dice,
            positive_iou,
            positive_pred_pixels,
            positive_non_empty
        ) = calculate_binary_metrics(
            positive_true,
            positive_probabilities,
            THRESHOLD
        )

    else:

        positive_dice = 0.0
        positive_iou = 0.0
        positive_pred_pixels = 0.0
        positive_non_empty = 0

    # --------------------------------------------------------
    # Negative cases.
    # --------------------------------------------------------

    negative_probabilities = (
        probabilities[
            negative_indices
        ]
    )

    negative_predictions = (
        negative_probabilities
        >= THRESHOLD
    )

    negative_pred_pixel_counts = (
        negative_predictions
        .reshape(
            len(negative_predictions),
            -1
        )
        .sum(
            axis=1
        )
    )

    negative_images_with_fp = int(
        np.sum(
            negative_pred_pixel_counts
            >
            0
        )
    )

    negative_fp_rate = (
        negative_images_with_fp
        /
        max(
            len(negative_indices),
            1
        )
    )

    max_negative_pixels = (
        int(
            negative_pred_pixel_counts.max()
        )
        if len(
            negative_pred_pixel_counts
        ) > 0
        else 0
    )

    return {

        "positive_count": int(
            len(positive_indices)
        ),

        "negative_count": int(
            len(negative_indices)
        ),

        "positive_dice": (
            positive_dice
        ),

        "positive_iou": (
            positive_iou
        ),

        "positive_mean_predicted_pixels": (
            positive_pred_pixels
        ),

        "positive_non_empty_predictions": (
            positive_non_empty
        ),

        "negative_images_with_false_positive": (
            negative_images_with_fp
        ),

        "negative_false_positive_rate": (
            negative_fp_rate
        ),

        "negative_max_predicted_pixels": (
            max_negative_pixels
        )
    }


# ============================================================
# CUSTOM CALLBACK
# ============================================================

class PositiveValidationCallback(
    tf.keras.callbacks.Callback
):
    """
    Evaluate positive validation performance
    after every epoch.

    Best model is selected using:

        positive validation Dice

    This prevents the large number of negative
    validation slices from dominating model selection.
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
            best_model_path
        )

        self.patience = patience

        self.best_positive_dice = -np.inf

        self.best_epoch = 0

        self.wait = 0

        self.history = {

            "val_positive_dice": [],

            "val_positive_iou": [],

            "val_negative_fp_rate": [],

            "val_positive_predicted_pixels": [],

            "val_negative_max_predicted_pixels": []
        }


    def on_epoch_end(
        self,
        epoch,
        logs=None
    ):

        if logs is None:

            logs = {}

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

        negative_fp_rate = (
            metrics[
                "negative_false_positive_rate"
            ]
        )

        positive_predicted_pixels = (
            metrics[
                "positive_mean_predicted_pixels"
            ]
        )

        negative_max_pixels = (
            metrics[
                "negative_max_predicted_pixels"
            ]
        )

        self.history[
            "val_positive_dice"
        ].append(
            positive_dice
        )

        self.history[
            "val_positive_iou"
        ].append(
            positive_iou
        )

        self.history[
            "val_negative_fp_rate"
        ].append(
            negative_fp_rate
        )

        self.history[
            "val_positive_predicted_pixels"
        ].append(
            positive_predicted_pixels
        )

        self.history[
            "val_negative_max_predicted_pixels"
        ].append(
            negative_max_pixels
        )

        # Add custom metrics to Keras logs.
        logs[
            "val_positive_dice"
        ] = positive_dice

        logs[
            "val_positive_iou"
        ] = positive_iou

        logs[
            "val_negative_fp_rate"
        ] = negative_fp_rate

        print()
        print(
            "-" * 70
        )

        print(
            "POSITIVE VALIDATION RESULTS"
        )

        print(
            "Positive samples:",
            metrics[
                "positive_count"
            ]
        )

        print(
            "Positive Dice:",
            f"{positive_dice:.6f}"
        )

        print(
            "Positive IoU:",
            f"{positive_iou:.6f}"
        )

        print(
            "Mean predicted pixels:",
            f"{positive_predicted_pixels:.2f}"
        )

        print(
            "Positive images with prediction:",
            f"{metrics['positive_non_empty_predictions']}/"
            f"{metrics['positive_count']}"
        )

        print()
        print(
            "NEGATIVE VALIDATION RESULTS"
        )

        print(
            "Negative samples:",
            metrics[
                "negative_count"
            ]
        )

        print(
            "Negative images with false positive:",
            f"{metrics['negative_images_with_false_positive']}/"
            f"{metrics['negative_count']}"
        )

        print(
            "Negative false-positive rate:",
            f"{negative_fp_rate:.6f}"
        )

        print(
            "Maximum negative predicted pixels:",
            negative_max_pixels
        )

        # ----------------------------------------------------
        # Save best model based on positive Dice.
        # ----------------------------------------------------

        if positive_dice > self.best_positive_dice:

            self.best_positive_dice = (
                positive_dice
            )

            self.best_epoch = (
                epoch + 1
            )

            self.wait = 0

            self.model.save(
                self.best_model_path
            )

            print()
            print(
                "✓ NEW BEST MODEL"
            )

            print(
                "Best positive Dice:",
                f"{positive_dice:.6f}"
            )

            print(
                "Best epoch:",
                self.best_epoch
            )

            print(
                "Saved:",
                self.best_model_path
            )

        else:

            self.wait += 1

            print()
            print(
                "No positive-Dice improvement:"
            )

            print(
                f"{self.wait}/{self.patience}"
            )

            if self.wait >= self.patience:

                print()
                print(
                    "Early stopping based on "
                    "positive validation Dice."
                )

                self.model.stop_training = True


# ============================================================
# CREATE CALLBACK
# ============================================================

positive_validation = (
    PositiveValidationCallback(
        validation_generator=validation_generator,
        best_model_path=str(BEST_MODEL),
        patience=7
    )
)


# ============================================================
# LEARNING RATE REDUCTION
# ============================================================

reduce_lr = (
    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        mode="min",

        factor=0.5,

        patience=3,

        min_lr=1e-6,

        verbose=1
    )
)


# ============================================================
# TRAINING INFORMATION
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
    "Tversky alpha:",
    ALPHA
)

print(
    "Tversky beta:",
    BETA
)

print(
    "Tversky gamma:",
    GAMMA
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
# LOSS SANITY CHECK
# ============================================================

print()
print("=" * 70)
print("LOSS / METRIC SANITY CHECK")
print("=" * 70)

initial_loss = segmentation_loss(
    train_y,
    model(
        train_x,
        training=False
    )
)

initial_dice = dice_coefficient(
    train_y,
    model(
        train_x,
        training=False
    )
)

initial_iou = iou_score(
    train_y,
    model(
        train_x,
        training=False
    )
)

print()
print(
    "Initial loss:",
    float(initial_loss)
)

print(
    "Initial Dice:",
    float(initial_dice)
)

print(
    "Initial IoU:",
    float(initial_iou)
)

if not np.isfinite(
    float(initial_loss)
):

    raise ValueError(
        "Initial loss is not finite."
    )

if not np.isfinite(
    float(initial_dice)
):

    raise ValueError(
        "Initial Dice is not finite."
    )

if not np.isfinite(
    float(initial_iou)
):

    raise ValueError(
        "Initial IoU is not finite."
    )

print()
print(
    "Loss/metric sanity check: PASSED"
)


# ============================================================
# START TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING V3 TRAINING")
print("=" * 70)

history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    callbacks=[
        positive_validation,
        reduce_lr
    ],

    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print()
print("=" * 70)
print("SAVING FINAL MODEL")
print("=" * 70)

model.save(
    str(FINAL_MODEL)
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

        for value in values
    ]


# Add positive-only validation history.

for key, values in (
    positive_validation.history.items()
):

    history_data[key] = [

        float(value)

        for value in values
    ]


with open(
    HISTORY_FILE,
    "w"
) as f:

    json.dump(
        history_data,
        f,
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
# TRAINING SUMMARY
# ============================================================

print()
print("=" * 70)
print("V3 TRAINING SUMMARY")
print("=" * 70)

if "loss" in history.history:

    print()

    print(
        "Final training loss:",
        history.history[
            "loss"
        ][-1]
    )

if "dice_coefficient" in history.history:

    print(
        "Final training Dice:",
        history.history[
            "dice_coefficient"
        ][-1]
    )

if "iou_score" in history.history:

    print(
        "Final training IoU:",
        history.history[
            "iou_score"
        ][-1]
    )

if "val_loss" in history.history:

    print()

    print(
        "Final validation loss:",
        history.history[
            "val_loss"
        ][-1]
    )

if "val_dice_coefficient" in history.history:

    print(
        "Final validation soft Dice:",
        history.history[
            "val_dice_coefficient"
        ][-1]
    )

if "val_iou_score" in history.history:

    print(
        "Final validation soft IoU:",
        history.history[
            "val_iou_score"
        ][-1]
    )


# ============================================================
# BEST POSITIVE VALIDATION RESULTS
# ============================================================

if (
    len(
        positive_validation.history[
            "val_positive_dice"
        ]
    )
    >
    0
):

    best_positive_dice = max(
        positive_validation.history[
            "val_positive_dice"
        ]
    )

    best_positive_epoch = (
        positive_validation.history[
            "val_positive_dice"
        ].index(
            best_positive_dice
        )
        +
        1
    )

    best_positive_iou = (
        positive_validation.history[
            "val_positive_iou"
        ][
            best_positive_epoch - 1
        ]
    )

    print()
    print(
        "=" * 70
    )

    print(
        "BEST POSITIVE VALIDATION RESULT"
    )

    print(
        "=" * 70
    )

    print()

    print(
        "Best positive Dice:",
        f"{best_positive_dice:.6f}"
    )

    print(
        "Corresponding positive IoU:",
        f"{best_positive_iou:.6f}"
    )

    print(
        "Best epoch:",
        best_positive_epoch
    )

    print(
        "Best model:",
        BEST_MODEL
    )


# ============================================================
# OUTPUT FILE CHECK
# ============================================================

print()
print("=" * 70)
print("OUTPUT FILE CHECK")
print("=" * 70)

print()
print(
    "Best checkpoint exists:",
    BEST_MODEL.exists()
)

print(
    "Final model exists:",
    FINAL_MODEL.exists()
)

print(
    "History exists:",
    HISTORY_FILE.exists()
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("V3 EDEMA SEGMENTATION TRAINING COMPLETE")
print("=" * 70)

print()

print(
    "Best checkpoint:"
)

print(
    BEST_MODEL
)

print()

print(
    "Final model:"
)

print(
    FINAL_MODEL
)

print()

print(
    "Training history:"
)

print(
    HISTORY_FILE
)

print()
print("=" * 70)