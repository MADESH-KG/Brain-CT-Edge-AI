"""
Train MobileNetV3Small + U-Net for Brain CT edema segmentation.

Input:
    224 x 224 grayscale CT slices

Output:
    224 x 224 binary edema probability mask

Training strategy:
    - ImageNet-pretrained MobileNetV3Small encoder
    - Frozen pretrained encoder
    - U-Net style decoder
    - Positive-slice oversampling
    - Weighted BCE + Dice loss
    - Dice + IoU metrics
    - Best-model checkpointing
    - Early stopping
    - Learning-rate reduction
    - Final model saving
    - Training history saving
"""


# ============================================================
# IMPORTS
# ============================================================

import os
import sys
import json
from pathlib import Path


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

os.environ["TF_XLA_FLAGS"] = (
    "--tf_xla_auto_jit=0"
)


# ============================================================
# TENSORFLOW
# ============================================================

import tensorflow as tf


# Disable automatic XLA JIT.

tf.config.optimizer.set_jit(False)


# ============================================================
# GPU CONFIGURATION
# ============================================================

print()
print("=" * 70)
print("TENSORFLOW / GPU INFORMATION")
print("=" * 70)

gpus = tf.config.list_physical_devices(
    "GPU"
)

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

IMAGE_SIZE = (
    224,
    224
)

BATCH_SIZE = 8

EPOCHS = 20

LEARNING_RATE = 1e-4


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

CHECKPOINT_DIR = (
    PROJECT_ROOT
    /
    "models/checkpoints/edema_mobilenetv3"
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
    "models/edema_mobilenetv3_final.keras"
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

    # --------------------------------------------------------
    # Flatten each image separately.
    # --------------------------------------------------------

    y_true = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    y_pred = tf.reshape(
        y_pred,
        [
            tf.shape(y_pred)[0],
            -1
        ]
    )

    # --------------------------------------------------------
    # Intersection.
    # --------------------------------------------------------

    intersection = tf.reduce_sum(
        y_true * y_pred,
        axis=1
    )

    # --------------------------------------------------------
    # Denominator.
    # --------------------------------------------------------

    denominator = (
        tf.reduce_sum(
            y_true,
            axis=1
        )
        +
        tf.reduce_sum(
            y_pred,
            axis=1
        )
    )

    # --------------------------------------------------------
    # Dice.
    # --------------------------------------------------------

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
# DICE LOSS
# ============================================================

def dice_loss(
    y_true,
    y_pred
):

    return (
        1.0
        -
        dice_coefficient(
            y_true,
            y_pred
        )
    )


# ============================================================
# WEIGHTED BCE + DICE LOSS
# ============================================================

def segmentation_loss(
    y_true,
    y_pred
):

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    # --------------------------------------------------------
    # Positive edema pixels are relatively rare.
    #
    # Give edema pixels more importance.
    # --------------------------------------------------------

    positive_weight = 5.0

    epsilon = tf.keras.backend.epsilon()

    y_pred = tf.clip_by_value(
        y_pred,
        epsilon,
        1.0 - epsilon
    )

    # --------------------------------------------------------
    # Weighted Binary Cross Entropy.
    # --------------------------------------------------------

    weighted_bce = -(
        positive_weight
        *
        y_true
        *
        tf.math.log(
            y_pred
        )
        +
        (
            1.0 - y_true
        )
        *
        tf.math.log(
            1.0 - y_pred
        )
    )

    weighted_bce = tf.reduce_mean(
        weighted_bce
    )

    # --------------------------------------------------------
    # Dice loss.
    # --------------------------------------------------------

    dl = dice_loss(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Combined loss.
    # --------------------------------------------------------

    return (
        weighted_bce
        +
        dl
    )


# ============================================================
# IOU SCORE
# ============================================================

def iou_score(
    y_true,
    y_pred
):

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

    # --------------------------------------------------------
    # Flatten each image.
    # --------------------------------------------------------

    y_true = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    y_pred = tf.reshape(
        y_pred,
        [
            tf.shape(y_pred)[0],
            -1
        ]
    )

    # --------------------------------------------------------
    # Intersection.
    # --------------------------------------------------------

    intersection = tf.reduce_sum(
        y_true * y_pred,
        axis=1
    )

    # --------------------------------------------------------
    # Union.
    # --------------------------------------------------------

    union = (
        tf.reduce_sum(
            y_true,
            axis=1
        )
        +
        tf.reduce_sum(
            y_pred,
            axis=1
        )
        -
        intersection
    )

    # --------------------------------------------------------
    # IoU.
    # --------------------------------------------------------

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
# CHECK FILES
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

        positive_ratio=0.5
    )
)

print()
print(
    "Original training samples:",
    len(
        train_generator.df
    )
)

print(
    "Positive training samples:",
    len(
        train_generator.positive_indices
    )
)

print(
    "Negative training samples:",
    len(
        train_generator.negative_indices
    )
)

print(
    "Balanced training samples:",
    len(
        train_generator.indices
    )
)

print(
    "Training batches:",
    len(
        train_generator
    )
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
    len(
        validation_generator.df
    )
)

print(
    "Validation positive samples:",
    len(
        validation_generator.positive_indices
    )
)

print(
    "Validation negative samples:",
    len(
        validation_generator.negative_indices
    )
)

print(
    "Validation batches:",
    len(
        validation_generator
    )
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
    float(
        train_x.min()
    )
)

print(
    "Input maximum:",
    float(
        train_x.max()
    )
)

print(
    "Mask minimum:",
    float(
        train_y.min()
    )
)

print(
    "Mask maximum:",
    float(
        train_y.max()
    )
)

print(
    "Mask pixels:",
    int(
        train_y.sum()
    )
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
        + str(train_x.shape)
    )


if train_y.shape[1:] != (
    IMAGE_SIZE[0],
    IMAGE_SIZE[1],
    1
):

    raise ValueError(
        "Unexpected training mask shape: "
        + str(train_y.shape)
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
        + str(unique_mask_values)
    )

print()
print(
    "Training batch verification: PASSED"
)


# ============================================================
# BUILD PRETRAINED MODEL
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
# FREEZE MOBILENET ENCODER
# ============================================================

print()
print("=" * 70)
print("FREEZING PRETRAINED ENCODER")
print("=" * 70)

encoder = model.get_layer(
    "MobileNetV3Small_Encoder"
)

encoder.trainable = False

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
    "Loss: Weighted BCE + Dice Loss"
)

print(
    "Positive pixel weight:",
    5.0
)

print(
    "Metrics: Dice + IoU"
)


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = (
    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            BEST_MODEL
        ),

        monitor="val_dice_coefficient",

        mode="max",

        save_best_only=True,

        verbose=1
    )
)


early_stopping = (
    tf.keras.callbacks.EarlyStopping(

        monitor="val_dice_coefficient",

        mode="max",

        patience=7,

        restore_best_weights=True,

        verbose=1
    )
)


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
    "Training batches:",
    len(
        train_generator
    )
)

print(
    "Validation batches:",
    len(
        validation_generator
    )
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

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


# ============================================================
# TRAIN
# ============================================================

history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    callbacks=[
        checkpoint,
        early_stopping,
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
print("TRAINING SUMMARY")
print("=" * 70)

if "loss" in history.history:

    print()
    print(
        "Final training loss:",
        history.history["loss"][-1]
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
        "Final validation Dice:",
        history.history[
            "val_dice_coefficient"
        ][-1]
    )


if "val_iou_score" in history.history:

    print(
        "Final validation IoU:",
        history.history[
            "val_iou_score"
        ][-1]
    )


# ============================================================
# BEST VALIDATION DICE
# ============================================================

if "val_dice_coefficient" in history.history:

    best_val_dice = max(
        history.history[
            "val_dice_coefficient"
        ]
    )

    best_epoch = (
        history.history[
            "val_dice_coefficient"
        ].index(
            best_val_dice
        )
        +
        1
    )

    print()
    print(
        "Best validation Dice:",
        best_val_dice
    )

    print(
        "Best epoch:",
        best_epoch
    )


# ============================================================
# BEST VALIDATION IOU
# ============================================================

if "val_iou_score" in history.history:

    best_val_iou = max(
        history.history[
            "val_iou_score"
        ]
    )

    best_iou_epoch = (
        history.history[
            "val_iou_score"
        ].index(
            best_val_iou
        )
        +
        1
    )

    print()
    print(
        "Best validation IoU:",
        best_val_iou
    )

    print(
        "Best IoU epoch:",
        best_iou_epoch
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
print("EDema SEGMENTATION TRAINING COMPLETE")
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