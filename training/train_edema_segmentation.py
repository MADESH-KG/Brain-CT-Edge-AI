"""
Train MobileNetV3Small + U-Net for brain CT edema segmentation.

Input:
    224 x 224 grayscale CT slices

Output:
    224 x 224 binary edema segmentation mask

Training strategy:
    - ImageNet-pretrained MobileNetV3Small encoder
    - U-Net style decoder
    - Positive-slice oversampling
    - BCE + Dice loss
    - Dice + IoU metrics
    - Best-model checkpointing
    - Early stopping
    - Learning-rate reduction
"""

import os
import sys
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


# Disable automatic JIT.

tf.config.optimizer.set_jit(False)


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
EPOCHS = 30

LEARNING_RATE = 1e-4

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

CHECKPOINT_DIR = (
    PROJECT_ROOT
    /
    "models/checkpoints/edema_mobilenetv3"
)

FINAL_MODEL = (
    PROJECT_ROOT
    /
    "models/edema_mobilenetv3_unet.keras"
)


# ============================================================
# GPU CONFIGURATION
# ============================================================

gpus = tf.config.list_physical_devices(
    "GPU"
)

print()
print("=" * 70)
print("MOBILENETV3 + U-NET EDEMA SEGMENTATION")
print("=" * 70)

print()
print("Project root:")
print(PROJECT_ROOT)

print()
print("TensorFlow:")
print(tf.__version__)

print()
print("GPUs:")
print(gpus)


if gpus:

    for gpu in gpus:

        try:

            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )

        except RuntimeError as e:

            print(
                "GPU configuration warning:",
                e
            )

else:

    print()
    print("WARNING: GPU NOT DETECTED")
    print("Training will use CPU.")


# ============================================================
# CREATE CHECKPOINT DIRECTORY
# ============================================================

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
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

    # Calculate Dice separately
    # for each image in the batch.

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

    intersection = tf.reduce_sum(
        y_true * y_pred,
        axis=1
    )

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
# WEIGHTED BCE + DICE SEGMENTATION LOSS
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
    # Weighted Binary Cross Entropy
    #
    # Edema pixels are rare compared with background pixels.
    # Give positive edema pixels more importance.
    # --------------------------------------------------------

    positive_weight = 5.0

    epsilon = tf.keras.backend.epsilon()

    y_pred = tf.clip_by_value(
        y_pred,
        epsilon,
        1.0 - epsilon
    )

    weighted_bce = -(
        positive_weight
        * y_true
        * tf.math.log(y_pred)
        +
        (1.0 - y_true)
        * tf.math.log(1.0 - y_pred)
    )

    weighted_bce = tf.reduce_mean(
        weighted_bce
    )

    # --------------------------------------------------------
    # Dice Loss
    # --------------------------------------------------------

    dl = dice_loss(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Combined Loss
    # --------------------------------------------------------

    return (
        weighted_bce
        +
        dl
    )


# ============================================================
# IOU METRIC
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

    # Convert probabilities into
    # binary segmentation.

    y_pred = tf.cast(
        y_pred >= 0.5,
        tf.float32
    )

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

    intersection = tf.reduce_sum(
        y_true * y_pred,
        axis=1
    )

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
print("Training CSV:")
print(TRAIN_CSV)

print()
print(
    "Original training samples:",
    len(train_generator.df)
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
print("Validation CSV:")
print(VAL_CSV)

print()
print(
    "Validation samples:",
    len(validation_generator.df)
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
    len(validation_generator)
)


# ============================================================
# VERIFY TRAINING BATCH
# ============================================================

print()
print("=" * 70)
print("VERIFYING TRAINING BATCH")
print("=" * 70)

# ------------------------------------------------------------
# IMPORTANT
# ------------------------------------------------------------
# Batch size is currently 1.
#
# Therefore, train_generator[0] may contain a negative
# CT slice with an empty edema mask.
#
# We search the first 100 batches until we find a
# positive edema mask.
# ------------------------------------------------------------

positive_found = False

max_check = min(
    len(train_generator),
    100
)

for batch_index in range(max_check):

    test_images, test_masks = (
        train_generator[batch_index]
    )

    mask_pixels = float(
        test_masks.sum()
    )

    print(
        f"Checking batch {batch_index:03d} | "
        f"Mask pixels: {mask_pixels:.0f}"
    )

    if mask_pixels > 0:

        positive_found = True

        print()
        print(
            "Positive batch found:",
            batch_index
        )

        print()

        print(
            "Images:",
            test_images.shape
        )

        print(
            "Masks:",
            test_masks.shape
        )

        print(
            "Image dtype:",
            test_images.dtype
        )

        print(
            "Mask dtype:",
            test_masks.dtype
        )

        print(
            "Image range:",
            float(test_images.min()),
            "to",
            float(test_images.max())
        )

        mask_values = tf.unique(
            tf.reshape(
                tf.convert_to_tensor(
                    test_masks
                ),
                [-1]
            )
        )[0].numpy()

        print(
            "Mask values:",
            mask_values
        )

        print(
            "Mask pixels:",
            mask_pixels
        )

        break


# ------------------------------------------------------------
# VERIFY POSITIVE MASK WAS FOUND
# ------------------------------------------------------------

if not positive_found:

    raise RuntimeError(
        "Could not find a positive edema mask "
        "in the first 100 training batches."
    )


print()

print(
    "Training batch verification: SUCCESS"
)

# ============================================================
# BUILD PRETRAINED MODEL
# ============================================================

print()
print("=" * 70)
print("BUILDING MODEL")
print("=" * 70)

print()
print(
    "Using ImageNet-pretrained MobileNetV3Small encoder weights."
)

model = build_edema_unet(
    input_shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        1
    ),
    weights="imagenet"
)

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
    "Parameters:",
    model.count_params()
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
print("Optimizer: Adam")

print(
    "Learning rate:",
    LEARNING_RATE
)

print(
    "Loss: BCE + Dice Loss"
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
            CHECKPOINT_DIR
            /
            "best_model.keras"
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
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)

print()
print("Epochs:")
print(EPOCHS)

print()
print("Batch size:")
print(BATCH_SIZE)

print()
print("Learning rate:")
print(LEARNING_RATE)

print()
print("Training batches:")
print(len(train_generator))

print()
print("Validation batches:")
print(len(validation_generator))

print()
print("GPU:")
print(gpus)

print()
print("=" * 70)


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

print()
print(
    "Best checkpoint:"
)

print(
    CHECKPOINT_DIR
    /
    "best_model.keras"
)


# ============================================================
# TRAINING SUMMARY
# ============================================================

print()
print("=" * 70)
print("TRAINING SUMMARY")
print("=" * 70)

if history.history:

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


print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)