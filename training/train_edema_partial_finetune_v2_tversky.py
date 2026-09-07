from pathlib import Path
"""
MobileNetV3Small + Simple Decoder Overfit Test

Purpose
-------
Test whether frozen MobileNetV3Small features contain enough
information for a trainable decoder to learn edema segmentation
on four positive CT slices.

Pipeline:

    CT grayscale [0,1]
            |
            v
      Grayscale -> RGB
            |
            v
         [-1,1]
            |
            v
    MobileNetV3Small
       FROZEN
            |
            +---- 112 x 112 x 16
            +---- 56  x 56  x 16
            +---- 28  x 28  x 24
            +---- 14  x 14  x 48
            +---- 7   x 7   x 576
                         |
                         v
                  Simple Decoder
                         |
                         v
                  224 x 224 mask

This version correctly connects:

    grayscale input
          ->
    RGB/scaling
          ->
    MobileNet
          ->
    internal feature tensors

There are NO disconnected KerasTensors.
"""


# ============================================================
# ============================================================
# IMPORTS
# ============================================================

import json
import numpy as np
import tensorflow as tf

from pathlib import Path

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224

# FULL DATASET CONFIGURATION
# ============================================================

TRAIN_CSV = "dataset/edema_processed/train.csv"
VAL_CSV   = "dataset/edema_processed/validation.csv"

BATCH_SIZE = 8
LEARNING_RATE = 1e-5

EPOCHS = 15
PATIENCE = 4

BEST_MODEL_PATH = (
    "models/checkpoints/"
    "edema_mobilenetv3_partial_v2_tversky/"
    "best_model.keras"
)

FINAL_MODEL_PATH = (
    "models/"
    "edema_mobilenetv3_partial_v2_tversky_final.keras"
)

HISTORY_PATH = (
    "models/checkpoints/"
    "edema_mobilenetv3_partial_v2_tversky/"
    "training_history.json"
)


# ============================================================
# CREATE DATA GENERATORS
# ============================================================

print()
print("=" * 70)
print("CREATING FULL DATASET GENERATORS")
print("=" * 70)

train_generator = EdemaSegmentationGenerator(
    TRAIN_CSV,
    batch_size=BATCH_SIZE,
    shuffle=True,
    oversample_positive=True,
    positive_ratio=0.5
)

val_generator = EdemaSegmentationGenerator(
    VAL_CSV,
    batch_size=BATCH_SIZE,
    shuffle=False,
    oversample_positive=False
)

print()
print("Training slices :", len(train_generator.df))
print("Validation slices:", len(val_generator.df))

print(
    "Training batches :",
    len(train_generator)
)

print(
    "Validation batches:",
    len(val_generator)
)

print(
    "Training positive:",
    len(train_generator.positive_indices)
)

print(
    "Validation positive:",
    len(val_generator.positive_indices)
)


# ============================================================
# IMPORTANT
# ============================================================
#
# The old script loaded four images and extracted their
# features into memory.
#
# The full experiment MUST NOT do that.
#
# Instead:
#
#     batch images
#          |
#          v
#     frozen MobileNet
#          |
#          v
#     five feature maps
#          |
#          v
#     decoder
#
# This keeps GPU memory bounded.
# ============================================================

# BUILD MOBILENETV3SMALL
# ============================================================

print()
print("Building MobileNetV3Small encoder...")


encoder = tf.keras.applications.MobileNetV3Small(
    input_shape=(
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        3
    ),
    include_top=False,
    weights="imagenet",
    include_preprocessing=False
)


# ============================================================
# PARTIAL FINE-TUNING
# ============================================================
# Start from ImageNet pretrained weights.
# Keep most of MobileNet frozen and train only the deepest
# 48 encoder layers.
#
# This isolates the effect of partial encoder fine-tuning
# while keeping the V2 decoder and loss unchanged.

encoder.trainable = True

FINE_TUNE_LAYERS = 48

for layer in encoder.layers:
    layer.trainable = False

for layer in encoder.layers[-FINE_TUNE_LAYERS:]:
    layer.trainable = True

print(
    "Encoder total layers:",
    len(encoder.layers)
)

print(
    "Fine-tuning last layers:",
    FINE_TUNE_LAYERS
)

print(
    "Trainable encoder layers:",
    sum(
        1
        for layer in encoder.layers
        if layer.trainable
    )
)


# ============================================================
# FIND FEATURE LAYERS
#
# These are the feature layers already verified in your
# environment.
# ============================================================

skip112_layer = encoder.get_layer(
    "activation"
)

skip56_layer = encoder.get_layer(
    "expanded_conv_project_bn"
)

skip28_layer = encoder.get_layer(
    "expanded_conv_2_add"
)

skip14_layer = encoder.get_layer(
    "expanded_conv_7_add"
)


# ============================================================
# CHECK FEATURE SHAPES
# ============================================================

print()
print("Selected MobileNet features:")

print(
    "skip112   :",
    skip112_layer.output.shape
)

print(
    "skip56    :",
    skip56_layer.output.shape
)

print(
    "skip28    :",
    skip28_layer.output.shape
)

print(
    "skip14    :",
    skip14_layer.output.shape
)

print(
    "bottleneck:",
    encoder.output.shape
)


# ============================================================
# CREATE INTERNAL FEATURE MODEL
#
# IMPORTANT
# ---------
# This model uses the ORIGINAL MobileNet input.
#
# We are NOT trying to directly connect these tensors to the
# grayscale input yet.
#
# First:
#
#     MobileNet input
#          |
#          v
#     internal features
#
# Then we connect the preprocessing graph to this model.
# ============================================================

internal_encoder = tf.keras.Model(
    inputs=encoder.input,
    outputs=[
        skip112_layer.output,
        skip56_layer.output,
        skip28_layer.output,
        skip14_layer.output,
        encoder.output
    ],
    name="Frozen_MobileNet_Internal_Features"
)


# ============================================================
# CREATE GRAYSCALE INPUT
# ============================================================

print()
print("Preparing MobileNet input...")


gray_input = tf.keras.Input(
    shape=(
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        1
    ),
    name="gray_input"
)


# ============================================================
# GRAYSCALE -> RGB
# ============================================================

rgb = tf.keras.layers.Concatenate(
    axis=-1,
    name="gray_to_rgb"
)(
    [
        gray_input,
        gray_input,
        gray_input
    ]
)


# ============================================================
# [0,1] -> [-1,1]
#
# MobileNetV3Small with include_preprocessing=False expects
# the input in the [-1,1] range.
#
# Formula:
#
#     output = input * 2 - 1
# ============================================================

scaled_rgb = tf.keras.layers.Rescaling(
    scale=2.0,
    offset=-1.0,
    name="mobilenet_input_scaling"
)(
    rgb
)


# ============================================================
# CONNECT PREPROCESSING TO MOBILE NET
#
# THIS IS THE IMPORTANT FIX.
#
# We call the already-built internal_encoder with the
# symbolic scaled_rgb tensor.
#
# This creates feature tensors that are actually connected
# to gray_input.
# ============================================================

(
    symbolic_skip112,
    symbolic_skip56,
    symbolic_skip28,
    symbolic_skip14,
    symbolic_bottleneck
) = internal_encoder(
    scaled_rgb
)


# ============================================================
# CREATE COMPLETE FEATURE ENCODER
#
# Now every output is connected to gray_input.
# ============================================================

full_feature_encoder = tf.keras.Model(
    inputs=gray_input,
    outputs=[
        symbolic_skip112,
        symbolic_skip56,
        symbolic_skip28,
        symbolic_skip14,
        symbolic_bottleneck
    ],
    name="Frozen_MobileNet_Feature_Encoder"
)


# ============================================================

# ============================================================
# NO GLOBAL FEATURE EXTRACTION
# ============================================================
#
# Features are extracted batch-by-batch during training.
#
# This preserves the exact MobileNet preprocessing and keeps
# memory usage bounded.
# ============================================================

# BUILD SIMPLE DECODER
# ============================================================

print()
print("Building simple feature decoder...")


# ============================================================
# DECODER INPUTS
# ============================================================

decoder_skip112 = tf.keras.Input(
    shape=(
        112,
        112,
        16
    ),
    name="decoder_skip112"
)


decoder_skip56 = tf.keras.Input(
    shape=(
        56,
        56,
        16
    ),
    name="decoder_skip56"
)


decoder_skip28 = tf.keras.Input(
    shape=(
        28,
        28,
        24
    ),
    name="decoder_skip28"
)


decoder_skip14 = tf.keras.Input(
    shape=(
        14,
        14,
        48
    ),
    name="decoder_skip14"
)


decoder_bottleneck = tf.keras.Input(
    shape=(
        7,
        7,
        576
    ),
    name="decoder_bottleneck"
)


# ============================================================
# BOTTLENECK
#
# 7 x 7 x 576
#      ->
# 7 x 7 x 128
# ============================================================

d = tf.keras.layers.Conv2D(
    128,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="bottleneck_conv1"
)(
    decoder_bottleneck
)

d = tf.keras.layers.ReLU(
    name="bottleneck_relu1"
)(
    d
)

d = tf.keras.layers.Conv2D(
    128,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="bottleneck_conv2"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="bottleneck_relu2"
)(
    d
)


# ============================================================
# DECODER 7 -> 14
# ============================================================

d = tf.keras.layers.Conv2DTranspose(
    64,
    kernel_size=2,
    strides=2,
    padding="same",
    name="decoder14_up"
)(
    d
)

d = tf.keras.layers.Concatenate(
    name="decoder14_concat"
)(
    [
        d,
        decoder_skip14
    ]
)

d = tf.keras.layers.Conv2D(
    64,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder14_conv1"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder14_relu1"
)(
    d
)

d = tf.keras.layers.Conv2D(
    64,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder14_conv2"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder14_relu2"
)(
    d
)


# ============================================================
# DECODER 14 -> 28
# ============================================================

d = tf.keras.layers.Conv2DTranspose(
    48,
    kernel_size=2,
    strides=2,
    padding="same",
    name="decoder28_up"
)(
    d
)

d = tf.keras.layers.Concatenate(
    name="decoder28_concat"
)(
    [
        d,
        decoder_skip28
    ]
)

d = tf.keras.layers.Conv2D(
    48,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder28_conv1"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder28_relu1"
)(
    d
)

d = tf.keras.layers.Conv2D(
    48,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder28_conv2"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder28_relu2"
)(
    d
)


# ============================================================
# DECODER 28 -> 56
# ============================================================

d = tf.keras.layers.Conv2DTranspose(
    32,
    kernel_size=2,
    strides=2,
    padding="same",
    name="decoder56_up"
)(
    d
)

d = tf.keras.layers.Concatenate(
    name="decoder56_concat"
)(
    [
        d,
        decoder_skip56
    ]
)

d = tf.keras.layers.Conv2D(
    32,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder56_conv1"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder56_relu1"
)(
    d
)

d = tf.keras.layers.Conv2D(
    32,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder56_conv2"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder56_relu2"
)(
    d
)


# ============================================================
# DECODER 56 -> 112
# ============================================================

d = tf.keras.layers.Conv2DTranspose(
    16,
    kernel_size=2,
    strides=2,
    padding="same",
    name="decoder112_up"
)(
    d
)

d = tf.keras.layers.Concatenate(
    name="decoder112_concat"
)(
    [
        d,
        decoder_skip112
    ]
)

d = tf.keras.layers.Conv2D(
    16,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder112_conv1"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder112_relu1"
)(
    d
)

d = tf.keras.layers.Conv2D(
    16,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder112_conv2"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder112_relu2"
)(
    d
)


# ============================================================
# DECODER 112 -> 224
#
# No 224x224 MobileNet skip connection.
# ============================================================

d = tf.keras.layers.Conv2DTranspose(
    8,
    kernel_size=2,
    strides=2,
    padding="same",
    name="decoder224_up"
)(
    d
)

d = tf.keras.layers.Conv2D(
    8,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder224_conv1"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder224_relu1"
)(
    d
)

d = tf.keras.layers.Conv2D(
    8,
    kernel_size=3,
    padding="same",
    kernel_initializer="he_normal",
    name="decoder224_conv2"
)(
    d
)

d = tf.keras.layers.ReLU(
    name="decoder224_relu2"
)(
    d
)


# ============================================================
# FINAL OUTPUT
#
# RAW LOGITS
#
# No sigmoid here.
# ============================================================

output_logits = tf.keras.layers.Conv2D(
    1,
    kernel_size=1,
    padding="same",
    activation=None,
    name="edema_logits"
)(
    d
)


# ============================================================
# CREATE DECODER MODEL
# ============================================================

decoder = tf.keras.Model(
    inputs=[
        decoder_skip112,
        decoder_skip56,
        decoder_skip28,
        decoder_skip14,
        decoder_bottleneck
    ],
    outputs=output_logits,
    name="MobileNet_Feature_Simple_Decoder"
)


# ============================================================
# DECODER CHECK
# ============================================================

print()
print(
    "Decoder output:",
    decoder.output_shape
)

print(
    "Decoder parameters:",
    decoder.count_params()
)

print()
print("Decoder successfully built.")


# ============================================================
# DICE COEFFICIENT
# ============================================================

def dice_coefficient(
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
        1e-6
    ) / (
        denominator
        +
        1e-6
    )

    return tf.reduce_mean(
        dice
    )


# ============================================================
# LOSS
# ============================================================

def decoder_loss(
    y_true,
    logits
):

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    logits = tf.cast(
        logits,
        tf.float32
    )

    # --------------------------------------------------------
    # Binary cross entropy from logits
    # --------------------------------------------------------

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true,
        logits=logits
    )

    bce = tf.reduce_mean(
        bce
    )

    # --------------------------------------------------------
    # Tversky component
    # --------------------------------------------------------

    probabilities = tf.nn.sigmoid(
        logits
    )

    y_true_flat = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    probabilities_flat = tf.reshape(
        probabilities,
        [
            tf.shape(probabilities)[0],
            -1
        ]
    )

    true_positive = tf.reduce_sum(
        y_true_flat * probabilities_flat,
        axis=1
    )

    false_positive = tf.reduce_sum(
        (1.0 - y_true_flat) * probabilities_flat,
        axis=1
    )

    false_negative = tf.reduce_sum(
        y_true_flat * (1.0 - probabilities_flat),
        axis=1
    )

    alpha = 0.7
    beta = 0.3

    tversky = (
        true_positive + 1e-6
    ) / (
        true_positive
        + alpha * false_positive
        + beta * false_negative
        + 1e-6
    )

    tversky = tf.reduce_mean(
        tversky
    )

    return (
        bce
        +
        (
            1.0 - tversky
        )
    )


# ============================================================

# ============================================================
# BUILD COMPLETE END-TO-END MODEL
# ============================================================

print()
print("Connecting MobileNet encoder to decoder...")


symbolic_feature_inputs = [
    symbolic_skip112,
    symbolic_skip56,
    symbolic_skip28,
    symbolic_skip14,
    symbolic_bottleneck
]


full_output_logits = decoder(
    symbolic_feature_inputs,
    training=True
)


full_model = tf.keras.Model(
    inputs=gray_input,
    outputs=full_output_logits,
    name="BrainCT_Edema_MobileNetV3_PartialFineTuneV2"
)


# ============================================================
# LOAD V2 BEST CHECKPOINT
# ============================================================
# V4 starts from the trained V2 model so that the experiment
# isolates the effect of partial encoder fine-tuning.

V2_CHECKPOINT_PATH = (
    "models/checkpoints/"
    "edema_mobilenetv3_frozen_simple_v2_tversky/"
    "best_model.keras"
)

print()
print("Loading V2 best checkpoint...")
print("V2 checkpoint:", V2_CHECKPOINT_PATH)

full_model.load_weights(
    V2_CHECKPOINT_PATH
)

print("V2 checkpoint loaded successfully.")


# ============================================================
# APPLY PARTIAL FINE-TUNING
# ============================================================
# Freeze every MobileNet layer first, then unfreeze only
# the deepest 48 layers.

for layer in encoder.layers:
    layer.trainable = False

for layer in encoder.layers[-FINE_TUNE_LAYERS:]:
    layer.trainable = True

# Keep the wrapper trainable so gradients can propagate
# through the feature encoder.
#
# IMPORTANT:
# Setting a nested model trainable=True can recursively change
# child-layer trainability. Therefore this is done BEFORE the
# final selective freeze/unfreeze below.

full_feature_encoder.trainable = True

# Re-apply the exact partial fine-tuning selection after
# enabling the wrapper.
for layer in encoder.layers:
    layer.trainable = False

for layer in encoder.layers[-FINE_TUNE_LAYERS:]:
    layer.trainable = True

print()
print("Partial fine-tuning configuration applied.")
print("Fine-tuning last:", FINE_TUNE_LAYERS, "encoder layers.")


print()
print("Full model:")
print(
    "Total parameters   :",
    full_model.count_params()
)

print(
    "Decoder parameters :",
    decoder.count_params()
)

print(
    "Encoder trainable  :",
    encoder.trainable
)


# ============================================================
# DICE PER SAMPLE
# ============================================================

def dice_per_sample(
    y_true,
    probabilities
):

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    probabilities = tf.cast(
        probabilities,
        tf.float32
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

    return (
        2.0 * intersection
        +
        1e-6
    ) / (
        denominator
        +
        1e-6
    )


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)


# ============================================================
# TRAIN STEP
# ============================================================

@tf.function
def train_step(
    images,
    masks
):

    with tf.GradientTape() as tape:

        features = full_feature_encoder(
            images,
            training=False
        )

        logits = decoder(
            features,
            training=True
        )

        loss = decoder_loss(
            masks,
            logits
        )

    trainable_variables = (
        decoder.trainable_variables
        +
        encoder.trainable_variables
    )

    gradients = tape.gradient(
        loss,
        trainable_variables
    )

    optimizer.apply_gradients(
        zip(
            gradients,
            trainable_variables
        )
    )

    probabilities = tf.nn.sigmoid(
        logits
    )

    dice_values = dice_per_sample(
        masks,
        probabilities
    )

    positive = (
        tf.reduce_sum(
            tf.reshape(
                masks,
                [
                    tf.shape(masks)[0],
                    -1
                ]
            ),
            axis=1
        ) > 0
    )

    return (
        loss,
        tf.reduce_mean(dice_values),
        tf.reduce_sum(
            tf.boolean_mask(
                dice_values,
                positive
            )
        ),
        tf.reduce_sum(
            tf.cast(
                positive,
                tf.float32
            )
        )
    )


# ============================================================
# VALIDATION STEP
# ============================================================

@tf.function
def validation_step(
    images,
    masks
):

    features = full_feature_encoder(
        images,
        training=False
    )

    logits = decoder(
        features,
        training=False
    )

    loss = decoder_loss(
        masks,
        logits
    )

    probabilities = tf.nn.sigmoid(
        logits
    )

    dice_values = dice_per_sample(
        masks,
        probabilities
    )

    flat_masks = tf.reshape(
        masks,
        [
            tf.shape(masks)[0],
            -1
        ]
    )

    positive = (
        tf.reduce_sum(
            flat_masks,
            axis=1
        ) > 0
    )

    negative = tf.logical_not(
        positive
    )

    return (
        loss,
        tf.reduce_sum(dice_values),
        tf.reduce_sum(
            tf.cast(
                positive,
                tf.float32
            )
        ),
        tf.reduce_sum(
            tf.boolean_mask(
                dice_values,
                positive
            )
        ),
        tf.reduce_sum(
            tf.cast(
                negative,
                tf.float32
            )
        ),
        tf.reduce_sum(
            tf.boolean_mask(
                dice_values,
                negative
            )
        )
    )


# ============================================================
# CHECKPOINT DIRECTORY
# ============================================================

checkpoint_dir = Path(
    BEST_MODEL_PATH
).parent

checkpoint_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TRAINING HISTORY
# ============================================================

history = {
    "train_loss": [],
    "train_dice": [],
    "train_positive_dice": [],
    "val_loss": [],
    "val_dice": [],
    "val_positive_dice": [],
    "val_negative_dice": [],
    "learning_rate": []
}


best_val_positive_dice = -1.0
epochs_without_improvement = 0


# ============================================================
# FULL DATASET TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING FULL DATASET TRAINING")
print("=" * 70)

for epoch in range(
    1,
    EPOCHS + 1
):

    print()
    print(
        f"Epoch {epoch}/{EPOCHS}"
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train_loss_sum = 0.0
    train_dice_sum = 0.0

    train_positive_dice_sum = 0.0
    train_positive_count = 0.0

    for batch_index in range(
        len(train_generator)
    ):

        images, masks = train_generator[
            batch_index
        ]

        (
            batch_loss,
            batch_dice,
            batch_positive_dice_sum,
            batch_positive_count
        ) = train_step(
            tf.convert_to_tensor(
                images,
                dtype=tf.float32
            ),
            tf.convert_to_tensor(
                masks,
                dtype=tf.float32
            )
        )

        train_loss_sum += float(
            batch_loss
        )

        train_dice_sum += float(
            batch_dice
        )

        train_positive_dice_sum += float(
            batch_positive_dice_sum
        )

        train_positive_count += float(
            batch_positive_count
        )

        if (
            batch_index + 1
        ) % 50 == 0:

            print(
                f"  train batch "
                f"{batch_index + 1}/"
                f"{len(train_generator)}"
            )

    train_loss = (
        train_loss_sum
        /
        len(train_generator)
    )

    train_dice = (
        train_dice_sum
        /
        len(train_generator)
    )

    if train_positive_count > 0:

        train_positive_dice = (
            train_positive_dice_sum
            /
            train_positive_count
        )

    else:

        train_positive_dice = 0.0


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    val_loss_sum = 0.0

    val_dice_sum = 0.0
    val_count = 0.0

    val_positive_dice_sum = 0.0
    val_positive_count = 0.0

    val_negative_dice_sum = 0.0
    val_negative_count = 0.0

    for batch_index in range(
        len(val_generator)
    ):

        images, masks = val_generator[
            batch_index
        ]

        (
            batch_loss,
            batch_dice_sum,
            batch_positive_count,
            batch_positive_dice_sum,
            batch_negative_count,
            batch_negative_dice_sum
        ) = validation_step(
            tf.convert_to_tensor(
                images,
                dtype=tf.float32
            ),
            tf.convert_to_tensor(
                masks,
                dtype=tf.float32
            )
        )

        val_loss_sum += float(
            batch_loss
        )

        val_dice_sum += float(
            batch_dice_sum
        )

        batch_size_actual = (
            images.shape[0]
        )

        val_count += batch_size_actual

        val_positive_count += float(
            batch_positive_count
        )

        val_positive_dice_sum += float(
            batch_positive_dice_sum
        )

        val_negative_count += float(
            batch_negative_count
        )

        val_negative_dice_sum += float(
            batch_negative_dice_sum
        )

    val_loss = (
        val_loss_sum
        /
        len(val_generator)
    )

    val_dice = (
        val_dice_sum
        /
        val_count
    )

    val_positive_dice = (
        val_positive_dice_sum
        /
        val_positive_count
        if val_positive_count > 0
        else 0.0
    )

    val_negative_dice = (
        val_negative_dice_sum
        /
        val_negative_count
        if val_negative_count > 0
        else 0.0
    )


    current_lr = float(
        optimizer.learning_rate.numpy()
    )


    # --------------------------------------------------------
    # RECORD HISTORY
    # --------------------------------------------------------

    history["train_loss"].append(
        train_loss
    )

    history["train_dice"].append(
        train_dice
    )

    history["train_positive_dice"].append(
        train_positive_dice
    )

    history["val_loss"].append(
        val_loss
    )

    history["val_dice"].append(
        val_dice
    )

    history["val_positive_dice"].append(
        val_positive_dice
    )

    history["val_negative_dice"].append(
        val_negative_dice
    )

    history["learning_rate"].append(
        current_lr
    )


    # --------------------------------------------------------
    # PRINT EPOCH RESULT
    # --------------------------------------------------------

    print()
    print(
        f"train_loss          = {train_loss:.6f}"
    )

    print(
        f"train_dice          = {train_dice:.6f}"
    )

    print(
        f"train_positive_dice = "
        f"{train_positive_dice:.6f}"
    )

    print(
        f"val_loss            = {val_loss:.6f}"
    )

    print(
        f"val_dice            = {val_dice:.6f}"
    )

    print(
        f"val_positive_dice   = "
        f"{val_positive_dice:.6f}"
    )

    print(
        f"val_negative_dice   = "
        f"{val_negative_dice:.6f}"
    )

    print(
        f"learning_rate       = "
        f"{current_lr:.8f}"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    #
    # IMPORTANT:
    # We monitor positive validation Dice.
    #
    # This avoids selecting a model simply because it predicts
    # background well on the many negative slices.
    # --------------------------------------------------------

    if (
        val_positive_dice
        >
        best_val_positive_dice
    ):

        best_val_positive_dice = (
            val_positive_dice
        )

        epochs_without_improvement = 0

        full_model.save(
            BEST_MODEL_PATH
        )

        print()
        print(
            "BEST MODEL SAVED"
        )

        print(
            "Best positive val Dice:",
            f"{best_val_positive_dice:.6f}"
        )

    else:

        epochs_without_improvement += 1

        print()
        print(
            "No validation improvement."
        )

        print(
            "Patience:",
            f"{epochs_without_improvement}/"
            f"{PATIENCE}"
        )


    # --------------------------------------------------------
    # REDUCE LR ON PLATEAU
    # --------------------------------------------------------

    if (
        epochs_without_improvement >= 2
    ):

        new_lr = (
            current_lr * 0.5
        )

        if new_lr >= 1e-6:

            optimizer.learning_rate.assign(
                new_lr
            )

            print()
            print(
                "Reducing learning rate to:",
                f"{new_lr:.8f}"
            )


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print()
        print(
            "Early stopping."
        )

        break


    # --------------------------------------------------------
    # SHUFFLE TRAINING DATA
    # --------------------------------------------------------

    train_generator.on_epoch_end()


# ============================================================
# SAVE FINAL MODEL
# ============================================================

full_model.save(
    FINAL_MODEL_PATH
)


# ============================================================
# SAVE HISTORY
# ============================================================

import json

with open(
    HISTORY_PATH,
    "w"
) as f:

    json.dump(
        history,
        f,
        indent=2
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print()
print(
    "Best validation positive Dice:",
    f"{best_val_positive_dice:.6f}"
)

print()
print(
    "Best model:",
    BEST_MODEL_PATH
)

print(
    "Final model:",
    FINAL_MODEL_PATH
)

print(
    "History:",
    HISTORY_PATH
)

print()
print("MobileNet partial fine-tuning was applied to the deepest 48 layers.")
print("Decoder was trained on the full dataset.")
print("Validation data was never used for training.")
