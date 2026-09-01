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
# IMPORTS
# ============================================================

import numpy as np
import tensorflow as tf

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator,
    load_image,
    load_mask
)


# ============================================================
# CONFIGURATION
# ============================================================

CSV_PATH = "dataset/edema_processed/train.csv"

IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224

LEARNING_RATE = 1e-3

TRAINING_STEPS = 300

THRESHOLD = 0.5


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("MOBILENET FEATURE + SIMPLE DECODER OVERFIT TEST")
print("=" * 70)


# ============================================================
# LOAD DATA GENERATOR
# ============================================================

generator = EdemaSegmentationGenerator(
    CSV_PATH,
    batch_size=4,
    shuffle=False,
    oversample_positive=False
)


# ============================================================
# SELECT FOUR POSITIVE SAMPLES
# ============================================================

positive_indices = generator.positive_indices[:4]

if len(positive_indices) < 4:
    raise ValueError(
        "The dataset contains fewer than 4 positive samples."
    )


print()
print("Indices:", positive_indices)


# ============================================================
# LOAD FOUR IMAGES AND MASKS
# ============================================================

images = []
masks = []

for idx in positive_indices:

    row = generator.df.iloc[int(idx)]

    image = load_image(
        row["image_path"]
    )

    mask = load_mask(
        row["mask_path"]
    )

    images.append(image)
    masks.append(mask)


x = np.asarray(
    images,
    dtype=np.float32
)

y = np.asarray(
    masks,
    dtype=np.float32
)


# ============================================================
# DATA CHECK
# ============================================================

print()
print("Input :", x.shape)
print("Mask  :", y.shape)

print(
    "GT pixels:",
    [
        int(mask.sum())
        for mask in y
    ]
)

print()
print(
    "Image min:",
    float(x.min())
)

print(
    "Image max:",
    float(x.max())
)

print(
    "Image mean:",
    float(x.mean())
)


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
# FREEZE MOBILENET
# ============================================================

encoder.trainable = False


print(
    "Encoder trainable:",
    encoder.trainable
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
# EXTRACT FEATURES
# ============================================================

print()
print("Extracting frozen MobileNet features...")


(
    skip112,
    skip56,
    skip28,
    skip14,
    bottleneck
) = full_feature_encoder.predict(
    x,
    verbose=0
)


# ============================================================
# FEATURE STATISTICS
# ============================================================

print()
print("Feature tensors:")

features = [
    ("skip112", skip112),
    ("skip56", skip56),
    ("skip28", skip28),
    ("skip14", skip14),
    ("bottleneck", bottleneck)
]


for name, feature in features:

    print(
        f"{name:10s} | "
        f"shape={feature.shape} | "
        f"mean={float(feature.mean()):.6f} | "
        f"std={float(feature.std()):.6f}"
    )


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
    # Dice component
    # --------------------------------------------------------

    probabilities = tf.nn.sigmoid(
        logits
    )

    dice = dice_coefficient(
        y_true,
        probabilities
    )

    return (
        bce
        +
        (
            1.0 - dice
        )
    )


# ============================================================
# FEATURE LIST
# ============================================================

feature_inputs = [
    skip112,
    skip56,
    skip28,
    skip14,
    bottleneck
]


# ============================================================
# INITIAL PREDICTION
# ============================================================

print()
print("Initial decoder prediction...")


initial_logits = decoder(
    feature_inputs,
    training=False
)


initial_probabilities = tf.nn.sigmoid(
    initial_logits
)


print(
    "Initial logit min :",
    float(
        tf.reduce_min(
            initial_logits
        )
    )
)

print(
    "Initial logit max :",
    float(
        tf.reduce_max(
            initial_logits
        )
    )
)

print(
    "Initial logit mean:",
    float(
        tf.reduce_mean(
            initial_logits
        )
    )
)

print(
    "Initial probability min:",
    float(
        tf.reduce_min(
            initial_probabilities
        )
    )
)

print(
    "Initial probability max:",
    float(
        tf.reduce_max(
            initial_probabilities
        )
    )
)

print(
    "Initial probability mean:",
    float(
        tf.reduce_mean(
            initial_probabilities
        )
    )
)

print(
    "Initial Dice:",
    float(
        dice_coefficient(
            y,
            initial_probabilities
        )
    )
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)


# ============================================================
# TRAINING STEP
# ============================================================

@tf.function
def train_step(
    feature_inputs,
    target_masks
):

    with tf.GradientTape() as tape:

        logits = decoder(
            feature_inputs,
            training=True
        )

        loss_value = decoder_loss(
            target_masks,
            logits
        )

    gradients = tape.gradient(
        loss_value,
        decoder.trainable_variables
    )

    optimizer.apply_gradients(
        zip(
            gradients,
            decoder.trainable_variables
        )
    )

    probabilities = tf.nn.sigmoid(
        logits
    )

    dice_value = dice_coefficient(
        target_masks,
        probabilities
    )

    # --------------------------------------------------------
    # Gradient norm
    # --------------------------------------------------------

    valid_gradients = [
        gradient
        for gradient in gradients
        if gradient is not None
    ]

    if valid_gradients:

        gradient_norm = tf.sqrt(
            tf.add_n(
                [
                    tf.reduce_sum(
                        tf.square(
                            gradient
                        )
                    )
                    for gradient in valid_gradients
                ]
            )
        )

    else:

        gradient_norm = tf.constant(
            0.0,
            dtype=tf.float32
        )

    return (
        loss_value,
        dice_value,
        gradient_norm
    )


# ============================================================
# OVERFIT TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING 4-IMAGE OVERFIT TEST")
print("=" * 70)

print()
print("Training ONLY the decoder.")
print("MobileNet remains frozen.")
print()


for step in range(
    1,
    TRAINING_STEPS + 1
):

    (
        loss_value,
        dice_value,
        gradient_norm
    ) = train_step(
        feature_inputs,
        y
    )

    if (
        step == 1
        or step % 25 == 0
        or step == TRAINING_STEPS
    ):

        current_logits = decoder(
            feature_inputs,
            training=False
        )

        current_probabilities = tf.nn.sigmoid(
            current_logits
        )

        max_probability = tf.reduce_max(
            current_probabilities
        )

        mean_probability = tf.reduce_mean(
            current_probabilities
        )

        print(
            f"Step {step:3d} | "
            f"Loss={float(loss_value):.6f} | "
            f"GradNorm={float(gradient_norm):.6f} | "
            f"Dice={float(dice_value):.4f} | "
            f"Mean={float(mean_probability):.4f} | "
            f"Max={float(max_probability):.4f}"
        )


# ============================================================
# FINAL PREDICTION
# ============================================================

print()
print("=" * 70)
print("FINAL RESULT")
print("=" * 70)


final_logits = decoder(
    feature_inputs,
    training=False
)


final_probabilities = tf.nn.sigmoid(
    final_logits
).numpy()


# ============================================================
# FINAL SOFT DICE
# ============================================================

final_soft_dice = dice_coefficient(
    y,
    final_probabilities
)


print()
print(
    "Final soft Dice:",
    float(final_soft_dice)
)


# ============================================================
# FINAL PROBABILITY STATISTICS
# ============================================================

print()
print(
    "Final probability min :",
    float(final_probabilities.min())
)

print(
    "Final probability max :",
    float(final_probabilities.max())
)

print(
    "Final probability mean:",
    float(final_probabilities.mean())
)


# ============================================================
# THRESHOLD
# ============================================================

final_binary = (
    final_probabilities >= THRESHOLD
).astype(
    np.float32
)


print()
print(
    "Threshold:",
    THRESHOLD
)


# ============================================================
# PER-IMAGE DICE
# ============================================================

print()
print("FINAL PER-IMAGE DICE")
print()


for i in range(4):

    true_mask = y[i]

    predicted_mask = final_binary[i]

    intersection = (
        true_mask
        *
        predicted_mask
    ).sum()

    true_pixels = (
        true_mask.sum()
    )

    predicted_pixels = (
        predicted_mask.sum()
    )

    dice = (
        2.0 * intersection
        +
        1e-6
    ) / (
        true_pixels
        +
        predicted_pixels
        +
        1e-6
    )

    print(
        f"Image {i + 1}: "
        f"true={int(true_pixels):5d} "
        f"pred={int(predicted_pixels):7d} "
        f"dice={dice:.6f}"
    )


# ============================================================
# FINAL STATUS
# ============================================================

print()
print("=" * 70)
print("MOBILENET FEATURE + SIMPLE DECODER TEST COMPLETE")
print("=" * 70)