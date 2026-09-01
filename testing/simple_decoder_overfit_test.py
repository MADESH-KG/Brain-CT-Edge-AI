"""
Simple Decoder Overfit Test
===========================

Purpose:
    Verify that a small segmentation decoder can learn the
    four positive edema masks without involving MobileNet.

This isolates the segmentation loss + decoder learning problem.

Input:
    4 real positive CT images
    224 x 224 x 1

Output:
    224 x 224 x 1 edema logits

Expected:
    Loss should decrease substantially.
    Dice should increase substantially.
    Predictions should become concentrated around the
    ground-truth edema regions.
"""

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

IMAGE_SIZE = (224, 224)
LEARNING_RATE = 1e-3
STEPS = 300


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("SIMPLE DECODER OVERFIT TEST")
print("=" * 70)


# ============================================================
# LOAD FOUR POSITIVE SAMPLES
# ============================================================

generator = EdemaSegmentationGenerator(
    "dataset/edema_processed/train.csv",
    batch_size=1,
    shuffle=False,
    oversample_positive=False
)


indices = generator.positive_indices[:4]

print()
print("Indices:", indices)


# ============================================================
# LOAD IMAGES AND MASKS
# ============================================================

images = []
masks = []


for idx in indices:

    row = generator.df.iloc[int(idx)]

    image = load_image(
        row["image_path"]
    )

    mask = load_mask(
        row["mask_path"]
    )

    image = image.astype(
        np.float32
    )

    mask = mask.astype(
        np.float32
    )

    images.append(image)
    masks.append(mask)


x = np.stack(
    images,
    axis=0
).astype(np.float32)


y = np.stack(
    masks,
    axis=0
).astype(np.float32)


# ============================================================
# ENSURE CHANNEL DIMENSION
# ============================================================

if x.ndim == 3:

    x = np.expand_dims(
        x,
        axis=-1
    )


if y.ndim == 3:

    y = np.expand_dims(
        y,
        axis=-1
    )


print()
print("Input :", x.shape)
print("Mask  :", y.shape)

print(
    "GT pixels:",
    [
        int((mask > 0.5).sum())
        for mask in y
    ]
)


# ============================================================
# SIMPLE DECODER MODEL
# ============================================================

print()
print("Building simple decoder...")


inputs = tf.keras.Input(
    shape=(224, 224, 1),
    name="ct_input"
)


# ------------------------------------------------------------
# Feature extraction using ordinary convolutions
# ------------------------------------------------------------

c1 = tf.keras.layers.Conv2D(
    16,
    3,
    padding="same",
    activation="relu",
    name="conv1"
)(inputs)


c1 = tf.keras.layers.Conv2D(
    16,
    3,
    padding="same",
    activation="relu",
    name="conv2"
)(c1)


# ------------------------------------------------------------
# Downsample
# ------------------------------------------------------------

p1 = tf.keras.layers.MaxPooling2D(
    2,
    name="pool1"
)(c1)


c2 = tf.keras.layers.Conv2D(
    32,
    3,
    padding="same",
    activation="relu",
    name="conv3"
)(p1)


c2 = tf.keras.layers.Conv2D(
    32,
    3,
    padding="same",
    activation="relu",
    name="conv4"
)(c2)


# ------------------------------------------------------------
# Downsample
# ------------------------------------------------------------

p2 = tf.keras.layers.MaxPooling2D(
    2,
    name="pool2"
)(c2)


c3 = tf.keras.layers.Conv2D(
    64,
    3,
    padding="same",
    activation="relu",
    name="conv5"
)(p2)


c3 = tf.keras.layers.Conv2D(
    64,
    3,
    padding="same",
    activation="relu",
    name="conv6"
)(c3)


# ============================================================
# DECODER
# ============================================================

u1 = tf.keras.layers.UpSampling2D(
    2,
    interpolation="bilinear",
    name="up1"
)(c3)


u1 = tf.keras.layers.Concatenate(
    name="concat1"
)([
    u1,
    c2
])


u1 = tf.keras.layers.Conv2D(
    32,
    3,
    padding="same",
    activation="relu",
    name="decoder_conv1"
)(u1)


u1 = tf.keras.layers.Conv2D(
    32,
    3,
    padding="same",
    activation="relu",
    name="decoder_conv2"
)(u1)


u2 = tf.keras.layers.UpSampling2D(
    2,
    interpolation="bilinear",
    name="up2"
)(u1)


u2 = tf.keras.layers.Concatenate(
    name="concat2"
)([
    u2,
    c1
])


u2 = tf.keras.layers.Conv2D(
    16,
    3,
    padding="same",
    activation="relu",
    name="decoder_conv3"
)(u2)


u2 = tf.keras.layers.Conv2D(
    16,
    3,
    padding="same",
    activation="relu",
    name="decoder_conv4"
)(u2)


# ============================================================
# OUTPUT
# ============================================================

outputs = tf.keras.layers.Conv2D(
    1,
    1,
    padding="same",
    activation=None,
    name="edema_logits"
)(u2)


model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="Simple_Edema_Decoder"
)


# ============================================================
# DICE FUNCTION
# ============================================================

def dice_score(
    y_true,
    logits
):

    y_true = tf.cast(
        y_true,
        tf.float32
    )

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

    pred_flat = tf.reshape(
        probabilities,
        [
            tf.shape(probabilities)[0],
            -1
        ]
    )

    intersection = tf.reduce_sum(
        y_true_flat * pred_flat,
        axis=1
    )

    denominator = (
        tf.reduce_sum(
            y_true_flat,
            axis=1
        )
        +
        tf.reduce_sum(
            pred_flat,
            axis=1
        )
    )

    dice = (
        2.0 * intersection
        + 1e-6
    ) / (
        denominator
        + 1e-6
    )

    return tf.reduce_mean(
        dice
    )


# ============================================================
# LOSS
# ============================================================

def loss_fn(
    y_true,
    logits
):

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    # --------------------------------------------------------
    # BCE
    # --------------------------------------------------------

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true,
        logits=logits
    )

    bce = tf.reduce_mean(
        bce
    )

    # --------------------------------------------------------
    # Dice loss
    # --------------------------------------------------------

    dice = dice_score(
        y_true,
        logits
    )

    dice_loss = (
        1.0 - dice
    )

    return (
        bce
        +
        dice_loss
    )


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)


# ============================================================
# MODEL INFORMATION
# ============================================================

print()
print("Model:", model.name)

print(
    "Input:",
    model.input_shape
)

print(
    "Output:",
    model.output_shape
)

print(
    "Parameters:",
    model.count_params()
)


# ============================================================
# INITIAL PREDICTION
# ============================================================

print()
print("Initial prediction...")


initial_logits = model(
    x,
    training=False
)


initial_probabilities = tf.nn.sigmoid(
    initial_logits
).numpy()


print(
    "Probability min :",
    float(initial_probabilities.min())
)

print(
    "Probability max :",
    float(initial_probabilities.max())
)

print(
    "Probability mean:",
    float(initial_probabilities.mean())
)


initial_dice = dice_score(
    y,
    initial_logits
)


print(
    "Initial Dice:",
    float(initial_dice)
)


# ============================================================
# MANUAL TRAINING LOOP
# ============================================================

print()
print("Starting overfit test...")
print("Training on the SAME 4 positive images.")
print()


for step in range(
    1,
    STEPS + 1
):

    with tf.GradientTape() as tape:

        logits = model(
            x,
            training=True
        )

        loss = loss_fn(
            y,
            logits
        )

    gradients = tape.gradient(
        loss,
        model.trainable_variables
    )

    optimizer.apply_gradients(
        zip(
            gradients,
            model.trainable_variables
        )
    )

    if (
        step == 1
        or step % 25 == 0
    ):

        probabilities = tf.nn.sigmoid(
            logits
        )

        dice = dice_score(
            y,
            logits
        )

        max_probability = tf.reduce_max(
            probabilities
        )

        print(
            f"Step {step:3d} | "
            f"Loss: {float(loss):.6f} | "
            f"Dice: {float(dice):.4f} | "
            f"Max: {float(max_probability):.4f}"
        )


# ============================================================
# FINAL PREDICTION
# ============================================================

print()
print("=" * 70)
print("FINAL RESULT")
print("=" * 70)


final_logits = model(
    x,
    training=False
)


final_probabilities = tf.nn.sigmoid(
    final_logits
).numpy()


# ------------------------------------------------------------
# Calculate final Dice
# ------------------------------------------------------------

final_dice = dice_score(
    y,
    final_logits
)


print()
print(
    "Final Dice:",
    float(final_dice)
)


# ============================================================
# PER-IMAGE RESULTS
# ============================================================

for i in range(
    len(x)
):

    gt = y[i, :, :, 0]

    probability = final_probabilities[
        i,
        :,
        :,
        0
    ]

    prediction = (
        probability > 0.5
    )

    gt_pixels = int(
        (gt > 0.5).sum()
    )

    predicted_pixels = int(
        prediction.sum()
    )

    intersection = int(
        (
            prediction
            &
            (gt > 0.5)
        ).sum()
    )

    dice = (
        2.0 * intersection
        + 1e-6
    ) / (
        predicted_pixels
        + gt_pixels
        + 1e-6
    )

    print(
        f"Image {i+1}: "
        f"GT={gt_pixels:4d} | "
        f"Pred={predicted_pixels:5d} | "
        f"Dice={dice:.4f}"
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


print()
print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)