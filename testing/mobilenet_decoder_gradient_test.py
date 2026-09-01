import numpy as np
import tensorflow as tf

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator,
    load_image,
    load_mask
)

from models.edema_unet import build_edema_unet


print("=" * 70)
print("MOBILENET U-NET GRADIENT / LEARNING TEST")
print("=" * 70)


# ============================================================
# DATA
# ============================================================

g = EdemaSegmentationGenerator(
    "dataset/edema_processed/train.csv",
    batch_size=4,
    shuffle=False,
    oversample_positive=False
)

indices = g.positive_indices[:4]

x = np.asarray([
    load_image(
        g.df.iloc[int(i)]["image_path"]
    )
    for i in indices
], dtype=np.float32)

y = np.asarray([
    load_mask(
        g.df.iloc[int(i)]["mask_path"]
    )
    for i in indices
], dtype=np.float32)


print()
print("Indices:", indices)
print("Input :", x.shape)
print("Mask  :", y.shape)
print(
    "GT pixels:",
    [int(np.sum(m > 0)) for m in y]
)


# ============================================================
# MODEL
# ============================================================

print()
print("Building MobileNet U-Net...")


model = build_edema_unet(
    input_shape=(224, 224, 1),
    weights="imagenet"
)


encoder = model.get_layer(
    "MobileNetV3Small_Encoder"
)

encoder.trainable = True


print()
print("Encoder trainable:", encoder.trainable)
print("Total parameters:", model.count_params())


# ============================================================
# LOSS
# ============================================================

bce = tf.keras.losses.BinaryCrossentropy(
    from_logits=True
)


def dice_loss(y_true, logits):

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    probabilities = tf.nn.sigmoid(
        logits
    )

    y_true = tf.reshape(
        y_true,
        [tf.shape(y_true)[0], -1]
    )

    probabilities = tf.reshape(
        probabilities,
        [tf.shape(probabilities)[0], -1]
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
        2.0 * intersection + 1e-6
    ) / (
        denominator + 1e-6
    )

    return 1.0 - tf.reduce_mean(dice)


def loss_fn(y_true, logits):

    return (
        bce(y_true, logits)
        +
        dice_loss(y_true, logits)
    )


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=1e-3
)


# ============================================================
# INITIAL PREDICTION
# ============================================================

print()
print("Initial prediction...")


logits = model(
    x,
    training=True
)


probabilities = tf.nn.sigmoid(
    logits
)


print(
    "Logit min :",
    float(tf.reduce_min(logits))
)

print(
    "Logit max :",
    float(tf.reduce_max(logits))
)

print(
    "Logit mean:",
    float(tf.reduce_mean(logits))
)

print(
    "Prob mean :",
    float(tf.reduce_mean(probabilities))
)


# ============================================================
# MANUAL TRAINING
# ============================================================

print()
print("Starting manual gradient test...")
print()


for step in range(50):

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
        model.trainable_weights
    )

    gradient_values = [
        g
        for g in gradients
        if g is not None
    ]

    gradient_norm = tf.linalg.global_norm(
        gradient_values
    )

    optimizer.apply_gradients(
        zip(
            gradients,
            model.trainable_weights
        )
    )


    if step == 0 or (step + 1) % 5 == 0:

        logits = model(
            x,
            training=False
        )

        probabilities = tf.nn.sigmoid(
            logits
        ).numpy()

        dices = []

        for i in range(4):

            gt = (
                y[i, :, :, 0] > 0
            )

            pred = (
                probabilities[
                    i, :, :, 0
                ] >= 0.5
            )

            intersection = np.logical_and(
                gt,
                pred
            ).sum()

            dice = (
                2.0 * intersection
            ) / (
                gt.sum()
                +
                pred.sum()
                +
                1e-8
            )

            dices.append(dice)


        print(
            f"Step {step+1:3d} | "
            f"Loss={float(loss):.6f} | "
            f"GradNorm={float(gradient_norm):.6f} | "
            f"Dice={np.mean(dices):.4f} | "
            f"MaxDice={np.max(dices):.4f}"
        )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("FINAL RESULT")
print("=" * 70)


logits = model(
    x,
    training=False
)

probabilities = tf.nn.sigmoid(
    logits
).numpy()


for i in range(4):

    gt = (
        y[i, :, :, 0] > 0
    )

    pred = (
        probabilities[
            i, :, :, 0
        ] >= 0.5
    )

    intersection = np.logical_and(
        gt,
        pred
    ).sum()

    dice = (
        2.0 * intersection
    ) / (
        gt.sum()
        +
        pred.sum()
        +
        1e-8
    )

    print(
        f"Image {i+1}: "
        f"GT={gt.sum():4d} | "
        f"Pred={pred.sum():5d} | "
        f"Dice={dice:.4f}"
    )


print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)