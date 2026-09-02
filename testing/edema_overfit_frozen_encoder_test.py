import sys; sys.path.insert(0, ".")
import numpy as np
import tensorflow as tf

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator,
    load_image,
    load_mask
)

from models.edema_unet import build_edema_unet


print("=" * 70)
print("CORRECTED MOBILE-NET U-NET OVERFIT TEST")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

g = EdemaSegmentationGenerator(
    "dataset/edema_processed/train.csv",
    batch_size=4,
    shuffle=False,
    oversample_positive=False
)

indices = g.positive_indices[:4]

x = np.asarray(
    [
        load_image(
            g.df.iloc[int(i)]["image_path"]
        )
        for i in indices
    ],
    dtype=np.float32
)

y = np.asarray(
    [
        load_mask(
            g.df.iloc[int(i)]["mask_path"]
        )
        for i in indices
    ],
    dtype=np.float32
)


print()
print("Indices:", indices)
print("Input:", x.shape)
print("Mask :", y.shape)

print(
    "GT pixels:",
    [
        int(np.sum(m > 0))
        for m in y
    ]
)


# ============================================================
# BUILD MODEL
# ============================================================

print()
print("Building model...")


model = build_edema_unet(
    input_shape=(224, 224, 1),
    weights="imagenet"
)


encoder = model.get_layer(
    "MobileNetV3Small_Encoder"
)

encoder.trainable = False


print(
    "Encoder trainable:",
    encoder.trainable
)


# ============================================================
# DICE LOSS
# ============================================================

def dice_loss(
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

    y_true_f = tf.reshape(
        y_true,
        [
            tf.shape(y_true)[0],
            -1
        ]
    )

    pred_f = tf.reshape(
        probabilities,
        [
            tf.shape(probabilities)[0],
            -1
        ]
    )

    intersection = tf.reduce_sum(
        y_true_f * pred_f,
        axis=1
    )

    denominator = (
        tf.reduce_sum(
            y_true_f,
            axis=1
        )
        +
        tf.reduce_sum(
            pred_f,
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

    return (
        1.0
        -
        tf.reduce_mean(dice)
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

    logits = tf.cast(
        logits,
        tf.float32
    )

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true,
        logits=logits
    )

    bce = tf.reduce_mean(
        bce
    )

    probabilities = tf.nn.sigmoid(
        logits
    )

    y_true_f = tf.reshape(
        y_true,
        [tf.shape(y_true)[0], -1]
    )

    pred_f = tf.reshape(
        probabilities,
        [tf.shape(probabilities)[0], -1]
    )

    intersection = tf.reduce_sum(
        y_true_f * pred_f,
        axis=1
    )

    denominator = (
        tf.reduce_sum(y_true_f, axis=1)
        +
        tf.reduce_sum(pred_f, axis=1)
    )

    dice = (
        2.0 * intersection + 1e-6
    ) / (
        denominator + 1e-6
    )

    dice = tf.reduce_mean(dice)

    return bce + (1.0 - dice)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3
    ),
    loss=loss_fn
)


print()
print("Model ready.")
print(
    "Total parameters:",
    model.count_params()
)


# ============================================================
# INITIAL PREDICTION
# ============================================================

print()
print("Initial prediction...")


logits = model.predict(
    x,
    verbose=0
)


probabilities = tf.nn.sigmoid(
    logits
).numpy()


print(
    "Probability min :",
    float(probabilities.min())
)

print(
    "Probability max :",
    float(probabilities.max())
)

print(
    "Probability mean:",
    float(probabilities.mean())
)


# ============================================================
# OVERFIT TEST
# ============================================================

print()
print("Starting overfit test...")
print("Training on the SAME 4 positive images.")
print()


for step in range(300):

    loss = model.train_on_batch(
        x,
        y
    )

    if (
        step == 0
        or
        (step + 1) % 10 == 0
    ):

        logits = model.predict(
            x,
            verbose=0
        )

        probabilities = tf.nn.sigmoid(
            logits
        ).numpy()

        dices = []

        for i in range(4):

            gt = (
                y[i, :, :, 0]
                > 0
            )

            pred = (
                probabilities[
                    i,
                    :,
                    :,
                    0
                ]
                >= 0.5
            )

            intersection = np.logical_and(
                gt,
                pred
            ).sum()

            dice = (
                2.0 * intersection
                /
                (
                    gt.sum()
                    +
                    pred.sum()
                    +
                    1e-8
                )
            )

            dices.append(
                dice
            )

        print(
            f"Step {step + 1:3d} | "
            f"Loss: {float(loss):.6f} | "
            f"Dice: {np.mean(dices):.4f} | "
            f"Max: {np.max(dices):.4f}"
        )


# ============================================================
# FINAL RESULT
# ============================================================

print()
print("=" * 70)
print("FINAL RESULT")
print("=" * 70)


logits = model.predict(
    x,
    verbose=0
)

probabilities = tf.nn.sigmoid(
    logits
).numpy()


for i in range(4):

    gt = (
        y[i, :, :, 0]
        > 0
    )

    pred = (
        probabilities[
            i,
            :,
            :,
            0
        ]
        >= 0.5
    )

    intersection = np.logical_and(
        gt,
        pred
    ).sum()

    dice = (
        2.0 * intersection
        /
        (
            gt.sum()
            +
            pred.sum()
            +
            1e-8
        )
    )

    print(
        f"Image {i + 1}: "
        f"GT={gt.sum():4d} | "
        f"Pred={pred.sum():5d} | "
        f"Dice={dice:.4f}"
    )


print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)