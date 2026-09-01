import numpy as np
import tensorflow as tf

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator,
    load_image
)

from models.edema_unet import build_edema_unet


print("=" * 70)
print("MOBILENET ENCODER VARIANCE TEST")
print("=" * 70)


# ------------------------------------------------------------
# DATA
# ------------------------------------------------------------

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

print()
print("Indices:", indices)
print("Input shape:", x.shape)


# ------------------------------------------------------------
# MODEL
# ------------------------------------------------------------

model = build_edema_unet(
    input_shape=(224, 224, 1),
    weights="imagenet"
)

encoder = model.get_layer(
    "MobileNetV3Small_Encoder"
)

scaling = model.get_layer(
    "mobilenet_input_scaling"
)

rgb_layer = model.get_layer(
    "grayscale_to_rgb"
)


# ------------------------------------------------------------
# ENCODER INPUT
# ------------------------------------------------------------

rgb = rgb_layer([
    x,
    x,
    x
])

scaled = scaling(rgb)


print()
print("RGB shape:", rgb.shape)
print("Scaled shape:", scaled.shape)

print(
    "Scaled min:",
    float(tf.reduce_min(scaled))
)

print(
    "Scaled max:",
    float(tf.reduce_max(scaled))
)

print(
    "Scaled mean:",
    float(tf.reduce_mean(scaled))
)


# ------------------------------------------------------------
# ENCODER FEATURES
# ------------------------------------------------------------

features = encoder(
    scaled,
    training=False
)

names = [
    "skip112",
    "skip56",
    "skip28",
    "skip14",
    "bottleneck"
]


print()
print("=" * 70)
print("FEATURE VARIANCE")
print("=" * 70)


for name, feature in zip(
    names,
    features
):

    feature_np = feature.numpy()

    print()
    print(name)

    print(
        "  shape :",
        feature_np.shape
    )

    print(
        "  min   :",
        float(feature_np.min())
    )

    print(
        "  max   :",
        float(feature_np.max())
    )

    print(
        "  mean  :",
        float(feature_np.mean())
    )

    print(
        "  std   :",
        float(feature_np.std())
    )


    # --------------------------------------------------------
    # DIFFERENCE BETWEEN FOUR IMAGES
    # --------------------------------------------------------

    print(
        "  per-image mean:",
        [
            round(
                float(feature_np[i].mean()),
                6
            )
            for i in range(4)
        ]
    )

    print(
        "  per-image std :",
        [
            round(
                float(feature_np[i].std()),
                6
            )
            for i in range(4)
        ]
    )


print()
print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)