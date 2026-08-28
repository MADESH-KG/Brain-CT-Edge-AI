"""
Simple U-Net for Brain CT Edema Segmentation.

Input:
    224 x 224 grayscale CT image

Output:
    224 x 224 binary edema probability mask
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


# ============================================================
# CONVOLUTION BLOCK
# ============================================================

def conv_block(x, filters, name):

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name=f"{name}_conv1"
    )(x)

    x = layers.BatchNormalization(
        name=f"{name}_bn1"
    )(x)

    x = layers.ReLU(
        name=f"{name}_relu1"
    )(x)

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name=f"{name}_conv2"
    )(x)

    x = layers.BatchNormalization(
        name=f"{name}_bn2"
    )(x)

    x = layers.ReLU(
        name=f"{name}_relu2"
    )(x)

    return x


# ============================================================
# ENCODER BLOCK
# ============================================================

def encoder_block(x, filters, name):

    features = conv_block(
        x,
        filters,
        name
    )

    pooled = layers.MaxPooling2D(
        pool_size=(2, 2),
        name=f"{name}_pool"
    )(features)

    return features, pooled


# ============================================================
# DECODER BLOCK
# ============================================================

def decoder_block(x, skip, filters, name):

    x = layers.Conv2DTranspose(
        filters,
        2,
        strides=2,
        padding="same",
        name=f"{name}_up"
    )(x)

    x = layers.Concatenate(
        name=f"{name}_concat"
    )([
        x,
        skip
    ])

    x = conv_block(
        x,
        filters,
        name
    )

    return x


# ============================================================
# BUILD U-NET
# ============================================================

def build_edema_unet(
    input_shape=(224, 224, 1),
    weights=None
):

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    inputs = layers.Input(
        shape=input_shape,
        name="ct_input"
    )

    # --------------------------------------------------------
    # ENCODER
    # --------------------------------------------------------

    skip1, x = encoder_block(
        inputs,
        32,
        "encoder1"
    )

    skip2, x = encoder_block(
        x,
        64,
        "encoder2"
    )

    skip3, x = encoder_block(
        x,
        128,
        "encoder3"
    )

    skip4, x = encoder_block(
        x,
        256,
        "encoder4"
    )

    # --------------------------------------------------------
    # BOTTLENECK
    # --------------------------------------------------------

    x = conv_block(
        x,
        512,
        "bottleneck"
    )

    # --------------------------------------------------------
    # DECODER
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip4,
        256,
        "decoder4"
    )

    x = decoder_block(
        x,
        skip3,
        128,
        "decoder3"
    )

    x = decoder_block(
        x,
        skip2,
        64,
        "decoder2"
    )

    x = decoder_block(
        x,
        skip1,
        32,
        "decoder1"
    )

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    outputs = layers.Conv2D(
        1,
        1,
        activation="sigmoid",
        name="edema_probability"
    )(x)

    model = Model(
        inputs,
        outputs,
        name="BrainCT_Edema_UNet"
    )

    return model


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("TESTING BRAIN CT EDEMA U-NET")
    print("=" * 70)

    model = build_edema_unet(
        input_shape=(224, 224, 1),
        weights=None
    )

    print()
    print("MODEL OK")
    print("Model:", model.name)
    print("Input:", model.input_shape)
    print("Output:", model.output_shape)
    print("Parameters:", model.count_params())

    print()
    print("=" * 70)
    print("MODEL TEST COMPLETE")
    print("=" * 70)