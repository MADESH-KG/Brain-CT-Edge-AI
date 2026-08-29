"""
MobileNetV3Small + U-Net for Brain CT Edema Segmentation.

Input:
    224 x 224 grayscale CT image

Output:
    224 x 224 binary edema probability mask
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


# ============================================================
# DECODER CONVOLUTION BLOCK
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
# BUILD MODEL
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
    # CONVERT GRAYSCALE → RGB
    # --------------------------------------------------------

    rgb = layers.Concatenate(
    axis=-1,
    name="grayscale_to_rgb"
)([
    inputs,
    inputs,
    inputs
])
    # --------------------------------------------------------
    # MOBILENETV3SMALL ENCODER
    # --------------------------------------------------------

    encoder = tf.keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=weights
    )

    # --------------------------------------------------------
    # IMPORTANT SKIP CONNECTIONS
    #
    # 112 x 112
    # 56  x 56
    # 28  x 28
    # 14  x 14
    # 7   x 7
    # --------------------------------------------------------

    skip112 = encoder.get_layer(
        "activation"
    ).output

    skip56 = encoder.get_layer(
        "expanded_conv_project_bn"
    ).output

    skip28 = encoder.get_layer(
        "expanded_conv_2_add"
    ).output

    skip14 = encoder.get_layer(
        "expanded_conv_7_add"
    ).output

    # Final MobileNet feature map.
    bottleneck = encoder.output

    encoder_model = Model(
        encoder.input,
        [
            skip112,
            skip56,
            skip28,
            skip14,
            bottleneck
        ],
        name="MobileNetV3Small_Encoder"
    )

    # --------------------------------------------------------
    # ENCODER FORWARD PASS
    # --------------------------------------------------------

    skip112, skip56, skip28, skip14, x = (
        encoder_model(rgb)
    )

    # --------------------------------------------------------
    # BOTTLENECK
    #
    # MobileNet output:
    # 7 x 7 x 576
    # --------------------------------------------------------

    x = conv_block(
        x,
        256,
        "bottleneck"
    )

    # --------------------------------------------------------
    # DECODER 1
    #
    # 7 -> 14
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip14,
        128,
        "decoder14"
    )

    # --------------------------------------------------------
    # DECODER 2
    #
    # 14 -> 28
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip28,
        64,
        "decoder28"
    )

    # --------------------------------------------------------
    # DECODER 3
    #
    # 28 -> 56
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip56,
        32,
        "decoder56"
    )

    # --------------------------------------------------------
    # DECODER 4
    #
    # 56 -> 112
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip112,
        16,
        "decoder112"
    )

    # --------------------------------------------------------
    # 112 -> 224
    #
    # No skip connection here because the encoder
    # starts its useful feature extraction at 112.
    # --------------------------------------------------------

    x = layers.Conv2DTranspose(
        8,
        2,
        strides=2,
        padding="same",
        name="decoder224_up"
    )(x)

    x = conv_block(
        x,
        8,
        "decoder224"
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
        name="BrainCT_Edema_MobileNetV3Small_UNet"
    )

    return model


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("TESTING MOBILENETV3SMALL + U-NET")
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

    x = tf.random.uniform(
        (1, 224, 224, 1)
    )

    y = model(x)

    print("Forward pass OK")
    print("Test input :", x.shape)
    print("Test output:", y.shape)

    print()
    print("=" * 70)
    print("MODEL TEST COMPLETE")
    print("=" * 70)