"""
MobileNetV3Small + U-Net for Brain CT Edema Segmentation.

Input:
    224 x 224 grayscale CT image
    Pixel values: [0, 1]

Output:
    224 x 224 binary edema probability mask
    Pixel values: [0, 1]

Architecture:
    Grayscale CT
        ↓
    Grayscale → RGB
        ↓
    [0,1] → [-1,1]
        ↓
    ImageNet-pretrained MobileNetV3Small encoder
        ↓
    U-Net decoder
        ↓
    224 x 224 edema probability mask
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


# ============================================================
# DECODER CONVOLUTION BLOCK
# ============================================================

def conv_block(x, filters, name):
    """
    Two-convolution decoder block.

    Parameters
    ----------
    x:
        Input tensor.

    filters:
        Number of convolution filters.

    name:
        Prefix used for layer names.

    Returns
    -------
    Tensor
    """

    x = layers.Conv2D(
        filters,
        kernel_size=3,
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
        kernel_size=3,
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

def decoder_block(
    x,
    skip,
    filters,
    name
):
    """
    U-Net decoder block.

    Upsamples x by 2x, concatenates the corresponding
    MobileNet skip connection, then applies a convolution block.
    """

    x = layers.Conv2DTranspose(
        filters,
        kernel_size=2,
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
# FIND MOBILE NET FEATURE
# ============================================================

def find_feature_layer(
    encoder,
    height,
    width,
    channels=None
):
    """
    Find a MobileNet feature layer by spatial resolution.

    This avoids relying on version-dependent layer names such as
    'activation' or 'activation_18'.

    Parameters
    ----------
    encoder:
        MobileNetV3Small model.

    height:
        Required feature-map height.

    width:
        Required feature-map width.

    channels:
        Optional required number of channels.

    Returns
    -------
    Keras layer
    """

    candidates = []

    for layer in encoder.layers:

        try:

            shape = layer.output.shape

            # Need a 4-D feature map:
            # (batch, height, width, channels)

            if len(shape) != 4:
                continue

            layer_height = shape[1]
            layer_width = shape[2]
            layer_channels = shape[3]

            if layer_height != height:
                continue

            if layer_width != width:
                continue

            if (
                channels is not None
                and layer_channels != channels
            ):
                continue

            candidates.append(layer)

        except Exception:
            continue

    if not candidates:

        raise ValueError(
            "Could not find MobileNet feature layer "
            f"with shape "
            f"({height}, {width}, {channels})."
        )

    # Select the last matching feature layer.
    selected_layer = candidates[-1]

    print(
        "Selected MobileNet feature:",
        selected_layer.name,
        "->",
        selected_layer.output.shape
    )

    return selected_layer


# ============================================================
# BUILD MODEL
# ============================================================

def build_edema_unet(
    input_shape=(224, 224, 1),
    weights=None
):
    """
    Build MobileNetV3Small + U-Net edema segmentation model.

    Parameters
    ----------
    input_shape:
        Input CT shape.

    weights:
        None or "imagenet".

    Returns
    -------
    tf.keras.Model
    """

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    inputs = layers.Input(
        shape=input_shape,
        name="ct_input"
    )

    # --------------------------------------------------------
    # GRAYSCALE → RGB
    #
    # MobileNetV3Small expects 3 channels.
    #
    # The CT image is grayscale, so duplicate the same channel
    # three times.
    #
    # Input:
    #     [0,1]
    #
    # Output:
    #     [0,1]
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
    # MOBILENET INPUT SCALING
    #
    # The generator produces CT values in [0,1].
    #
    # Convert:
    #
    #     [0,1] → [-1,1]
    #
    # Formula:
    #
    #     output = input * 2 - 1
    #
    # IMPORTANT:
    #
    # include_preprocessing=False is used below so that
    # MobileNet does NOT perform this conversion again.
    # --------------------------------------------------------

    rgb = layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_input_scaling"
    )(rgb)

    # --------------------------------------------------------
    # MOBILENETV3SMALL ENCODER
    # --------------------------------------------------------
    #
    # IMPORTANT:
    #
    # include_preprocessing=False
    #
    # This prevents MobileNet from applying another
    # x / 127.5 - 1 preprocessing operation.
    #
    # Therefore the preprocessing happens exactly once.
    # --------------------------------------------------------

    encoder = tf.keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=weights,
        include_preprocessing=False
    )

    # --------------------------------------------------------
    # FIND SKIP CONNECTIONS
    #
    # Desired feature resolutions:
    #
    # 112 x 112
    # 56  x 56
    # 28  x 28
    # 14  x 14
    # 7   x 7
    #
    # We find the layers dynamically because Keras versions
    # can change internal MobileNet layer names.
    # --------------------------------------------------------

    # Select the 112x112x16 feature dynamically.
    # MobileNetV3 may rename this internal layer when
    # another encoder instance is created.
    skip112_layer = find_feature_layer(
        encoder,
        height=112,
        width=112,
        channels=16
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

    # --------------------------------------------------------
    # FINAL ENCODER FEATURE
    #
    # Expected:
    #
    #     7 x 7 x 576
    # --------------------------------------------------------

    bottleneck_layer = encoder.output

    # --------------------------------------------------------
    # MULTI-OUTPUT ENCODER
    # --------------------------------------------------------

    encoder_model = Model(
        encoder.input,
        [
            skip112_layer.output,
            skip56_layer.output,
            skip28_layer.output,
            skip14_layer.output,
            bottleneck_layer
        ],
        name="MobileNetV3Small_Encoder"
    )

    # --------------------------------------------------------
    # ENCODER FORWARD PASS
    # --------------------------------------------------------

    (
        skip112,
        skip56,
        skip28,
        skip14,
        x
    ) = encoder_model(rgb)

    # --------------------------------------------------------
    # PRINT FEATURE SHAPES
    # --------------------------------------------------------

    print()
    print("MobileNet feature shapes:")
    print("skip112:", skip112.shape)
    print("skip56 :", skip56.shape)
    print("skip28 :", skip28.shape)
    print("skip14 :", skip14.shape)
    print("bottleneck:", x.shape)

    # --------------------------------------------------------
    # BOTTLENECK
    #
    # 7 x 7 x 576
    #        ↓
    # 7 x 7 x 256
    # --------------------------------------------------------

    # --------------------------------------------------------
    # BOTTLENECK
    # --------------------------------------------------------

    x = layers.Conv2D(
        128,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="bottleneck_conv1"
    )(x)

    x = layers.ReLU(
        name="bottleneck_relu1"
    )(x)

    x = layers.Conv2D(
        128,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="bottleneck_conv2"
    )(x)

    x = layers.ReLU(
        name="bottleneck_relu2"
    )(x)

    # --------------------------------------------------------
    # DECODER 1
    # 7 → 14
    # --------------------------------------------------------

    x = layers.Conv2DTranspose(
        64,
        2,
        strides=2,
        padding="same",
        name="decoder14_up"
    )(x)

    x = layers.Concatenate(
        name="decoder14_concat"
    )([x, skip14])

    x = layers.Conv2D(
        64,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder14_conv1"
    )(x)

    x = layers.ReLU(
        name="decoder14_relu1"
    )(x)

    x = layers.Conv2D(
        64,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder14_conv2"
    )(x)

    x = layers.ReLU(
        name="decoder14_relu2"
    )(x)

    # --------------------------------------------------------
    # DECODER 2
    # 14 → 28
    # --------------------------------------------------------

    x = layers.Conv2DTranspose(
        48,
        2,
        strides=2,
        padding="same",
        name="decoder28_up"
    )(x)

    x = layers.Concatenate(
        name="decoder28_concat"
    )([x, skip28])

    x = layers.Conv2D(
        48,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder28_conv1"
    )(x)

    x = layers.ReLU(
        name="decoder28_relu1"
    )(x)

    x = layers.Conv2D(
        48,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder28_conv2"
    )(x)

    x = layers.ReLU(
        name="decoder28_relu2"
    )(x)

    # --------------------------------------------------------
    # DECODER 3
    # 28 → 56
    # --------------------------------------------------------

    x = layers.Conv2DTranspose(
        32,
        2,
        strides=2,
        padding="same",
        name="decoder56_up"
    )(x)

    x = layers.Concatenate(
        name="decoder56_concat"
    )([x, skip56])

    x = layers.Conv2D(
        32,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder56_conv1"
    )(x)

    x = layers.ReLU(
        name="decoder56_relu1"
    )(x)

    x = layers.Conv2D(
        32,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder56_conv2"
    )(x)

    x = layers.ReLU(
        name="decoder56_relu2"
    )(x)

    # --------------------------------------------------------
    # DECODER 4
    # 56 → 112
    # --------------------------------------------------------

    x = layers.Conv2DTranspose(
        16,
        2,
        strides=2,
        padding="same",
        name="decoder112_up"
    )(x)

    x = layers.Concatenate(
        name="decoder112_concat"
    )([x, skip112])

    x = layers.Conv2D(
        16,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder112_conv1"
    )(x)

    x = layers.ReLU(
        name="decoder112_relu1"
    )(x)

    x = layers.Conv2D(
        16,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder112_conv2"
    )(x)

    x = layers.ReLU(
        name="decoder112_relu2"
    )(x)

    # --------------------------------------------------------
    # FINAL UPSAMPLING
    # 112 → 224
    # --------------------------------------------------------

    x = layers.Conv2DTranspose(
        8,
        2,
        strides=2,
        padding="same",
        name="decoder224_up"
    )(x)

    x = layers.Conv2D(
        8,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder224_conv1"
    )(x)

    x = layers.ReLU(
        name="decoder224_relu1"
    )(x)

    x = layers.Conv2D(
        8,
        3,
        padding="same",
        kernel_initializer="he_normal",
        name="decoder224_conv2"
    )(x)

    x = layers.ReLU(
        name="decoder224_relu2"
    )(x)

    # --------------------------------------------------------
    # OUTPUT
    #
    # One channel:
    #
    #     0 = background
    #     1 = edema
    #
    # Sigmoid gives probability [0,1].
    # --------------------------------------------------------

    outputs = layers.Conv2D(
        1,
        kernel_size=1,
        activation=None,
        name="edema_logits"
    )(x)

    # --------------------------------------------------------
    # COMPLETE MODEL
    # --------------------------------------------------------

    model = Model(
        inputs,
        outputs,
        name="BrainCT_Edema_MobileNetV3Small_UNet"
    )

    return model


# ============================================================
# STANDALONE MODEL TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("TESTING MOBILENETV3SMALL + U-NET")
    print("=" * 70)

    # --------------------------------------------------------
    # TEST MODEL WITHOUT PRETRAINED WEIGHTS
    # --------------------------------------------------------

    print()
    print("BUILDING MODEL WITHOUT IMAGENET WEIGHTS...")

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

    # --------------------------------------------------------
    # RANDOM FORWARD PASS
    # --------------------------------------------------------

    print()
    print("RUNNING FORWARD PASS...")

    x = tf.random.uniform(
        (1, 224, 224, 1),
        minval=0.0,
        maxval=1.0,
        dtype=tf.float32
    )

    y = model(x)

    print()
    print("Forward pass OK")
    print("Test input :", x.shape)
    print("Test output:", y.shape)

    print(
        "Output min :",
        float(tf.reduce_min(y))
    )

    print(
        "Output max :",
        float(tf.reduce_max(y))
    )

    # --------------------------------------------------------
    # TEST IMAGENET MODEL
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TESTING IMAGENET-PRETRAINED MODEL")
    print("=" * 70)

    pretrained_model = build_edema_unet(
        input_shape=(224, 224, 1),
        weights="imagenet"
    )

    print()
    print("Pretrained model OK")
    print("Model:", pretrained_model.name)
    print("Input:", pretrained_model.input_shape)
    print("Output:", pretrained_model.output_shape)
    print("Parameters:", pretrained_model.count_params())

    # --------------------------------------------------------
    # TRAINABLE PARAMETER CHECK
    # --------------------------------------------------------

    trainable_parameters = sum(
        w.shape.num_elements()
        for w in pretrained_model.trainable_weights
    )

    non_trainable_parameters = sum(
        w.shape.num_elements()
        for w in pretrained_model.non_trainable_weights
    )

    print()
    print("Trainable parameters:")
    print(trainable_parameters)

    print()
    print("Non-trainable parameters:")
    print(non_trainable_parameters)

    print()
    print("=" * 70)
    print("MODEL TEST COMPLETE")
    print("=" * 70)