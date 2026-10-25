"""
MobileNetV3Small + U-Net for Brain CT Edema Segmentation.

V3 version:
    - Supports 224 x 224 and 320 x 320 inputs
    - ImageNet-pretrained MobileNetV3Small encoder
    - U-Net decoder
    - Raw edema logits output
    - Dynamic MobileNet skip-connection detection
    - No hard-coded 224x224 decoder dimensions

Input:
    Grayscale CT image
    Pixel values: [0, 1]

Output:
    One-channel raw edema logits.

    Apply sigmoid during inference:
        probability = sigmoid(logits)
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


# ============================================================
# DECODER CONVOLUTION BLOCK
# ============================================================

def conv_block(x, filters, name):
    """
    Two-convolution decoder block.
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

def decoder_block(x, skip, filters, name):
    """
    Upsample x by 2x, concatenate the corresponding
    MobileNet skip connection, then apply two convolutions.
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
# FIND MOBILENET FEATURE
# ============================================================

def find_feature_layer(
    encoder,
    height,
    width,
    channels=None
):
    """
    Find a MobileNet feature layer using its spatial resolution
    and optionally its channel count.

    This avoids depending on internal layer names that can
    change between TensorFlow/Keras versions.
    """

    candidates = []

    for layer in encoder.layers:

        try:
            shape = layer.output.shape

            # Need:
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
            f"with shape ({height}, {width}, {channels})."
        )

    # Use the last matching feature layer.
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
    input_shape=(320, 320, 1),
    weights="imagenet"
):
    """
    Build MobileNetV3Small + U-Net edema segmentation model.

    Parameters
    ----------
    input_shape:
        Input CT shape.

        Examples:
            (224, 224, 1)
            (320, 320, 1)

    weights:
        None or "imagenet".

    Returns
    -------
    tf.keras.Model
    """

    input_height = input_shape[0]
    input_width = input_shape[1]
    input_channels = input_shape[2]

    # --------------------------------------------------------
    # VALIDATE INPUT
    # --------------------------------------------------------

    if input_channels != 1:
        raise ValueError(
            "This model expects a grayscale input with 1 channel."
        )

    if input_height is None or input_width is None:
        raise ValueError(
            "Input height and width must be fixed."
        )

    if input_height != input_width:
        raise ValueError(
            "Only square inputs are supported."
        )

    if input_height % 32 != 0:
        raise ValueError(
            "Input height must be divisible by 32."
        )

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    inputs = layers.Input(
        shape=input_shape,
        name="ct_input"
    )

    # --------------------------------------------------------
    # GRAYSCALE -> RGB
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
    # Generator gives [0, 1].
    #
    # Convert:
    #     [0, 1] -> [-1, 1]
    #
    # Formula:
    #     output = input * 2 - 1
    #
    # MobileNet preprocessing is disabled below so this
    # conversion happens exactly once.
    # --------------------------------------------------------

    rgb = layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_input_scaling"
    )(rgb)

    # --------------------------------------------------------
    # MOBILENETV3SMALL ENCODER
    # --------------------------------------------------------

    encoder = tf.keras.applications.MobileNetV3Small(
        input_shape=(
            input_height,
            input_width,
            3
        ),
        include_top=False,
        weights=weights,
        include_preprocessing=False
    )

    # --------------------------------------------------------
    # FEATURE RESOLUTIONS
    #
    # 224 x 224:
    #
    #   112 x 112 x 16
    #    56 x 56 x 16
    #    28 x 28 x 24
    #    14 x 14 x 48
    #     7 x 7 x 576
    #
    # 320 x 320:
    #
    #   160 x 160 x 16
    #    80 x 80 x 16
    #    40 x 40 x 24
    #    20 x 20 x 48
    #    10 x 10 x 576
    # --------------------------------------------------------

    skip1_height = input_height // 2
    skip1_width = input_width // 2

    skip2_height = input_height // 4
    skip2_width = input_width // 4

    skip3_height = input_height // 8
    skip3_width = input_width // 8

    skip4_height = input_height // 16
    skip4_width = input_width // 16

    # --------------------------------------------------------
    # FIND SKIP CONNECTIONS
    # --------------------------------------------------------

    skip1_layer = find_feature_layer(
        encoder,
        height=skip1_height,
        width=skip1_width,
        channels=16
    )

    skip2_layer = find_feature_layer(
        encoder,
        height=skip2_height,
        width=skip2_width,
        channels=16
    )

    skip3_layer = find_feature_layer(
        encoder,
        height=skip3_height,
        width=skip3_width,
        channels=24
    )

    skip4_layer = find_feature_layer(
        encoder,
        height=skip4_height,
        width=skip4_width,
        channels=48
    )

    # --------------------------------------------------------
    # FINAL ENCODER FEATURE
    #
    # 224 -> 7 x 7 x 576
    # 320 -> 10 x 10 x 576
    # --------------------------------------------------------

    bottleneck_layer = encoder.output

    # --------------------------------------------------------
    # MULTI-OUTPUT ENCODER
    # --------------------------------------------------------

    encoder_model = Model(
        encoder.input,
        [
            skip1_layer.output,
            skip2_layer.output,
            skip3_layer.output,
            skip4_layer.output,
            bottleneck_layer
        ],
        name="MobileNetV3Small_Encoder"
    )

    # --------------------------------------------------------
    # ENCODER FORWARD PASS
    # --------------------------------------------------------

    (
        skip1,
        skip2,
        skip3,
        skip4,
        x
    ) = encoder_model(rgb)

    # --------------------------------------------------------
    # PRINT FEATURE SHAPES
    # --------------------------------------------------------

    print()
    print("MobileNet feature shapes:")

    print("skip1:", skip1.shape)
    print("skip2:", skip2.shape)
    print("skip3:", skip3.shape)
    print("skip4:", skip4.shape)
    print("bottleneck:", x.shape)

    # --------------------------------------------------------
    # BOTTLENECK
    #
    # 320:
    #     10 x 10 x 576
    #
    # -> 10 x 10 x 128
    # --------------------------------------------------------

    x = layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        kernel_initializer="he_normal",
        name="bottleneck_conv1"
    )(x)

    x = layers.ReLU(
        name="bottleneck_relu1"
    )(x)

    x = layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        kernel_initializer="he_normal",
        name="bottleneck_conv2"
    )(x)

    x = layers.ReLU(
        name="bottleneck_relu2"
    )(x)

    # --------------------------------------------------------
    # DECODER 1
    #
    # 320:
    # 10 -> 20
    #
    # Connect skip4
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip4,
        filters=64,
        name="decoder20"
    )

    # --------------------------------------------------------
    # DECODER 2
    #
    # 20 -> 40
    #
    # Connect skip3
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip3,
        filters=48,
        name="decoder40"
    )

    # --------------------------------------------------------
    # DECODER 3
    #
    # 40 -> 80
    #
    # Connect skip2
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip2,
        filters=32,
        name="decoder80"
    )

    # --------------------------------------------------------
    # DECODER 4
    #
    # 80 -> 160
    #
    # Connect skip1
    # --------------------------------------------------------

    x = decoder_block(
        x,
        skip1,
        filters=16,
        name="decoder160"
    )

    # --------------------------------------------------------
    # FINAL UPSAMPLING
    #
    # 160 -> 320
    #
    # No encoder skip connection here.
    # --------------------------------------------------------

    x = layers.Conv2DTranspose(
        8,
        kernel_size=2,
        strides=2,
        padding="same",
        name="decoder320_up"
    )(x)

    x = conv_block(
        x,
        filters=8,
        name="decoder320"
    )

    # --------------------------------------------------------
    # OUTPUT
    #
    # Raw logits.
    #
    # Do NOT use sigmoid here.
    #
    # During training:
    #     BinaryCrossentropy(from_logits=True)
    #
    # During inference:
    #     probability = sigmoid(logits)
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
        name="BrainCT_Edema_MobileNetV3Small_UNet_V3"
    )

    return model


# ============================================================
# STANDALONE MODEL TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("TESTING MOBILE NET V3 SMALL + U-NET V3")
    print("=" * 70)

    # ========================================================
    # TEST 320 x 320 MODEL WITHOUT PRETRAINED WEIGHTS
    # ========================================================

    print()
    print("=" * 70)
    print("BUILDING 320x320 MODEL WITHOUT IMAGENET WEIGHTS")
    print("=" * 70)

    model_320 = build_edema_unet(
        input_shape=(320, 320, 1),
        weights=None
    )

    print()
    print("320x320 MODEL OK")
    print("Model:", model_320.name)
    print("Input:", model_320.input_shape)
    print("Output:", model_320.output_shape)
    print("Parameters:", model_320.count_params())

    # ========================================================
    # 320 FORWARD PASS
    # ========================================================

    print()
    print("RUNNING 320x320 FORWARD PASS...")

    test_input_320 = tf.random.uniform(
        (1, 320, 320, 1),
        minval=0.0,
        maxval=1.0,
        dtype=tf.float32
    )

    test_output_320 = model_320(test_input_320)

    print()
    print("320 FORWARD PASS OK")
    print("Test input :", test_input_320.shape)
    print("Test output:", test_output_320.shape)
    print(
        "Output min :",
        float(tf.reduce_min(test_output_320))
    )
    print(
        "Output max :",
        float(tf.reduce_max(test_output_320))
    )

    # ========================================================
    # TEST 320 x 320 MODEL WITH IMAGENET WEIGHTS
    # ========================================================

    print()
    print("=" * 70)
    print("TESTING 320x320 IMAGENET-PRETRAINED MODEL")
    print("=" * 70)

    pretrained_model_320 = build_edema_unet(
        input_shape=(320, 320, 1),
        weights="imagenet"
    )

    print()
    print("320x320 PRETRAINED MODEL OK")
    print("Model:", pretrained_model_320.name)
    print("Input:", pretrained_model_320.input_shape)
    print("Output:", pretrained_model_320.output_shape)
    print("Parameters:", pretrained_model_320.count_params())

    trainable_parameters = sum(
        w.shape.num_elements()
        for w in pretrained_model_320.trainable_weights
    )

    non_trainable_parameters = sum(
        w.shape.num_elements()
        for w in pretrained_model_320.non_trainable_weights
    )

    print()
    print("Trainable parameters:")
    print(trainable_parameters)

    print()
    print("Non-trainable parameters:")
    print(non_trainable_parameters)

    # ========================================================
    # TEST 224 COMPATIBILITY
    # ========================================================

    print()
    print("=" * 70)
    print("TESTING 224x224 COMPATIBILITY")
    print("=" * 70)

    model_224 = build_edema_unet(
        input_shape=(224, 224, 1),
        weights=None
    )

    print()
    print("224x224 MODEL OK")
    print("Input:", model_224.input_shape)
    print("Output:", model_224.output_shape)
    print("Parameters:", model_224.count_params())

    test_input_224 = tf.random.uniform(
        (1, 224, 224, 1),
        minval=0.0,
        maxval=1.0,
        dtype=tf.float32
    )

    test_output_224 = model_224(test_input_224)

    print()
    print("224 FORWARD PASS OK")
    print("Test input :", test_input_224.shape)
    print("Test output:", test_output_224.shape)

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 70)
    print("MODEL TEST COMPLETE")
    print("=" * 70)