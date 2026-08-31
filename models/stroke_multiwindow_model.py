import tensorflow as tf
from tensorflow.keras import layers, models


NUM_CLASSES = 3
IMG_SIZE = 224


def build_stroke_multiwindow_model():

    # --------------------------------------------------
    # Pretrained MobileNetV2
    # --------------------------------------------------

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base_model.trainable = False


    # --------------------------------------------------
    # Input
    # --------------------------------------------------

    inputs = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="ct_multiwindow_input"
    )


    # --------------------------------------------------
    # MobileNetV2 feature extraction
    # --------------------------------------------------

    x = base_model(
        inputs,
        training=False
    )


    # --------------------------------------------------
    # Classification head
    # --------------------------------------------------

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(
        0.4
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="stroke_output"
    )(x)


    # --------------------------------------------------
    # Build model
    # --------------------------------------------------

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="stroke_multiwindow_mobilenetv2"
    )


    return model


# ======================================================
# TEST
# ======================================================

if __name__ == "__main__":

    model = build_stroke_multiwindow_model()

    model.summary()

    print()
    print("Multi-window model created successfully!")

    print()
    print("Input:")
    print(model.input_shape)

    print()
    print("Output:")
    print(model.output_shape)

    print()
    print("Classes:")
    print("0 = Normal")
    print("1 = Ischemia")
    print("2 = Bleeding")