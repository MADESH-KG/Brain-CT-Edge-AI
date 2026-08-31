import tensorflow as tf
from tensorflow.keras import layers, models


NUM_CLASSES = 3
IMG_SIZE = 224


def build_stroke_model():

    # Pretrained MobileNetV2
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base_model.trainable = False

    # Build model
    inputs = layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = base_model(
        inputs,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs,
        outputs
    )

    return model


if __name__ == "__main__":

    model = build_stroke_model()

    model.summary()

    print()
    print("Model created successfully!")

    print()
    print("Output classes:")
    print("0 = Normal")
    print("1 = Ischemia")
    print("2 = Bleeding")