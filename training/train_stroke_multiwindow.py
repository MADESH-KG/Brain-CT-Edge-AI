import os
import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

from preprocessing.data_generator_multiwindow import (
    CTMultiWindowGenerator
)

from models.stroke_multiwindow_model import (
    build_stroke_multiwindow_model
)


# ============================================================
# Configuration
# ============================================================

TRAIN_CSV = r"dataset\stroke_processed\train.csv"

VAL_CSV = r"dataset\stroke_processed\validation.csv"

BATCH_SIZE = 16

EPOCHS = 10

MODEL_DIR = "models"

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "stroke_multiwindow_mobilenetv2.keras"
)


# ============================================================
# Load datasets
# ============================================================

print()
print("Loading multi-window datasets...")
print("=" * 50)


train_generator = CTMultiWindowGenerator(
    TRAIN_CSV,
    batch_size=BATCH_SIZE,
    shuffle=True
)


validation_generator = CTMultiWindowGenerator(
    VAL_CSV,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print(
    "Training batches:",
    len(train_generator)
)

print(
    "Validation batches:",
    len(validation_generator)
)


# ============================================================
# Calculate class weights
# ============================================================

train_df = pd.read_csv(
    TRAIN_CSV
)


classes = np.array(
    sorted(
        train_df["label"].unique()
    )
)


class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["label"]
)


class_weights = {
    int(class_id): float(weight)
    for class_id, weight
    in zip(
        classes,
        class_weights_array
    )
}


print()
print("Class weights:")
print("-" * 30)


for class_id, weight in class_weights.items():

    if class_id == 0:
        name = "Normal"

    elif class_id == 1:
        name = "Ischemia"

    else:
        name = "Bleeding"

    print(
        f"{class_id} ({name}): "
        f"{weight:.4f}"
    )


# ============================================================
# Build model
# ============================================================

print()
print("Building multi-window MobileNetV2...")
print("=" * 50)


model = build_stroke_multiwindow_model()


# ============================================================
# Compile
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


print()
print("Model compiled successfully.")


# ============================================================
# Callbacks
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        MODEL_PATH,

        monitor="val_accuracy",

        save_best_only=True,

        verbose=1
    ),


    tf.keras.callbacks.EarlyStopping(

        monitor="val_accuracy",

        patience=3,

        restore_best_weights=True,

        verbose=1
    ),


    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=2,

        min_lr=1e-7,

        verbose=1
    )
]


# ============================================================
# Train
# ============================================================

print()
print("Starting multi-window training...")
print("=" * 50)


history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=callbacks
)


# ============================================================
# Save final model
# ============================================================

model.save(
    MODEL_PATH
)


print()
print("=" * 50)
print("Multi-window training completed!")
print("=" * 50)

print()
print(
    "Model saved to:"
)

print(
    MODEL_PATH
)