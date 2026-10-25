from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "deployment/demo_outputs/stroke_segmentation_v1/manifest.csv"
MODEL_PATH = ROOT / "models/stroke_segmentation_unet.keras"
LOG_DIR = ROOT / "models/checkpoints/stroke_segmentation"

IMAGE_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 20
SEED = 42

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Allow TensorFlow to allocate GPU memory as needed.
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as exc:
        print("GPU memory configuration:", exc)

if not MANIFEST.exists():
    raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

df = pd.read_csv(MANIFEST)

required = {"image_path", "mask_path", "split", "category"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "val"].copy()

if train_df.empty or val_df.empty:
    raise ValueError("Training or validation split is empty.")

# Validate paths before starting a potentially long training run.
for column in ["image_path", "mask_path"]:
    paths = [ROOT / str(p) for p in df[column]]
    absent = [p for p in paths if not p.is_file()]
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} files missing; first example: {absent[0]}"
        )

# Decode the CT PNG as grayscale and resize it to a consistent size.
def load_pair(image_path, mask_path):
    image_bytes = tf.io.read_file(image_path)
    image = tf.io.decode_png(image_bytes, channels=1)
    image = tf.image.resize(
        image, [IMAGE_SIZE, IMAGE_SIZE], method="bilinear"
    )
    image = tf.cast(image, tf.float32) / 255.0

    mask_bytes = tf.io.read_file(mask_path)
    mask = tf.io.decode_png(mask_bytes, channels=1)
    # Nearest-neighbor resize preserves binary mask values.
    mask = tf.image.resize(
        mask, [IMAGE_SIZE, IMAGE_SIZE], method="nearest"
    )
    mask = tf.cast(mask > 127, tf.float32)

    return image, mask

def make_dataset(frame, training=False):
    image_paths = np.asarray(
        [str(ROOT / p) for p in frame["image_path"]], dtype=str
    )
    mask_paths = np.asarray(
        [str(ROOT / p) for p in frame["mask_path"]], dtype=str
    )

    ds = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))

    if training:
        ds = ds.shuffle(
            min(len(frame), 2048),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    ds = ds.map(load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

# Shuffle validation rows too, so batches contain a mixture of classes.
val_df = val_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df)

@tf.keras.utils.register_keras_serializable(package="StrokeSeg")
def combined_loss(y_true, y_pred):
    # Binary cross-entropy penalizes false positives and false negatives.
    bce = tf.reduce_mean(
        tf.keras.backend.binary_crossentropy(y_true, y_pred)
    )

    # Dice loss gives more importance to sparse foreground regions.
    axes = [1, 2, 3]
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    denominator = (
        tf.reduce_sum(y_true, axis=axes)
        + tf.reduce_sum(y_pred, axis=axes)
    )
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return bce + (1.0 - tf.reduce_mean(dice))

@tf.keras.utils.register_keras_serializable(package="StrokeSeg")
class PositiveDice(tf.keras.metrics.Metric):
    # Dice on images with annotations; empty normal masks are excluded.
    def __init__(self, name="positive_dice", **kwargs):
        super().__init__(name=name, **kwargs)
        self.total_dice = self.add_weight(
            name="total_dice", initializer="zeros"
        )
        self.positive_count = self.add_weight(
            name="positive_count", initializer="zeros"
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        truth = tf.cast(y_true > 0.5, tf.float32)
        prediction = tf.cast(y_pred >= 0.5, tf.float32)

        axes = [1, 2, 3]
        intersection = tf.reduce_sum(truth * prediction, axis=axes)
        true_area = tf.reduce_sum(truth, axis=axes)
        predicted_area = tf.reduce_sum(prediction, axis=axes)

        scores = (
            2.0 * intersection + 1.0
        ) / (true_area + predicted_area + 1.0)

        valid = tf.cast(true_area > 0, tf.float32)
        self.total_dice.assign_add(tf.reduce_sum(scores * valid))
        self.positive_count.assign_add(tf.reduce_sum(valid))

    def result(self):
        return tf.math.divide_no_nan(
            self.total_dice, self.positive_count
        )

    def reset_state(self):
        self.total_dice.assign(0.0)
        self.positive_count.assign(0.0)

def conv_block(x, filters):
    for _ in range(2):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False,
            kernel_initializer="he_normal"
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
    return x

def build_unet():
    inputs = tf.keras.Input((IMAGE_SIZE, IMAGE_SIZE, 1))
    x = inputs
    skips = []

    for filters in [16, 32, 64, 128]:
        x = conv_block(x, filters)
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)

    x = conv_block(x, 256)
    x = tf.keras.layers.Dropout(0.2)(x)

    for filters, skip in zip([128, 64, 32, 16], reversed(skips)):
        x = tf.keras.layers.Conv2DTranspose(
            filters, 2, strides=2, padding="same"
        )(x)
        x = tf.keras.layers.Concatenate()([x, skip])
        x = conv_block(x, filters)

    outputs = tf.keras.layers.Conv2D(
        1, 1, activation="sigmoid", name="lesion_probability"
    )(x)

    return tf.keras.Model(inputs, outputs, name="stroke_lesion_unet")

model = build_unet()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=combined_loss,
    metrics=[
        PositiveDice(),
        tf.keras.metrics.Precision(
            thresholds=0.5, name="pixel_precision"
        ),
        tf.keras.metrics.Recall(
            thresholds=0.5, name="pixel_recall"
        ),
    ],
)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))
print("Input size:", f"{IMAGE_SIZE} x {IMAGE_SIZE} grayscale")
print("Model parameters:", f"{model.count_params():,}")
print("GPU devices:", tf.config.list_physical_devices("GPU"))
print("Saving best model to:", MODEL_PATH)
print("\nStarting training...\n")

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    ),
    tf.keras.callbacks.CSVLogger(
        str(LOG_DIR / "training_history.csv")
    ),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# Checkpoint saves the best val_loss model; save restored best weights too.
model.save(MODEL_PATH)

history_path = LOG_DIR / "training_history.json"
history_path.write_text(
    json.dumps(
        {key: [float(v) for v in values]
         for key, values in history.history.items()},
        indent=2,
    )
)

print("\nTraining completed.")
print("Model:", MODEL_PATH)
print("History:", history_path)
print("CSV log:", LOG_DIR / "training_history.csv")
print("\nThis model learns overlay-derived annotations, not verified "
      "complete lesion boundaries.")
