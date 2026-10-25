from pathlib import Path
import math
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "deployment/demo_outputs/stroke_segmentation_v1/manifest.csv"

SIZE = 256
BATCH = 8
EPOCHS = 25
SEED = 42

for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

df = pd.read_csv(MANIFEST)

def load_pair(image_path, mask_path):
    image = tf.io.decode_png(tf.io.read_file(image_path), channels=1)
    image = tf.image.resize(image, [SIZE, SIZE], method="bilinear")
    image = tf.cast(image, tf.float32) / 255.0

    mask = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)
    mask = tf.image.resize(mask, [SIZE, SIZE], method="nearest")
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
            reshuffle_each_iteration=True,
        )

    return ds.map(
        load_pair, num_parallel_calls=tf.data.AUTOTUNE
    )

def loss_fn(y_true, y_pred):
    bce = tf.reduce_mean(
        tf.keras.backend.binary_crossentropy(y_true, y_pred)
    )
    axes = [1, 2, 3]
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    denominator = (
        tf.reduce_sum(y_true, axis=axes)
        + tf.reduce_sum(y_pred, axis=axes)
    )
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return bce + 1.0 - tf.reduce_mean(dice)

@tf.keras.utils.register_keras_serializable(package="StrokeSeg")
class PositiveDice(tf.keras.metrics.Metric):
    def __init__(self, name="positive_dice", **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name="total", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        truth = tf.cast(y_true > 0.5, tf.float32)
        pred = tf.cast(y_pred >= 0.5, tf.float32)
        axes = [1, 2, 3]
        inter = tf.reduce_sum(truth * pred, axis=axes)
        true_area = tf.reduce_sum(truth, axis=axes)
        pred_area = tf.reduce_sum(pred, axis=axes)
        dice = (2.0 * inter + 1.0) / (true_area + pred_area + 1.0)
        valid = tf.cast(true_area > 0, tf.float32)
        self.total.assign_add(tf.reduce_sum(dice * valid))
        self.count.assign_add(tf.reduce_sum(valid))

    def result(self):
        return tf.math.divide_no_nan(self.total, self.count)

    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)

def conv_block(x, filters):
    for _ in range(2):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False,
            kernel_initializer="he_normal",
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
    return x

def build_unet():
    inputs = tf.keras.Input((SIZE, SIZE, 1))
    x = inputs
    skips = []

    for filters in [16, 32, 64, 128]:
        x = conv_block(x, filters)
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)

    x = conv_block(x, 256)

    for filters, skip in zip([128, 64, 32, 16], reversed(skips)):
        x = tf.keras.layers.Conv2DTranspose(
            filters, 2, strides=2, padding="same"
        )(x)
        x = tf.keras.layers.Concatenate()([x, skip])
        x = conv_block(x, filters)

    outputs = tf.keras.layers.Conv2D(
        1, 1, activation="sigmoid"
    )(x)
    return tf.keras.Model(inputs, outputs)

for category in ["Bleeding", "Ischemia"]:
    print(f"\n{'=' * 20} {category} {'=' * 20}")

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    positive_train = train[train["category"] == category].copy()
    normal_train = train[train["category"] == "Normal"].copy()
    positive_val = val[val["category"] == category].copy()
    normal_val = val[val["category"] == "Normal"].copy()

    if min(len(positive_train), len(positive_val), len(normal_val)) == 0:
        raise ValueError(f"Missing positive or normal data for {category}")

    # Use equal numbers of positive and normal cases during each epoch.
    pos_ds = make_dataset(positive_train, training=True).repeat()
    neg_ds = make_dataset(normal_train, training=True).repeat()

    train_ds = tf.data.Dataset.sample_from_datasets(
        [pos_ds, neg_ds], weights=[0.5, 0.5], seed=SEED
    )
    train_ds = train_ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)
    steps = math.ceil(2 * len(positive_train) / BATCH)

    # Use a balanced, deterministic validation set.
    selected_normals = normal_val.sample(
        n=min(len(positive_val), len(normal_val)),
        random_state=SEED,
    )
    val_frame = pd.concat(
        [positive_val, selected_normals], ignore_index=True
    ).sample(frac=1, random_state=SEED)

    val_ds = make_dataset(val_frame).batch(BATCH).prefetch(
        tf.data.AUTOTUNE
    )

    model_path = ROOT / f"models/stroke_{category.lower()}_segmentation.keras"
    log_dir = ROOT / f"models/checkpoints/stroke_{category.lower()}_segmentation"
    log_dir.mkdir(parents=True, exist_ok=True)

    model = build_unet()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=loss_fn,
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

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(model_path),
            monitor="val_positive_dice",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_positive_dice",
            mode="max",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=2, min_lr=1e-6, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            str(log_dir / "history.csv")
        ),
    ]

    print("Positive training images:", len(positive_train))
    print("Normal training images available:", len(normal_train))
    print("Balanced validation images:", len(val_frame))
    print("Steps per epoch:", steps)
    print("Saving model to:", model_path)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        steps_per_epoch=steps,
        callbacks=callbacks,
    )

    # Save the restored best validation checkpoint.
    model.save(model_path)

    print(f"\nCompleted {category}. Model saved: {model_path}")
    print("Last epoch metrics:", {
        key: round(float(values[-1]), 4)
        for key, values in history.history.items()
    })

print("\nBoth class-specific training runs finished.")
print("External_Test was not used.")
