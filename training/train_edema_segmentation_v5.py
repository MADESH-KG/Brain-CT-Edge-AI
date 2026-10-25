"""
Brain CT Edema Segmentation - V5
MobileNetV3Small + U-Net

V5 strategy:
- 224x224 input
- MobileNetV3Small encoder
- U-Net decoder
- Raw logits output
- Positive oversampling
- Dice + weighted BCE
- Lower positive weighting than V4
- Best model selected using POSITIVE validation Dice
"""

from pathlib import Path
import json
import time

import numpy as np
import tensorflow as tf

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator,
)

from models.edema_unet import build_edema_unet


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 8

EPOCHS = 25

# Slightly higher than V4 to allow useful adaptation
LEARNING_RATE = 2e-5

# V4 used 5.0.
# V5 reduces this because V4 became too false-positive prone.
POSITIVE_WEIGHT = 3.0

# Keep positive oversampling
POSITIVE_RATIO = 0.5

THRESHOLD = 0.50

SMOOTH = 1e-6

EARLY_STOPPING_PATIENCE = 7

LR_REDUCTION_PATIENCE = 3
LR_REDUCTION_FACTOR = 0.5
MIN_LEARNING_RATE = 1e-7


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "edema_processed"
    / "train.csv"
)

VAL_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "edema_processed"
    / "validation.csv"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "edema_mobilenetv3_v5"
)

BEST_MODEL = CHECKPOINT_DIR / "best_model.keras"

FINAL_MODEL = (
    PROJECT_ROOT
    / "models"
    / "edema_mobilenetv3_v5_final.keras"
)

HISTORY_FILE = (
    CHECKPOINT_DIR
    / "training_history.json"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# GPU SETUP
# ============================================================

gpus = tf.config.list_physical_devices("GPU")

print("=" * 70)
print("GPU INFORMATION")
print("=" * 70)

if gpus:
    print(f"GPUs detected: {len(gpus)}")

    for gpu in gpus:
        print(gpu)

    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )
    except Exception as e:
        print(f"GPU memory-growth setup warning: {e}")

else:
    print("WARNING: No GPU detected.")


# ============================================================
# METRICS
# ============================================================

def dice_coefficient(y_true, y_pred):
    """
    Soft Dice coefficient.

    y_pred is raw logits, therefore sigmoid is applied here.
    """

    y_true = tf.cast(y_true, tf.float32)

    y_prob = tf.nn.sigmoid(y_pred)

    y_true = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
    y_prob = tf.reshape(y_prob, [tf.shape(y_prob)[0], -1])

    intersection = tf.reduce_sum(
        y_true * y_prob,
        axis=1
    )

    denominator = (
        tf.reduce_sum(y_true, axis=1)
        +
        tf.reduce_sum(y_prob, axis=1)
    )

    dice = (
        (2.0 * intersection + SMOOTH)
        /
        (denominator + SMOOTH)
    )

    return tf.reduce_mean(dice)


def iou_score(y_true, y_pred):
    """
    Soft IoU metric.
    """

    y_true = tf.cast(y_true, tf.float32)

    y_prob = tf.nn.sigmoid(y_pred)

    y_true = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
    y_prob = tf.reshape(y_prob, [tf.shape(y_prob)[0], -1])

    intersection = tf.reduce_sum(
        y_true * y_prob,
        axis=1
    )

    union = (
        tf.reduce_sum(y_true, axis=1)
        +
        tf.reduce_sum(y_prob, axis=1)
        -
        intersection
    )

    iou = (
        (intersection + SMOOTH)
        /
        (union + SMOOTH)
    )

    return tf.reduce_mean(iou)


# ============================================================
# LOSS
# ============================================================

def weighted_bce_dice_loss(
    y_true,
    logits
):
    """
    Weighted BCE with logits + Dice loss.

    Positive pixels receive additional weight.
    """

    y_true = tf.cast(y_true, tf.float32)

    # --------------------------------------------------------
    # Positive weighting
    # --------------------------------------------------------

    weights = (
        1.0
        +
        (POSITIVE_WEIGHT - 1.0)
        * y_true
    )

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true,
        logits=logits
    )

    weighted_bce = (
        tf.reduce_sum(weights * bce, axis=[1, 2, 3])
        /
        (
            tf.reduce_sum(weights, axis=[1, 2, 3])
            + SMOOTH
        )
    )

    # --------------------------------------------------------
    # Dice loss
    # --------------------------------------------------------

    probabilities = tf.nn.sigmoid(logits)

    y_true_flat = tf.reshape(
        y_true,
        [tf.shape(y_true)[0], -1]
    )

    probabilities_flat = tf.reshape(
        probabilities,
        [tf.shape(probabilities)[0], -1]
    )

    intersection = tf.reduce_sum(
        y_true_flat * probabilities_flat,
        axis=1
    )

    denominator = (
        tf.reduce_sum(y_true_flat, axis=1)
        +
        tf.reduce_sum(probabilities_flat, axis=1)
    )

    dice = (
        (2.0 * intersection + SMOOTH)
        /
        (denominator + SMOOTH)
    )

    dice_loss = 1.0 - dice

    # --------------------------------------------------------
    # Total loss
    # --------------------------------------------------------

    total_loss = (
        weighted_bce
        +
        dice_loss
    )

    return tf.reduce_mean(total_loss)


# ============================================================
# BINARY METRICS
# ============================================================

def binary_dice(y_true, probabilities):
    """
    Dice using binary thresholded prediction.
    """

    y_true = (
        np.asarray(y_true) > 0.5
    ).astype(np.uint8)

    prediction = (
        np.asarray(probabilities) >= THRESHOLD
    ).astype(np.uint8)

    intersection = np.sum(
        y_true * prediction
    )

    denominator = (
        np.sum(y_true)
        +
        np.sum(prediction)
    )

    return (
        (2.0 * intersection + SMOOTH)
        /
        (denominator + SMOOTH)
    )


def binary_iou(y_true, probabilities):
    """
    IoU using binary thresholded prediction.
    """

    y_true = (
        np.asarray(y_true) > 0.5
    ).astype(np.uint8)

    prediction = (
        np.asarray(probabilities) >= THRESHOLD
    ).astype(np.uint8)

    intersection = np.sum(
        y_true * prediction
    )

    union = (
        np.sum(y_true)
        +
        np.sum(prediction)
        -
        intersection
    )

    return (
        (intersection + SMOOTH)
        /
        (union + SMOOTH)
    )


# ============================================================
# VALIDATION EVALUATION
# ============================================================

def evaluate_validation_set(
    model,
    validation_generator
):

    print("\n" + "-" * 70)
    print("Evaluating validation set...")
    print("-" * 70)

    positive_dice_values = []
    positive_iou_values = []

    positive_pred_pixels = []
    positive_true_pixels = []

    positive_with_prediction = 0
    positive_count = 0

    negative_fp_count = 0
    negative_count = 0

    negative_pred_pixels = []
    negative_max_probabilities = []

    for batch_index in range(
        len(validation_generator)
    ):

        images, masks = validation_generator[
            batch_index
        ]

        logits = model.predict(
            images,
            verbose=0
        )

        probabilities = (
            tf.nn.sigmoid(
                logits
            ).numpy()
        )

        for i in range(
            len(images)
        ):

            true_mask = masks[i, :, :, 0]

            probability = probabilities[
                i, :, :, 0
            ]

            prediction = (
                probability >= THRESHOLD
            )

            true_pixels = np.sum(
                true_mask > 0.5
            )

            predicted_pixels = np.sum(
                prediction
            )

            # =================================================
            # Positive sample
            # =================================================

            if true_pixels > 0:

                positive_count += 1

                d = binary_dice(
                    true_mask,
                    probability
                )

                j = binary_iou(
                    true_mask,
                    probability
                )

                positive_dice_values.append(d)
                positive_iou_values.append(j)

                positive_pred_pixels.append(
                    predicted_pixels
                )

                positive_true_pixels.append(
                    true_pixels
                )

                if predicted_pixels > 0:
                    positive_with_prediction += 1

            # =================================================
            # Negative sample
            # =================================================

            else:

                negative_count += 1

                negative_pred_pixels.append(
                    predicted_pixels
                )

                negative_max_probabilities.append(
                    np.max(probability)
                )

                if predicted_pixels > 0:
                    negative_fp_count += 1

    positive_dice = (
        float(np.mean(positive_dice_values))
        if positive_dice_values
        else 0.0
    )

    positive_iou = (
        float(np.mean(positive_iou_values))
        if positive_iou_values
        else 0.0
    )

    mean_positive_pred = (
        float(np.mean(positive_pred_pixels))
        if positive_pred_pixels
        else 0.0
    )

    mean_positive_true = (
        float(np.mean(positive_true_pixels))
        if positive_true_pixels
        else 0.0
    )

    positive_detection_rate = (
        positive_with_prediction
        /
        max(positive_count, 1)
    )

    negative_fp_rate = (
        negative_fp_count
        /
        max(negative_count, 1)
    )

    max_negative_pixels = (
        int(np.max(negative_pred_pixels))
        if negative_pred_pixels
        else 0
    )

    max_negative_probability = (
        float(
            np.max(
                negative_max_probabilities
            )
        )
        if negative_max_probabilities
        else 0.0
    )

    print(
        f"\nPositive samples: "
        f"{positive_count}"
    )

    print(
        f"Positive Dice: "
        f"{positive_dice:.6f}"
    )

    print(
        f"Positive IoU: "
        f"{positive_iou:.6f}"
    )

    print(
        f"Mean positive predicted pixels: "
        f"{mean_positive_pred:.2f}"
    )

    print(
        f"Mean positive true pixels: "
        f"{mean_positive_true:.2f}"
    )

    print(
        f"Positive images with prediction: "
        f"{positive_with_prediction}/"
        f"{positive_count}"
    )

    print(
        f"Positive detection rate: "
        f"{positive_detection_rate:.4f}"
    )

    print(
        f"Negative false-positive rate: "
        f"{negative_fp_rate:.4f}"
    )

    print(
        f"Negative images with prediction: "
        f"{negative_fp_count}/"
        f"{negative_count}"
    )

    print(
        f"Max negative predicted pixels: "
        f"{max_negative_pixels}"
    )

    print(
        f"Max negative probability: "
        f"{max_negative_probability:.6f}"
    )

    return {
        "positive_dice": positive_dice,
        "positive_iou": positive_iou,
        "mean_positive_predicted_pixels":
            mean_positive_pred,
        "mean_positive_true_pixels":
            mean_positive_true,
        "positive_images_with_prediction":
            positive_with_prediction,
        "positive_count":
            positive_count,
        "positive_detection_rate":
            positive_detection_rate,
        "negative_fp_rate":
            negative_fp_rate,
        "negative_images_with_prediction":
            negative_fp_count,
        "negative_count":
            negative_count,
        "max_negative_predicted_pixels":
            max_negative_pixels,
        "max_negative_probability":
            max_negative_probability,
    }


# ============================================================
# POSITIVE VALIDATION CALLBACK
# ============================================================

class PositiveValidationCallback(
    tf.keras.callbacks.Callback
):

    def __init__(
        self,
        validation_generator
    ):

        super().__init__()

        self.validation_generator = (
            validation_generator
        )

        self.best_dice = -np.inf
        self.best_iou = 0.0
        self.best_epoch = 0
        self.wait = 0

        self.history = []

    def on_epoch_end(
        self,
        epoch,
        logs=None
    ):

        epoch_number = epoch + 1

        print(
            f"\n{'=' * 70}"
        )

        print(
            f"POSITIVE VALIDATION - "
            f"V5 EPOCH {epoch_number}"
        )

        print(
            f"{'=' * 70}"
        )

        results = evaluate_validation_set(
            self.model,
            self.validation_generator
        )

        results["epoch"] = epoch_number

        self.history.append(
            results
        )

        current_dice = (
            results["positive_dice"]
        )

        current_iou = (
            results["positive_iou"]
        )

        if current_dice > self.best_dice:

            self.best_dice = current_dice
            self.best_iou = current_iou
            self.best_epoch = epoch_number
            self.wait = 0

            print(
                "\nNEW BEST POSITIVE DICE!"
            )

            print(
                f"Best Dice: "
                f"{self.best_dice:.6f}"
            )

            print(
                f"Best IoU: "
                f"{self.best_iou:.6f}"
            )

            print(
                "\nSaving best model..."
            )

            self.model.save(
                BEST_MODEL
            )

            print(
                f"Best model saved:\n"
                f"{BEST_MODEL}"
            )

        else:

            self.wait += 1

            print(
                "\nNo positive Dice improvement."
            )

            print(
                f"Patience: "
                f"{self.wait}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

            if self.wait >= (
                EARLY_STOPPING_PATIENCE
            ):

                print(
                    "\n" +
                    "=" * 70
                )

                print(
                    "EARLY STOPPING"
                )

                print(
                    "=" * 70
                )

                print(
                    f"Best positive Dice: "
                    f"{self.best_dice:.6f}"
                )

                print(
                    f"Best epoch: "
                    f"{self.best_epoch}"
                )

                self.model.stop_training = True


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    print("\n")
    print("=" * 70)
    print("BRAIN CT EDEMA SEGMENTATION - V5")
    print("MobileNetV3Small + U-Net")
    print("=" * 70)

    print(
        f"\nImage size: {IMAGE_SIZE}"
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    print(
        f"Epochs: {EPOCHS}"
    )

    print(
        f"Learning rate: {LEARNING_RATE}"
    )

    print(
        f"Positive weight: {POSITIVE_WEIGHT}"
    )

    print(
        f"Positive ratio: {POSITIVE_RATIO}"
    )

    print(
        f"Threshold: {THRESHOLD}"
    )

    # ========================================================
    # DIRECTORIES
    # ========================================================

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # CHECK FILES
    # ========================================================

    print("\nChecking dataset files...")

    if not TRAIN_CSV.exists():
        raise FileNotFoundError(
            f"Training CSV not found:\n{TRAIN_CSV}"
        )

    if not VAL_CSV.exists():
        raise FileNotFoundError(
            f"Validation CSV not found:\n{VAL_CSV}"
        )

    print(
        f"Training CSV: {TRAIN_CSV}"
    )

    print(
        f"Validation CSV: {VAL_CSV}"
    )

    # ========================================================
    # DATA GENERATORS
    # ========================================================

    print("\nCreating training generator...")

    train_generator = (
        EdemaSegmentationGenerator(
            csv_path=str(TRAIN_CSV),
            batch_size=BATCH_SIZE,
            shuffle=True,
            oversample_positive=True,
            positive_ratio=POSITIVE_RATIO
        )
    )

    print(
        f"Training batches: "
        f"{len(train_generator)}"
    )

    print("\nCreating validation generator...")

    validation_generator = (
        EdemaSegmentationGenerator(
            csv_path=str(VAL_CSV),
            batch_size=BATCH_SIZE,
            shuffle=False,
            oversample_positive=False
        )
    )

    print(
        f"Validation batches: "
        f"{len(validation_generator)}"
    )

    # ========================================================
    # SANITY CHECK
    # ========================================================

    print("\nRunning generator sanity check...")

    test_images, test_masks = (
        train_generator[0]
    )

    print(
        f"Image shape: "
        f"{test_images.shape}"
    )

    print(
        f"Mask shape: "
        f"{test_masks.shape}"
    )

    print(
        f"Image dtype: "
        f"{test_images.dtype}"
    )

    print(
        f"Mask dtype: "
        f"{test_masks.dtype}"
    )

    print(
        f"Image range: "
        f"{test_images.min():.4f} - "
        f"{test_images.max():.4f}"
    )

    print(
        f"Mask range: "
        f"{test_masks.min():.4f} - "
        f"{test_masks.max():.4f}"
    )

    if test_images.shape[1:] != (
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        1
    ):
        raise ValueError(
            "Training image shape is incorrect."
        )

    if test_masks.shape[1:] != (
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        1
    ):
        raise ValueError(
            "Training mask shape is incorrect."
        )

    print(
        "\nGenerator sanity check PASSED."
    )

    # ========================================================
    # BUILD MODEL
    # ========================================================

    print("\nBuilding MobileNetV3Small U-Net...")

    model = build_edema_unet(
        input_shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            1
        ),
        weights="imagenet"
    )

    # ========================================================
    # TRAINABLE ENCODER
    # ========================================================

    encoder_layers = 0
    trainable_encoder_layers = 0

    for layer in model.layers:

        if (
            "mobilenet" in
            layer.name.lower()
        ):

            encoder_layers += 1

            if layer.trainable:
                trainable_encoder_layers += 1

    print(
        f"Encoder layers detected: "
        f"{encoder_layers}"
    )

    print(
        f"Trainable encoder layers: "
        f"{trainable_encoder_layers}"
    )

    # ========================================================
    # MODEL SUMMARY
    # ========================================================

    total_params = model.count_params()

    print(
        f"\nTotal model parameters: "
        f"{total_params:,}"
    )

    # ========================================================
    # COMPILE
    # ========================================================

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss=weighted_bce_dice_loss,
        metrics=[
            dice_coefficient,
            iou_score
        ]
    )

    print(
        "\nModel compiled successfully."
    )

    # ========================================================
    # CALLBACKS
    # ========================================================

    positive_callback = (
        PositiveValidationCallback(
            validation_generator
        )
    )

    lr_callback = (
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=LR_REDUCTION_FACTOR,
            patience=LR_REDUCTION_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            verbose=1
        )
    )

    callbacks = [
        positive_callback,
        lr_callback
    ]

    # ========================================================
    # TRAIN
    # ========================================================

    print("\n")
    print("=" * 70)
    print("STARTING V5 TRAINING")
    print("=" * 70)

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # ========================================================
    # TRAINING TIME
    # ========================================================

    training_time = (
        time.time() - start_time
    )

    print("\n")
    print("=" * 70)
    print("TRAINING FINISHED")
    print("=" * 70)

    print(
        f"\nTraining time: "
        f"{training_time / 60:.2f} minutes"
    )

    # ========================================================
    # SAVE FINAL MODEL
    # ========================================================

    print("\n")
    print("=" * 70)
    print("SAVING FINAL MODEL")
    print("=" * 70)

    model.save(
        FINAL_MODEL
    )

    print(
        f"\nFinal model saved:\n"
        f"{FINAL_MODEL}"
    )

    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history_data = {
        key: [
            float(value)
            for value in values
        ]
        for key, values
        in history.history.items()
    }

    history_data[
        "positive_validation"
    ] = positive_callback.history

    history_data[
        "best_positive_dice"
    ] = float(
        positive_callback.best_dice
    )

    history_data[
        "best_positive_iou"
    ] = float(
        positive_callback.best_iou
    )

    history_data[
        "best_epoch"
    ] = int(
        positive_callback.best_epoch
    )

    with open(
        HISTORY_FILE,
        "w"
    ) as f:

        json.dump(
            history_data,
            f,
            indent=2
        )

    print(
        f"Training history saved:\n"
        f"{HISTORY_FILE}"
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n")
    print("=" * 70)
    print("V5 TRAINING SUMMARY")
    print("=" * 70)

    print(
        f"\nBest positive Dice: "
        f"{positive_callback.best_dice:.6f}"
    )

    print(
        f"Best positive IoU: "
        f"{positive_callback.best_iou:.6f}"
    )

    print(
        f"Best epoch: "
        f"{positive_callback.best_epoch}"
    )

    print(
        f"\nBest model:\n"
        f"{BEST_MODEL}"
    )

    print(
        f"\nFinal model:\n"
        f"{FINAL_MODEL}"
    )

    # ========================================================
    # FINAL BEST MODEL EVALUATION
    # ========================================================

    if BEST_MODEL.exists():

        print("\n")
        print("=" * 70)
        print("FINAL BEST-MODEL VALIDATION")
        print("=" * 70)

        print(
            "\nLoading best model..."
        )

        best_model = tf.keras.models.load_model(
            BEST_MODEL,
            custom_objects={
                "weighted_bce_dice_loss":
                    weighted_bce_dice_loss,
                "dice_coefficient":
                    dice_coefficient,
                "iou_score":
                    iou_score
            }
        )

        print(
            "\nBEST MODEL RESULTS"
        )

        evaluate_validation_set(
            best_model,
            validation_generator
        )

    print("\n")
    print("=" * 70)
    print("V5 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()