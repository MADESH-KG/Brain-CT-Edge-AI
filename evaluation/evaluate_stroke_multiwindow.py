import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from preprocessing.data_generator_multiwindow import CTMultiWindowGenerator


# ============================================================
# Configuration
# ============================================================

TEST_CSV = r"dataset\stroke_processed\test.csv"

MODEL_PATH = r"models\stroke_multiwindow_mobilenetv2.keras"

BATCH_SIZE = 16

CLASS_NAMES = [
    "Normal",
    "Ischemia",
    "Bleeding"
]

RESULTS_PATH = r"evaluation\test_predictions_multiwindow.csv"


# ============================================================
# Load test dataset
# ============================================================

print("Loading multi-window test dataset...")
print()

test_generator = CTMultiWindowGenerator(
    TEST_CSV,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test batches:", len(test_generator))


# ============================================================
# Load trained multi-window model
# ============================================================

print()
print("Loading multi-window trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")

print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)


# ============================================================
# Generate predictions
# ============================================================

print()
print("Running multi-window predictions...")
print("=" * 60)

y_true = []
y_pred = []


for i in range(len(test_generator)):

    images, labels = test_generator[i]

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(labels)
    y_pred.extend(predicted_classes)

    if (i + 1) % 10 == 0 or i == len(test_generator) - 1:

        print(
            f"Processed batches: "
            f"{i + 1}/{len(test_generator)}"
        )


y_true = np.asarray(y_true)
y_pred = np.asarray(y_pred)


# ============================================================
# Accuracy
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print()
print("=" * 60)
print("MULTI-WINDOW TEST RESULTS")
print("=" * 60)

print()
print(
    f"Test Accuracy: {accuracy:.4f}"
)

print(
    f"Test Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# Classification Report
# ============================================================

print()
print("Classification Report")
print("---------------------")

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print(report)


# ============================================================
# Confusion Matrix
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print()
print("Confusion Matrix")
print("----------------")

print(cm)

print()
print("Rows = Actual")
print("Columns = Predicted")

print()
print("             Normal  Ischemia  Bleeding")

print(
    f"Normal      {cm[0][0]:6d}  "
    f"{cm[0][1]:8d}  "
    f"{cm[0][2]:8d}"
)

print(
    f"Ischemia    {cm[1][0]:6d}  "
    f"{cm[1][1]:8d}  "
    f"{cm[1][2]:8d}"
)

print(
    f"Bleeding    {cm[2][0]:6d}  "
    f"{cm[2][1]:8d}  "
    f"{cm[2][2]:8d}"
)


# ============================================================
# Save Predictions
# ============================================================

os.makedirs(
    "evaluation",
    exist_ok=True
)

results_df = pd.DataFrame({
    "actual": y_true,
    "predicted": y_pred
})

results_df["actual_name"] = results_df[
    "actual"
].map(dict(enumerate(CLASS_NAMES)))

results_df["predicted_name"] = results_df[
    "predicted"
].map(dict(enumerate(CLASS_NAMES)))


results_df.to_csv(
    RESULTS_PATH,
    index=False
)


print()
print("Predictions saved to:")
print(RESULTS_PATH)

print()
print("=" * 60)
print("MULTI-WINDOW EVALUATION COMPLETED!")
print("=" * 60)