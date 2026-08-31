import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from preprocessing.data_generator import CTDataGenerator


# --------------------------------------------------
# Configuration
# --------------------------------------------------

TEST_CSV = r"dataset\stroke_processed\test.csv"

MODEL_PATH = r"models\stroke_mobilenetv2.keras"

BATCH_SIZE = 16

CLASS_NAMES = [
    "Normal",
    "Ischemia",
    "Bleeding"
]


# --------------------------------------------------
# Load test dataset
# --------------------------------------------------

print("Loading test dataset...")
print()

test_generator = CTDataGenerator(
    TEST_CSV,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test batches:", len(test_generator))


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

print()
print("Loading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# --------------------------------------------------
# Generate predictions
# --------------------------------------------------

print()
print("Running predictions...")
print("=" * 50)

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


# --------------------------------------------------
# Accuracy
# --------------------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

print()
print("=" * 50)
print("TEST RESULTS")
print("=" * 50)

print()
print(
    f"Test Accuracy: {accuracy:.4f}"
)

print(
    f"Test Accuracy: {accuracy * 100:.2f}%"
)


# --------------------------------------------------
# Classification report
# --------------------------------------------------

print()
print("Classification Report")
print("---------------------")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4
    )
)


# --------------------------------------------------
# Confusion matrix
# --------------------------------------------------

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


# --------------------------------------------------
# Save predictions
# --------------------------------------------------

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

results_path = r"evaluation\test_predictions.csv"

results_df.to_csv(
    results_path,
    index=False
)

print()
print("Predictions saved to:")
print(results_path)

print()
print("=" * 50)
print("Evaluation completed!")
print("=" * 50)