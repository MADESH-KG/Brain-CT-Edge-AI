import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PREDICTIONS_CSV = r"evaluation\test_predictions.csv"

OUTPUT_IMAGE = r"evaluation\confusion_matrix.png"

CLASS_NAMES = [
    "Normal",
    "Ischemia",
    "Bleeding"
]


# --------------------------------------------------
# Load predictions
# --------------------------------------------------

print("Loading test predictions...")

df = pd.read_csv(PREDICTIONS_CSV)

y_true = df["actual"]
y_pred = df["predicted"]


# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2]
)

print()
print("Confusion Matrix")
print("----------------")
print(cm)


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 6)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

display.plot(
    ax=ax,
    values_format="d"
)

plt.title(
    "Brain CT Stroke Classification\nConfusion Matrix"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()


# --------------------------------------------------
# Save
# --------------------------------------------------

os.makedirs(
    "evaluation",
    exist_ok=True
)

plt.savefig(
    OUTPUT_IMAGE,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print()
print("Confusion matrix saved to:")
print(OUTPUT_IMAGE)


# --------------------------------------------------
# Classification Report
# --------------------------------------------------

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

print()
print("Evaluation visualization completed!")