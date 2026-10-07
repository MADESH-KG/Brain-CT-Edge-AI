from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "dicom_collection"
    / "dicom_summary.csv"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "dicom_collection"
    / "dicom_analysis_report.txt"
)

df = pd.read_csv(CSV_PATH)

# Convert numeric columns safely
numeric_cols = [
    "affected_area_percent",
    "max_probability",
    "mean_probability",
    "inference_time_ms",
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

successful = df[df["success"] == True].copy()

positive = successful[
    successful["edema_detected"] == True
].copy()

negative = successful[
    successful["edema_detected"] == False
].copy()

total = len(df)
success_count = len(successful)
positive_count = len(positive)
negative_count = len(negative)
failed_count = total - success_count

lines = []

lines.append("=" * 80)
lines.append("BRAIN CT EDGE AI - DICOM COLLECTION ANALYSIS")
lines.append("=" * 80)
lines.append("")

lines.append("DATASET")
lines.append("-" * 80)
lines.append(f"Total DICOM files:       {total}")
lines.append(f"Successful inference:    {success_count}")
lines.append(f"Failed inference:        {failed_count}")
lines.append("")

lines.append("MODEL PREDICTIONS")
lines.append("-" * 80)
lines.append(f"Edema predicted:         {positive_count}")
lines.append(f"No edema predicted:      {negative_count}")

if success_count:
    lines.append(
        f"Predicted-positive rate: "
        f"{positive_count / success_count * 100:.2f}%"
    )

lines.append("")

lines.append("PREDICTED EDEMA AREA")
lines.append("-" * 80)

if len(positive):
    lines.append(
        f"Mean affected area:      "
        f"{positive['affected_area_percent'].mean():.4f}%"
    )
    lines.append(
        f"Median affected area:    "
        f"{positive['affected_area_percent'].median():.4f}%"
    )
    lines.append(
        f"Maximum affected area:   "
        f"{positive['affected_area_percent'].max():.4f}%"
    )

lines.append("")

lines.append("MODEL PROBABILITY")
lines.append("-" * 80)

if len(successful):
    lines.append(
        f"Maximum probability:     "
        f"{successful['max_probability'].max():.6f}"
    )
    lines.append(
        f"Mean max probability:    "
        f"{successful['max_probability'].mean():.6f}"
    )

if len(positive):
    lines.append(
        f"Mean max probability "
        f"(positive):             "
        f"{positive['max_probability'].mean():.6f}"
    )

lines.append("")

lines.append("INFERENCE PERFORMANCE")
lines.append("-" * 80)

if len(successful):
    lines.append(
        f"Mean inference time:     "
        f"{successful['inference_time_ms'].mean():.2f} ms"
    )
    lines.append(
        f"Median inference time:   "
        f"{successful['inference_time_ms'].median():.2f} ms"
    )
    lines.append(
        f"Minimum inference time:  "
        f"{successful['inference_time_ms'].min():.2f} ms"
    )
    lines.append(
        f"Maximum inference time:  "
        f"{successful['inference_time_ms'].max():.2f} ms"
    )

lines.append("")

lines.append("TOP 10 PREDICTED POSITIVE SLICES")
lines.append("-" * 80)

top_positive = positive.sort_values(
    "affected_area_percent",
    ascending=False
).head(10)

for _, row in top_positive.iterrows():
    lines.append(
        f"{row['filename']:15} "
        f"area={row['affected_area_percent']:.4f}% "
        f"max_prob={row['max_probability']:.6f}"
    )

lines.append("")

lines.append("IMPORTANT LIMITATION")
lines.append("-" * 80)
lines.append(
    "These DICOM files do not contain usable Study/Series/Patient/slice "
    "metadata based on the collection inspection."
)
lines.append(
    "Therefore, the 1093 files were processed individually rather than "
    "combined into a 3D CT series."
)
lines.append(
    "The collection does not provide edema segmentation ground truth, so "
    "these predictions are not an accuracy evaluation."
)

lines.append("")
lines.append("=" * 80)

report = "\n".join(lines)

print(report)

REPORT_PATH.write_text(
    report,
    encoding="utf-8"
)

print()
print(f"Report saved to:")
print(REPORT_PATH)