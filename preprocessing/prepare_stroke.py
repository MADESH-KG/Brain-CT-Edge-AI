import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_ROOT = r"dataset\stroke_source\Brain_Stroke_CT_Dataset"
OUTPUT_DIR = r"dataset\stroke_processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Class mapping
CLASS_MAP = {
    "Normal": 0,
    "Ischemia": 1,
    "Bleeding": 2
}

# --------------------------------------------------
# Collect DICOM files
# --------------------------------------------------

records = []

for class_name, label in CLASS_MAP.items():

    class_dir = os.path.join(DATASET_ROOT, class_name)

    files = glob.glob(
        os.path.join(class_dir, "**", "*.dcm"),
        recursive=True
    )

    print(f"{class_name}: {len(files)} DICOM files")

    for file_path in files:

        records.append({
            "image_path": file_path.replace("\\", "/"),
            "label": label,
            "class_name": class_name
        })

# --------------------------------------------------
# Create dataframe
# --------------------------------------------------

df = pd.DataFrame(records)

print()
print("Total images:", len(df))

print()
print("Class distribution:")
print(df["class_name"].value_counts())

# --------------------------------------------------
# Train / validation / test split
# --------------------------------------------------

# First split:
# 80% training
# 20% temporary

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

# Split temporary:
# 10% validation
# 10% test

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

# --------------------------------------------------
# Save CSV files
# --------------------------------------------------

train_path = os.path.join(OUTPUT_DIR, "train.csv")
val_path = os.path.join(OUTPUT_DIR, "validation.csv")
test_path = os.path.join(OUTPUT_DIR, "test.csv")

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)

# --------------------------------------------------
# Print results
# --------------------------------------------------

print()
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print()
print("Training distribution:")
print(train_df["class_name"].value_counts())

print()
print("Validation distribution:")
print(val_df["class_name"].value_counts())

print()
print("Testing distribution:")
print(test_df["class_name"].value_counts())

print()
print("CSV files created:")
print(train_path)
print(val_path)
print(test_path)