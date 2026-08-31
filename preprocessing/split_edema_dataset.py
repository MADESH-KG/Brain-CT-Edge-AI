import os
import pandas as pd
import numpy as np


# ============================================================
# Configuration
# ============================================================

INPUT_CSV = r"dataset\edema_processed\edema_labels.csv"

OUTPUT_DIR = r"dataset\edema_processed"

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# Load dataset
# ============================================================

print("Loading edema dataset...")

df = pd.read_csv(INPUT_CSV)

print("Total slices:", len(df))
print("Total patients:", df["patient_id"].nunique())


# ============================================================
# Validate dataset
# ============================================================

assert df["patient_id"].notna().all()
assert df["image_path"].notna().all()
assert df["mask_path"].notna().all()

assert df.duplicated(
    ["patient_id", "slice_id"]
).sum() == 0

assert df["image_path"].duplicated().sum() == 0

assert df["mask_path"].duplicated().sum() == 0


# ============================================================
# Get unique patients
# ============================================================

patients = np.array(
    sorted(df["patient_id"].unique())
)

rng = np.random.default_rng(
    RANDOM_SEED
)

rng.shuffle(patients)


# ============================================================
# Calculate split sizes
# ============================================================

total_patients = len(patients)

train_count = int(
    total_patients * TRAIN_RATIO
)

val_count = int(
    total_patients * VAL_RATIO
)

test_count = (
    total_patients
    - train_count
    - val_count
)


# ============================================================
# Split patients
# ============================================================

train_patients = patients[
    :train_count
]

val_patients = patients[
    train_count:
    train_count + val_count
]

test_patients = patients[
    train_count + val_count:
]


# ============================================================
# Create patient sets
# ============================================================

train_set = set(
    train_patients.tolist()
)

val_set = set(
    val_patients.tolist()
)

test_set = set(
    test_patients.tolist()
)


# ============================================================
# Verify no patient overlap
# ============================================================

assert train_set.isdisjoint(val_set)

assert train_set.isdisjoint(test_set)

assert val_set.isdisjoint(test_set)


# ============================================================
# Create slice datasets
# ============================================================

train_df = df[
    df["patient_id"].isin(train_set)
].copy()

val_df = df[
    df["patient_id"].isin(val_set)
].copy()

test_df = df[
    df["patient_id"].isin(test_set)
].copy()


# ============================================================
# Sort data
# ============================================================

train_df = train_df.sort_values(
    ["patient_id", "slice_id"]
)

val_df = val_df.sort_values(
    ["patient_id", "slice_id"]
)

test_df = test_df.sort_values(
    ["patient_id", "slice_id"]
)


# ============================================================
# Save CSV files
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


train_path = os.path.join(
    OUTPUT_DIR,
    "train.csv"
)

val_path = os.path.join(
    OUTPUT_DIR,
    "validation.csv"
)

test_path = os.path.join(
    OUTPUT_DIR,
    "test.csv"
)

train_patient_path = os.path.join(
    OUTPUT_DIR,
    "train_patients.csv"
)

val_patient_path = os.path.join(
    OUTPUT_DIR,
    "validation_patients.csv"
)

test_patient_path = os.path.join(
    OUTPUT_DIR,
    "test_patients.csv"
)


train_df.to_csv(
    train_path,
    index=False
)

val_df.to_csv(
    val_path,
    index=False
)

test_df.to_csv(
    test_path,
    index=False
)

pd.DataFrame({
    "patient_id": train_patients
}).to_csv(
    train_patient_path,
    index=False
)

pd.DataFrame({
    "patient_id": val_patients
}).to_csv(
    val_patient_path,
    index=False
)

pd.DataFrame({
    "patient_id": test_patients
}).to_csv(
    test_patient_path,
    index=False
)


# ============================================================
# Print results
# ============================================================

print()
print("=" * 60)
print("PATIENT-LEVEL EDEMA DATASET SPLIT")
print("=" * 60)

print()

print(
    "Train patients:",
    len(train_patients)
)

print(
    "Validation patients:",
    len(val_patients)
)

print(
    "Test patients:",
    len(test_patients)
)

print()

print(
    "Train slices:",
    len(train_df)
)

print(
    "Validation slices:",
    len(val_df)
)

print(
    "Test slices:",
    len(test_df)
)

print()

print(
    "Train edema-positive slices:",
    int(train_df["label"].sum())
)

print(
    "Validation edema-positive slices:",
    int(val_df["label"].sum())
)

print(
    "Test edema-positive slices:",
    int(test_df["label"].sum())
)

print()

print("Train label distribution:")
print(
    train_df["label"].value_counts().sort_index()
)

print()

print("Validation label distribution:")
print(
    val_df["label"].value_counts().sort_index()
)

print()

print("Test label distribution:")
print(
    test_df["label"].value_counts().sort_index()
)

print()

print("Output files:")
print(train_path)
print(val_path)
print(test_path)
print(train_patient_path)
print(val_patient_path)
print(test_patient_path)

print()
print("=" * 60)
print("EDEMA DATASET SPLIT COMPLETED")
print("=" * 60)