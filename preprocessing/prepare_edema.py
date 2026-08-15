import os
import cv2
import glob
import pandas as pd

# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = r"dataset\edema_source"

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "PHE-SICH-CT-IDS",
    "SubdatasetB_JPG",
    "set"
)

MASK_DIR = os.path.join(
    BASE_DIR,
    "PHE-SICH-CT-IDS",
    "SubdatasetB_JPG",
    "label"
)

OUTPUT_DIR = r"dataset\edema_processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# Find CT images
# --------------------------------------------------

image_files = glob.glob(
    os.path.join(IMAGE_DIR, "**", "*.jpg"),
    recursive=True
)

print("CT images found:", len(image_files))


# --------------------------------------------------
# Process images
# --------------------------------------------------

records = []

for image_path in image_files:

    filename = os.path.basename(image_path)

    # Example:
    # 0001_12.jpg
    # patient = 0001
    # slice   = 12

    name = os.path.splitext(filename)[0]

    parts = name.split("_")

    if len(parts) != 2:
        continue

    patient_id = parts[0]
    slice_id = parts[1]

    # Find corresponding mask
    mask_pattern = os.path.join(
        MASK_DIR,
        "**",
        f"{filename[:-4]}.png"
    )

    masks = glob.glob(
        mask_pattern,
        recursive=True
    )

    if not masks:
        continue

    mask_path = masks[0]

    # Read mask
    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        continue

    # Determine whether edema exists
    nonzero_pixels = (mask > 0).sum()

    if nonzero_pixels > 0:
        label = 1
    else:
        label = 0

    records.append({
        "image_path": image_path,
        "mask_path": mask_path,
        "patient_id": patient_id,
        "slice_id": slice_id,
        "edema_pixels": int(nonzero_pixels),
        "label": label
    })


# --------------------------------------------------
# Create dataframe
# --------------------------------------------------

df = pd.DataFrame(records)

print()
print("Processed images:", len(df))

if len(df) > 0:

    print()
    print("Label distribution:")
    print(df["label"].value_counts())

    print()
    print("Label meaning:")
    print("0 = No edema")
    print("1 = Edema present")


# --------------------------------------------------
# Save CSV
# --------------------------------------------------

output_csv = os.path.join(
    OUTPUT_DIR,
    "edema_labels.csv"
)

df.to_csv(
    output_csv,
    index=False
)

print()
print("CSV created:")
print(output_csv)