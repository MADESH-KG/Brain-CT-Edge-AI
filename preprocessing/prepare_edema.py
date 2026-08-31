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

missing_masks = []
invalid_images = []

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

    # --------------------------------------------------
    # Find corresponding mask
    # --------------------------------------------------

    # Normal filename:
    # 0001_12.jpg -> 0001_12.png
    mask_name = filename[:-4] + ".png"

    mask_pattern = os.path.join(
        MASK_DIR,
        "**",
        mask_name
    )

    masks = glob.glob(
        mask_pattern,
        recursive=True
    )

    # --------------------------------------------------
    # Handle known dataset naming anomaly
    # --------------------------------------------------
    #
    # Patient 0070 has:
    #
    # CT:   0070_00.jpg
    # Mask: 0070_ 00.png
    #
    # There is an extra space after "_".
    #
    # We handle this without modifying the original
    # dataset files.
    # --------------------------------------------------

    if not masks:

        alternative_name = f"{parts[0]}_ {parts[1]}.png"

        alternative_pattern = os.path.join(
            MASK_DIR,
            "**",
            alternative_name
        )

        masks = glob.glob(
            alternative_pattern,
            recursive=True
        )

    # --------------------------------------------------
    # Mask not found
    # --------------------------------------------------

    if not masks:

        missing_masks.append({
            "image": image_path,
            "patient_id": patient_id,
            "slice_id": slice_id
        })

        continue

    mask_path = masks[0]

    # --------------------------------------------------
    # Read mask
    # --------------------------------------------------

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:

        invalid_images.append({
            "image": image_path,
            "mask": mask_path
        })

        continue

    # --------------------------------------------------
    # Determine whether edema exists
    # --------------------------------------------------

    nonzero_pixels = int((mask > 0).sum())

    if nonzero_pixels > 0:
        label = 1
    else:
        label = 0

    # --------------------------------------------------
    # Store record
    # --------------------------------------------------

    records.append({
        "image_path": image_path,
        "mask_path": mask_path,
        "patient_id": patient_id,
        "slice_id": slice_id,
        "edema_pixels": nonzero_pixels,
        "label": label
    })


# --------------------------------------------------
# Create dataframe
# --------------------------------------------------

df = pd.DataFrame(records)

print()
print("Processed images:", len(df))

# --------------------------------------------------
# Validation statistics
# --------------------------------------------------

if len(df) > 0:

    print()
    print("Label distribution:")
    print(df["label"].value_counts().sort_index())

    print()
    print("Label meaning:")
    print("0 = No edema")
    print("1 = Edema present")

    print()
    print("Unique patients:", df["patient_id"].nunique())

    print()
    print("Patients per label:")

    patient_labels = df.groupby("patient_id")["label"].max()

    print(patient_labels.value_counts().sort_index())

# --------------------------------------------------
# Report missing masks
# --------------------------------------------------

print()
print("Missing masks:", len(missing_masks))

if missing_masks:
    print("Missing mask examples:")
    for item in missing_masks[:20]:
        print(item)

# --------------------------------------------------
# Report invalid images/masks
# --------------------------------------------------

print()
print("Invalid image/mask reads:", len(invalid_images))

if invalid_images:
    print("Invalid examples:")
    for item in invalid_images[:20]:
        print(item)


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