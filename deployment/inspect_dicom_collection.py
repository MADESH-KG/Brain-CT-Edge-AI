import os
import sys
from pathlib import Path
from collections import Counter

import pydicom


PROJECT_ROOT = Path(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

DICOM_DIR = (
    PROJECT_ROOT
    / "dataset/stroke_source/Brain_Stroke_CT_Dataset/Bleeding/DICOM"
)


# ============================================================
# FIND FILES
# ============================================================

files = sorted(
    list(DICOM_DIR.rglob("*.dcm"))
    +
    list(DICOM_DIR.rglob("*.dicom"))
)


print("=" * 80)
print("DICOM COLLECTION INSPECTION")
print("=" * 80)

print()
print("Directory:")
print(DICOM_DIR)

print()
print("Total DICOM files:", len(files))


# ============================================================
# STORAGE
# ============================================================

study_values = []
series_values = []
patient_values = []
instance_values = []
slice_location_values = []
position_values = []
modality_values = []
size_values = []


# ============================================================
# READ FILES
# ============================================================

for i, path in enumerate(files):

    try:
        ds = pydicom.dcmread(
            str(path),
            stop_before_pixels=True
        )

    except Exception as exc:

        print(
            f"WARNING: Could not read {path}: {exc}"
        )

        continue

    study = getattr(
        ds,
        "StudyInstanceUID",
        None
    )

    series = getattr(
        ds,
        "SeriesInstanceUID",
        None
    )

    patient = getattr(
        ds,
        "PatientID",
        None
    )

    instance = getattr(
        ds,
        "InstanceNumber",
        None
    )

    slice_location = getattr(
        ds,
        "SliceLocation",
        None
    )

    image_position = getattr(
        ds,
        "ImagePositionPatient",
        None
    )

    modality = getattr(
        ds,
        "Modality",
        None
    )

    rows = getattr(
        ds,
        "Rows",
        None
    )

    columns = getattr(
        ds,
        "Columns",
        None
    )

    study_values.append(
        str(study)
        if study is not None
        else "MISSING"
    )

    series_values.append(
        str(series)
        if series is not None
        else "MISSING"
    )

    patient_values.append(
        str(patient)
        if patient is not None
        else "MISSING"
    )

    instance_values.append(
        str(instance)
        if instance is not None
        else "MISSING"
    )

    slice_location_values.append(
        str(slice_location)
        if slice_location is not None
        else "MISSING"
    )

    position_values.append(
        str(image_position)
        if image_position is not None
        else "MISSING"
    )

    modality_values.append(
        str(modality)
        if modality is not None
        else "MISSING"
    )

    size_values.append(
        f"{rows}x{columns}"
    )

    if (i + 1) % 100 == 0:
        print(
            f"Inspected {i + 1}/{len(files)}"
        )


# ============================================================
# PRINT COUNTS
# ============================================================

print()
print("=" * 80)
print("UNIQUE VALUES")
print("=" * 80)

print()
print(
    "Unique StudyInstanceUID:",
    len(set(study_values))
)

print(
    "Unique SeriesInstanceUID:",
    len(set(series_values))
)

print(
    "Unique PatientID:",
    len(set(patient_values))
)

print(
    "Unique InstanceNumber:",
    len(set(instance_values))
)

print(
    "Unique SliceLocation:",
    len(set(slice_location_values))
)

print(
    "Unique ImagePositionPatient:",
    len(set(position_values))
)

print(
    "Unique Modality:",
    len(set(modality_values))
)

print(
    "Unique image sizes:",
    len(set(size_values))
)


# ============================================================
# MISSING METADATA
# ============================================================

print()
print("=" * 80)
print("MISSING METADATA")
print("=" * 80)

print()
print(
    "Missing StudyInstanceUID:",
    study_values.count("MISSING")
    if study_values
    else 0
)

print(
    "Missing SeriesInstanceUID:",
    series_values.count("MISSING")
    if series_values
    else 0
)

print(
    "Missing PatientID:",
    patient_values.count("MISSING")
    if patient_values
    else 0
)

print(
    "Missing InstanceNumber:",
    instance_values.count("MISSING")
    if instance_values
    else 0
)

print(
    "Missing SliceLocation:",
    slice_location_values.count("MISSING")
    if slice_location_values
    else 0
)

print(
    "Missing ImagePositionPatient:",
    position_values.count("MISSING")
    if position_values
    else 0
)


# ============================================================
# MOST COMMON VALUES
# ============================================================

print()
print("=" * 80)
print("MOST COMMON VALUES")
print("=" * 80)

print()
print("StudyInstanceUID:")

for value, count in Counter(
    study_values
).most_common(10):

    print(
        f"  {count:5d}  {value}"
    )

print()
print("SeriesInstanceUID:")

for value, count in Counter(
    series_values
).most_common(10):

    print(
        f"  {count:5d}  {value}"
    )

print()
print("PatientID:")

for value, count in Counter(
    patient_values
).most_common(10):

    print(
        f"  {count:5d}  {value}"
    )

print()
print("Modality:")

for value, count in Counter(
    modality_values
).most_common(10):

    print(
        f"  {count:5d}  {value}"
    )

print()
print("Image sizes:")

for value, count in Counter(
    size_values
).most_common(10):

    print(
        f"  {count:5d}  {value}"
    )


# ============================================================
# SHOW FIRST 20 FILES
# ============================================================

print()
print("=" * 80)
print("FIRST 20 FILES")
print("=" * 80)

for path in files[:20]:

    try:
        ds = pydicom.dcmread(
            str(path),
            stop_before_pixels=True
        )

        print()
        print(path.name)

        print(
            "  PatientID:",
            getattr(
                ds,
                "PatientID",
                "MISSING"
            )
        )

        print(
            "  StudyUID:",
            getattr(
                ds,
                "StudyInstanceUID",
                "MISSING"
            )
        )

        print(
            "  SeriesUID:",
            getattr(
                ds,
                "SeriesInstanceUID",
                "MISSING"
            )
        )

        print(
            "  InstanceNumber:",
            getattr(
                ds,
                "InstanceNumber",
                "MISSING"
            )
        )

        print(
            "  SliceLocation:",
            getattr(
                ds,
                "SliceLocation",
                "MISSING"
            )
        )

        print(
            "  ImagePositionPatient:",
            getattr(
                ds,
                "ImagePositionPatient",
                "MISSING"
            )
        )

    except Exception as exc:

        print(
            path.name,
            "ERROR:",
            exc
        )


print()
print("=" * 80)
print("INSPECTION COMPLETE")
print("=" * 80)