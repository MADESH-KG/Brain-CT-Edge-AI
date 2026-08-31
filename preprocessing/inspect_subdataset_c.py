import zipfile
import xml.etree.ElementTree as ET
import re
from collections import defaultdict

ZIP_PATH = r"C:\Users\MADESH\Downloads\PHE-SICH-CT-IDS.zip"

print("Opening ZIP...")
z = zipfile.ZipFile(ZIP_PATH)

xml_files = [
    p for p in z.namelist()
    if "SubdatasetC_PNG/annotation/" in p
    and p.endswith(".xml")
]

print("TOTAL XML FILES:", len(xml_files))

positive_slices = 0
negative_slices = 0

patient_stats = defaultdict(lambda: {
    "positive": 0,
    "total": 0
})

for path in xml_files:

    root = ET.fromstring(z.read(path))

    objects = root.findall(".//object")

    # Extract patient number from annotation folder
    match = re.search(r"annotation(\d+)", path)

    if match:
        patient_id = match.group(1)
    else:
        patient_id = "UNKNOWN"

    patient_stats[patient_id]["total"] += 1

    if objects:
        positive_slices += 1
        patient_stats[patient_id]["positive"] += 1
    else:
        negative_slices += 1


print()
print("=" * 50)
print("SUBDATASET C ANALYSIS")
print("=" * 50)

print("Total slices:", len(xml_files))
print("Positive slices:", positive_slices)
print("Negative slices:", negative_slices)

print(
    "Positive percentage:",
    round(positive_slices / len(xml_files) * 100, 2),
    "%"
)

print()
print("Patient groups:", len(patient_stats))

positive_patients = sum(
    1 for x in patient_stats.values()
    if x["positive"] > 0
)

negative_patients = sum(
    1 for x in patient_stats.values()
    if x["positive"] == 0
)

print("Groups with positive slices:", positive_patients)
print("Groups without positive slices:", negative_patients)

print()
print("First 20 patient groups:")
print("-" * 50)

for patient_id, stats in list(patient_stats.items())[:20]:

    print(
        patient_id,
        "total_slices=",
        stats["total"],
        "positive_slices=",
        stats["positive"]
    )

print()
print("Inspection completed.")