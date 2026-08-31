import glob
import pydicom

files = glob.glob(
    r"dataset\stroke_source\Brain_Stroke_CT_Dataset\**\*.dcm",
    recursive=True
)

print("Total DICOM files:", len(files))

failed = []

for i, f in enumerate(files, 1):
    try:
        ds = pydicom.dcmread(f)
        _ = ds.pixel_array

    except Exception as e:
        failed.append((f, str(e)))

    if i % 500 == 0:
        print(f"Checked: {i}/{len(files)}")

print()
print("Failed files:", len(failed))

if failed:
    print()
    print("First 10 failures:")

    for f, error in failed[:10]:
        print()
        print("FILE:", f)
        print("ERROR:", error)

else:
    print("ALL DICOM FILES DECODED SUCCESSFULLY!")