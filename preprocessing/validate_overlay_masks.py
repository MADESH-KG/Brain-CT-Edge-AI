from PIL import Image
import numpy as np
import glob
import os


ROOT = r"dataset\stroke_source\Brain_Stroke_CT_Dataset\Bleeding"

png_files = glob.glob(
    os.path.join(ROOT, "PNG", "*.png")
)

overlay_files = glob.glob(
    os.path.join(ROOT, "OVERLAY", "*.png")
)

png_map = {
    os.path.basename(p): p
    for p in png_files
}

overlay_map = {
    os.path.basename(p): p
    for p in overlay_files
}


common = sorted(
    set(png_map.keys()) &
    set(overlay_map.keys())
)


print()
print("OVERLAY MASK VALIDATION")
print("=======================")

print("Original PNG files :", len(png_files))
print("Overlay PNG files  :", len(overlay_files))
print("Common files       :", len(common))

print()


test_files = common[:10]

total_changed = 0
total_pixels = 0


for filename in test_files:

    original = np.array(
        Image.open(
            png_map[filename]
        ).convert("RGB")
    )

    overlay = np.array(
        Image.open(
            overlay_map[filename]
        ).convert("RGB")
    )

    difference = np.max(
        np.abs(
            original.astype(np.int16)
            - overlay.astype(np.int16)
        ),
        axis=2
    )

    mask = difference > 10

    changed = np.count_nonzero(mask)

    percentage = (
        changed /
        mask.size *
        100
    )

    total_changed += changed
    total_pixels += mask.size

    ys, xs = np.where(mask)

    print(
        filename,
        "| changed:",
        changed,
        "| percentage:",
        round(percentage, 3),
        "%",
        end=""
    )

    if len(xs) > 0:

        print(
            "| bbox:",
            (
                xs.min(),
                ys.min(),
                xs.max(),
                ys.max()
            )
        )

    else:

        print("| NO MASK")


print()
print("=======================")

print(
    "Overall changed percentage:",
    round(
        total_changed /
        total_pixels *
        100,
        3
    ),
    "%"
)

print()
print("Validation completed.")