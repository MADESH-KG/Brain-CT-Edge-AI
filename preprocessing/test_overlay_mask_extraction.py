from PIL import Image
import numpy as np
import os


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

original_path = (
    r"dataset\stroke_source\Brain_Stroke_CT_Dataset"
    r"\Bleeding\PNG\10002.png"
)

overlay_path = (
    r"dataset\stroke_source\Brain_Stroke_CT_Dataset"
    r"\Bleeding\OVERLAY\10002.png"
)

output_dir = (
    r"dataset\stroke_processed"
    r"\overlay_mask_test"
)
os.makedirs(output_dir, exist_ok=True)


# ---------------------------------------------------------
# Load images
# ---------------------------------------------------------

original = np.array(
    Image.open(original_path).convert("RGB")
)

overlay = np.array(
    Image.open(overlay_path).convert("RGB")
)


# ---------------------------------------------------------
# Pixel difference
# ---------------------------------------------------------

difference = np.max(
    np.abs(
        original.astype(np.int16)
        - overlay.astype(np.int16)
    ),
    axis=2
)


# ---------------------------------------------------------
# Create binary annotation mask
# ---------------------------------------------------------

mask = (
    difference > 10
).astype(np.uint8) * 255


# ---------------------------------------------------------
# Statistics
# ---------------------------------------------------------

print()
print("STROKE OVERLAY MASK TEST")
print("========================")

print("Original shape:", original.shape)
print("Overlay shape :", overlay.shape)

print()
print("Changed pixels:", np.count_nonzero(mask))
print(
    "Changed percentage:",
    round(
        np.count_nonzero(mask)
        / mask.size
        * 100,
        3
    ),
    "%"
)


# ---------------------------------------------------------
# Bounding box
# ---------------------------------------------------------

ys, xs = np.where(mask > 0)

if len(xs) > 0:

    print()
    print("Bounding box:")
    print("xmin:", xs.min())
    print("ymin:", ys.min())
    print("xmax:", xs.max())
    print("ymax:", ys.max())

else:

    print()
    print("No annotation detected.")


# ---------------------------------------------------------
# Save binary mask
# ---------------------------------------------------------

mask_path = os.path.join(
    output_dir,
    "10002_mask.png"
)

Image.fromarray(mask).save(mask_path)


# ---------------------------------------------------------
# Create visualization
# ---------------------------------------------------------

visualization = original.copy()

# Red pixels where mask exists
visualization[mask > 0] = [255, 0, 0]

visualization_path = os.path.join(
    output_dir,
    "10002_mask_overlay.png"
)

Image.fromarray(visualization).save(
    visualization_path
)


print()
print("Saved mask:")
print(mask_path)

print()
print("Saved visualization:")
print(visualization_path)