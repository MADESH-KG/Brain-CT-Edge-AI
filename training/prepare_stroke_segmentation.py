from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset/stroke_source/Brain_Stroke_CT_Dataset"
OUTPUT = ROOT / "deployment/demo_outputs/stroke_segmentation_v1"
MASK_DIR = OUTPUT / "masks"
OUTPUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 15
VAL_FRACTION = 0.15
RANDOM_SEED = 42

records = []

for category in ["Normal", "Bleeding", "Ischemia"]:
    image_dir = SOURCE / category / "PNG"
    overlay_dir = SOURCE / category / "OVERLAY"

    images = sorted(image_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No PNG images found: {image_dir}")

    print(f"{category}: processing {len(images)} images")

    for image_path in images:
        image_id = image_path.stem
        mask_path = MASK_DIR / category / f"{image_id}.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)

        original = np.asarray(
            Image.open(image_path).convert("RGB")
        )

        if category == "Normal":
            # Normal images receive an all-black mask.
            mask = np.zeros(original.shape[:2], dtype=np.uint8)
        else:
            overlay_path = overlay_dir / image_path.name
            if not overlay_path.exists():
                raise FileNotFoundError(
                    f"Missing overlay for {category}/{image_id}"
                )

            overlay = np.asarray(
                Image.open(overlay_path).convert("RGB")
            )

            if original.shape != overlay.shape:
                raise ValueError(
                    f"Size mismatch: {category}/{image_id}"
                )

            # Extract changed pixels from the annotated overlay.
            difference = np.abs(
                overlay.astype(np.int16) -
                original.astype(np.int16)
            ).max(axis=2)

            mask = (difference > THRESHOLD).astype(np.uint8) * 255

        Image.fromarray(mask).save(mask_path)

        records.append({
            "image_id": image_id,
            "category": category,
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "mask_path": mask_path.relative_to(ROOT).as_posix(),
            "mask_percent": round(100 * np.mean(mask > 0), 5),
        })

df = pd.DataFrame(records)

# Assign image IDs to splits as groups, avoiding duplicate IDs
# crossing from training into validation.
unique_ids = __import__("numpy").asarray(df["image_id"].unique(), dtype=str).copy()
rng = np.random.default_rng(RANDOM_SEED)
rng.shuffle(unique_ids)

n_val = max(1, round(len(unique_ids) * VAL_FRACTION))
val_ids = set(unique_ids[:n_val])

df["split"] = df["image_id"].apply(
    lambda image_id: "val" if image_id in val_ids else "train"
)

manifest = OUTPUT / "manifest.csv"
df.to_csv(manifest, index=False)

print("\nImages per category and split:")
print(pd.crosstab(df["category"], df["split"], margins=True))

print("\nAnnotation coverage (% of image):")
print(
    df.groupby("category")["mask_percent"]
      .describe(percentiles=[0.5, 0.9, 0.99])
      .round(3)
      .to_string()
)

print("\nImages:", len(df))
print("Training:", int((df["split"] == "train").sum()))
print("Validation:", int((df["split"] == "val").sum()))
print("Manifest:", manifest.relative_to(ROOT))
print("Masks:", MASK_DIR.relative_to(ROOT))
print("\nExternal_Test was not included.")
