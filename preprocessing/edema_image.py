"""Shared JPG/PNG preprocessing for edema training, evaluation, and inference."""
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = (224, 224)


def resolve_path(path):
    return Path(str(path).strip().replace("\\", "/"))


def load_image(image_path):
    image_path = resolve_path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"CT image not found:\n{image_path}")
    with Image.open(image_path) as source:
        image = source.convert("L").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return (np.asarray(image, dtype=np.float32) / 255.0)[..., np.newaxis]
