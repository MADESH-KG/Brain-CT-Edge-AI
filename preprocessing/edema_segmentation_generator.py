"""
Data generator for brain CT edema segmentation.

Supports:
    - WSL/Linux path conversion
    - Positive/negative balancing
    - Positive sample oversampling
    - CT image normalization
    - Binary edema masks
    - 224 x 224 grayscale input
"""

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

import tensorflow as tf


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = (224, 224)


# ============================================================
# PATH RESOLUTION
# ============================================================

def resolve_path(path):
    """
    Convert Windows-style CSV paths to Linux/WSL paths.
    """

    path = str(path).strip()

    path = path.replace("\\", "/")

    return Path(path)


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(image_path):
    """
    Load and normalize a CT image.

    Returns:
        (224, 224, 1) float32
        values in [0, 1]
    """

    image_path = resolve_path(image_path)

    if not image_path.exists():

        raise FileNotFoundError(
            f"CT image not found:\n{image_path}"
        )

    image = Image.open(
        image_path
    ).convert("L")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image = np.asarray(
        image,
        dtype=np.float32
    )

    image /= 255.0

    image = image[..., np.newaxis]

    return image


# ============================================================
# LOAD MASK
# ============================================================

def load_mask(mask_path):
    """
    Load binary edema mask.

    Returns:
        (224, 224, 1) float32
        values exactly 0 or 1
    """

    mask_path = resolve_path(mask_path)

    if not mask_path.exists():

        raise FileNotFoundError(
            f"Edema mask not found:\n{mask_path}"
        )

    mask = Image.open(
        mask_path
    ).convert("L")

    mask = mask.resize(
        IMAGE_SIZE,
        Image.Resampling.NEAREST
    )

    mask = np.asarray(
        mask,
        dtype=np.float32
    )

    mask = (
        mask > 0
    ).astype(np.float32)

    mask = mask[..., np.newaxis]

    return mask


# ============================================================
# GENERATOR
# ============================================================

class EdemaSegmentationGenerator(
    tf.keras.utils.Sequence
):
    """
    Keras Sequence for edema segmentation.

    Parameters
    ----------
    csv_path:
        CSV containing image_path, mask_path and label.

    batch_size:
        Number of images per batch.

    shuffle:
        Shuffle samples at the end of every epoch.

    oversample_positive:
        Balance positive and negative samples.

    positive_ratio:
        Desired fraction of positive samples.
    """

    def __init__(
        self,
        csv_path,
        batch_size=4,
        shuffle=True,
        oversample_positive=False,
        positive_ratio=0.5,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.csv_path = Path(
            csv_path
        )

        self.batch_size = int(
            batch_size
        )

        self.shuffle = bool(
            shuffle
        )

        self.oversample_positive = bool(
            oversample_positive
        )

        self.positive_ratio = float(
            positive_ratio
        )

        if not (
            0.0
            <
            self.positive_ratio
            <=
            1.0
        ):

            raise ValueError(
                "positive_ratio must be between "
                "0 and 1."
            )

        # ----------------------------------------------------
        # CSV check
        # ----------------------------------------------------

        if not self.csv_path.exists():

            raise FileNotFoundError(
                f"CSV file not found:\n"
                f"{self.csv_path}"
            )

        # ----------------------------------------------------
        # Load CSV
        # ----------------------------------------------------

        self.df = pd.read_csv(
            self.csv_path
        ).reset_index(
            drop=True
        )

        required_columns = {
            "image_path",
            "mask_path",
            "label"
        }

        missing_columns = (
            required_columns
            -
            set(self.df.columns)
        )

        if missing_columns:

            raise ValueError(
                "Missing CSV columns: "
                +
                str(
                    sorted(
                        missing_columns
                    )
                )
            )

        # ----------------------------------------------------
        # Positive indices
        # ----------------------------------------------------

        self.positive_indices = np.where(
            self.df["label"].to_numpy()
            ==
            1
        )[0].astype(
            np.int64
        )

        # ----------------------------------------------------
        # Negative indices
        # ----------------------------------------------------

        self.negative_indices = np.where(
            self.df["label"].to_numpy()
            ==
            0
        )[0].astype(
            np.int64
        )

        # ----------------------------------------------------
        # Working indices
        # ----------------------------------------------------

        self.indices = np.array(
            [],
            dtype=np.int64
        )

        self.on_epoch_end()

    # ========================================================
    # NUMBER OF BATCHES
    # ========================================================

    def __len__(self):

        return int(
            np.ceil(
                len(self.indices)
                /
                self.batch_size
            )
        )

    # ========================================================
    # GET BATCH
    # ========================================================

    def __getitem__(
        self,
        index
    ):

        if (
            index < 0
            or
            index >= len(self)
        ):

            raise IndexError(
                f"Batch index {index} "
                f"is out of range."
            )

        start = (
            index
            *
            self.batch_size
        )

        end = min(
            start
            +
            self.batch_size,
            len(self.indices)
        )

        batch_indices = self.indices[
            start:end
        ]

        images = []
        masks = []

        # ----------------------------------------------------
        # Load batch
        # ----------------------------------------------------

        for dataframe_index in batch_indices:

            row = self.df.iloc[
                int(dataframe_index)
            ]

            image = load_image(
                row["image_path"]
            )

            mask = load_mask(
                row["mask_path"]
            )

            images.append(
                image
            )

            masks.append(
                mask
            )

        # ----------------------------------------------------
        # Convert to NumPy arrays
        # ----------------------------------------------------

        images = np.asarray(
            images,
            dtype=np.float32
        )

        masks = np.asarray(
            masks,
            dtype=np.float32
        )

        return (
            images,
            masks
        )

    # ========================================================
    # BUILD BALANCED INDICES
    # ========================================================

    def _build_balanced_indices(self):
        """
        Create approximately balanced positive/negative
        sample indices and INTERLEAVE them.

        Example:

            negative
            positive
            negative
            positive
            ...

        This prevents the first part of an epoch from
        containing only negative samples.
        """

        positive_count = len(
            self.positive_indices
        )

        negative_count = len(
            self.negative_indices
        )

        if positive_count == 0:

            raise ValueError(
                "No positive samples found."
            )

        if negative_count == 0:

            raise ValueError(
                "No negative samples found."
            )

        # ----------------------------------------------------
        # Determine desired counts
        # ----------------------------------------------------

        desired_positive_count = int(
            round(
                negative_count
                *
                self.positive_ratio
                /
                (
                    1.0
                    -
                    self.positive_ratio
                )
            )
        )

        desired_positive_count = max(
            desired_positive_count,
            positive_count
        )

        # ----------------------------------------------------
        # Repeat positive samples
        # ----------------------------------------------------

        repeat_count = int(
            np.ceil(
                desired_positive_count
                /
                positive_count
            )
        )

        positive_indices = np.tile(
            self.positive_indices,
            repeat_count
        )

        positive_indices = (
            positive_indices[
                :desired_positive_count
            ]
        )

        # ----------------------------------------------------
        # Negative samples
        # ----------------------------------------------------

        negative_indices = (
            self.negative_indices.copy()
        )

        # ----------------------------------------------------
        # Shuffle each group
        # ----------------------------------------------------

        if self.shuffle:

            np.random.shuffle(
                positive_indices
            )

            np.random.shuffle(
                negative_indices
            )

        # ----------------------------------------------------
        # INTERLEAVE
        # ----------------------------------------------------

        balanced_indices = []

        max_length = max(
            len(negative_indices),
            len(positive_indices)
        )

        for i in range(
            max_length
        ):

            if i < len(negative_indices):

                balanced_indices.append(
                    negative_indices[i]
                )

            if i < len(positive_indices):

                balanced_indices.append(
                    positive_indices[i]
                )

        return np.asarray(
            balanced_indices,
            dtype=np.int64
        )

    # ========================================================
    # EPOCH END
    # ========================================================

    def on_epoch_end(self):

        # ----------------------------------------------------
        # Normal dataset
        # ----------------------------------------------------

        if not self.oversample_positive:

            self.indices = np.arange(
                len(self.df),
                dtype=np.int64
            )

            if self.shuffle:

                np.random.shuffle(
                    self.indices
                )

        # ----------------------------------------------------
        # Balanced dataset
        # ----------------------------------------------------

        else:

            self.indices = (
                self._build_balanced_indices()
            )


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    CSV_PATH = (
        "dataset/edema_processed/train.csv"
    )

    print("=" * 65)
    print("TESTING EDEMA SEGMENTATION GENERATOR")
    print("=" * 65)

    # --------------------------------------------------------
    # Create generator
    # --------------------------------------------------------

    generator = (
        EdemaSegmentationGenerator(
            CSV_PATH,
            batch_size=4,
            shuffle=False,
            oversample_positive=True,
            positive_ratio=0.5
        )
    )

    print()
    print("CSV:", CSV_PATH)

    print()
    print("Original samples:",
          len(generator.df))

    print(
        "Positive samples:",
        len(
            generator.positive_indices
        )
    )

    print(
        "Negative samples:",
        len(
            generator.negative_indices
        )
    )

    print(
        "Working samples:",
        len(
            generator.indices
        )
    )

    print(
        "Batches:",
        len(generator)
    )

    # --------------------------------------------------------
    # First 20 batches
    # --------------------------------------------------------

    print()
    print(
        "Testing first 20 batches..."
    )

    positive_batches = 0
    positive_samples_seen = 0

    for batch_index in range(
        min(
            20,
            len(generator)
        )
    ):

        images, masks = generator[
            batch_index
        ]

        edema_pixels = float(
            masks.sum()
        )

        positive_images = int(
            np.sum(
                masks.reshape(
                    masks.shape[0],
                    -1
                ).sum(axis=1)
                >
                0
            )
        )

        if edema_pixels > 0:

            positive_batches += 1

        positive_samples_seen += (
            positive_images
        )

        print(
            f"Batch {batch_index:2d} | "
            f"Shape: {images.shape} | "
            f"Positive images: "
            f"{positive_images} | "
            f"Edema pixels: "
            f"{edema_pixels:.0f}"
        )

    print()
    print(
        "Positive batches:",
        positive_batches
    )

    print(
        "Positive images seen:",
        positive_samples_seen
    )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    if positive_batches > 0:

        print()
        print(
            "SUCCESS: Positive edema masks "
            "are reaching the batches."
        )

    else:

        print()
        print(
            "ERROR: Positive masks are "
            "still not reaching batches."
        )

    print()
    print("=" * 65)
    print("GENERATOR TEST COMPLETE")
    print("=" * 65)