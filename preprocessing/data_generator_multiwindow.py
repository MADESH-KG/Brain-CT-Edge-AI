import pandas as pd
import numpy as np
from tensorflow.keras.utils import Sequence

from preprocessing.ct_preprocessor_multiwindow import (
    preprocess_dicom_multiwindow
)


class CTMultiWindowGenerator(Sequence):

    def __init__(
        self,
        csv_file,
        batch_size=16,
        shuffle=True
    ):

        self.df = pd.read_csv(csv_file)

        self.batch_size = batch_size
        self.shuffle = shuffle

        self.indices = np.arange(
            len(self.df)
        )

        self.on_epoch_end()


    def __len__(self):

        return int(
            np.ceil(
                len(self.df)
                / self.batch_size
            )
        )


    def __getitem__(self, index):

        start = (
            index
            * self.batch_size
        )

        end = min(
            (index + 1)
            * self.batch_size,
            len(self.df)
        )

        batch_indices = self.indices[
            start:end
        ]

        batch_df = self.df.iloc[
            batch_indices
        ]


        images = []
        labels = []


        for _, row in batch_df.iterrows():

            image = preprocess_dicom_multiwindow(
                row["image_path"]
            )

            images.append(image)

            labels.append(
                int(row["label"])
            )


        images = np.asarray(
            images,
            dtype=np.float32
        )

        labels = np.asarray(
            labels,
            dtype=np.int32
        )


        return images, labels


    def on_epoch_end(self):

        if self.shuffle:

            np.random.shuffle(
                self.indices
            )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    train_csv = (
        r"dataset\stroke_processed"
        r"\train.csv"
    )


    generator = CTMultiWindowGenerator(
        train_csv,
        batch_size=4,
        shuffle=False
    )


    images, labels = generator[0]


    print()
    print("Multi-window data generator test")
    print("--------------------------------")

    print(
        "Images shape:",
        images.shape
    )

    print(
        "Labels shape:",
        labels.shape
    )

    print(
        "Image dtype:",
        images.dtype
    )

    print(
        "Image minimum:",
        images.min()
    )

    print(
        "Image maximum:",
        images.max()
    )

    print(
        "Labels:",
        labels.tolist()
    )


    # --------------------------------------------------------
    # Channel statistics
    # --------------------------------------------------------

    print()
    print("Channel statistics:")

    for i, name in enumerate(
        [
            "Brain",
            "Subdural",
            "Wide"
        ]
    ):

        channel = images[:, :, :, i]

        print(
            f"{name}: "
            f"mean={channel.mean():.4f}, "
            f"std={channel.std():.4f}"
        )


    # --------------------------------------------------------
    # Check channels are different
    # --------------------------------------------------------

    diff_01 = np.max(
        np.abs(
            images[:, :, :, 0]
            - images[:, :, :, 1]
        )
    )

    diff_12 = np.max(
        np.abs(
            images[:, :, :, 1]
            - images[:, :, :, 2]
        )
    )


    print()
    print(
        "Brain vs Subdural max difference:",
        diff_01
    )

    print(
        "Subdural vs Wide max difference:",
        diff_12
    )


    # --------------------------------------------------------
    # Assertions
    # --------------------------------------------------------

    assert images.shape == (
        4,
        224,
        224,
        3
    )

    assert labels.shape == (
        4,
    )

    assert images.dtype == np.float32

    assert labels.dtype == np.int32

    assert images.min() >= 0

    assert images.max() <= 1

    assert diff_01 > 0

    assert diff_12 > 0


    print()
    print(
        "MULTI-WINDOW DATA GENERATOR TEST PASSED!"
    )