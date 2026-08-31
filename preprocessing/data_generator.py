import pandas as pd
import numpy as np
from tensorflow.keras.utils import Sequence

from preprocessing.ct_preprocessor import preprocess_dicom


class CTDataGenerator(Sequence):

    def __init__(
        self,
        csv_file,
        batch_size=16,
        shuffle=True
    ):

        self.df = pd.read_csv(csv_file)
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.indices = np.arange(len(self.df))

        self.on_epoch_end()

    def __len__(self):

        return int(
            np.ceil(len(self.df) / self.batch_size)
        )

    def __getitem__(self, index):

        batch_indices = self.indices[
            index * self.batch_size:
            (index + 1) * self.batch_size
        ]

        batch_df = self.df.iloc[batch_indices]

        images = []
        labels = []

        for _, row in batch_df.iterrows():

            image = preprocess_dicom(
                row["image_path"]
            )

            images.append(image)
            labels.append(row["label"])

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

            np.random.shuffle(self.indices)


if __name__ == "__main__":

    train_csv = (
        r"dataset\stroke_processed\train.csv"
    )

    generator = CTDataGenerator(
        train_csv,
        batch_size=8,
        shuffle=True
    )

    images, labels = generator[0]

    print("Data generator test")
    print("-------------------")

    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)

    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    print("Image minimum:", images.min())
    print("Image maximum:", images.max())

    print("Labels:", labels)

    assert images.shape == (8, 224, 224, 3)
    assert labels.shape == (8,)

    print()
    print("Data generator test PASSED!")