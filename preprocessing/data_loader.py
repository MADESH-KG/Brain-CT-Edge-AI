import pandas as pd
import cv2
import numpy as np

IMG_SIZE = 224


def load_image(image_path):
    # Read file using NumPy first.
    # This handles Unicode filenames on Windows better than cv2.imread().
    file_data = np.fromfile(image_path, dtype=np.uint8)

    image = cv2.imdecode(file_data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # BGR -> RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize for MobileNetV3
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Normalize pixel values from 0-255 to 0-1
    image = image.astype(np.float32) / 255.0

    return image


if __name__ == "__main__":

    df = pd.read_csv("dataset/train.csv")

    # Test 100 images
    sample = df.sample(100, random_state=42)

    successful = 0

    for _, row in sample.iterrows():

        image = load_image(row["image_path"])

        if image.shape == (224, 224, 3):
            successful += 1

    print("Images tested:", len(sample))
    print("Successfully processed:", successful)

    if successful == len(sample):
        print("Preprocessing test PASSED!")
    else:
        print("Preprocessing test FAILED!")