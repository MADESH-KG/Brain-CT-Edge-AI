import pydicom
import cv2
import numpy as np
import glob


IMG_SIZE = 224


def load_dicom(image_path):
    ds = pydicom.dcmread(image_path)

    image = ds.pixel_array.astype(np.float32)

    # Apply Rescale Slope and Intercept when available
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    image = image * slope + intercept

    # Normalize the CT image to 0-255
    image_min = image.min()
    image_max = image.max()

    if image_max > image_min:
        image = (image - image_min) / (image_max - image_min)
    else:
        image = np.zeros_like(image)

    image = (image * 255).astype(np.uint8)

    # Resize
    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Convert grayscale → RGB
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Normalize for neural network
    image = image.astype(np.float32) / 255.0

    return image


if __name__ == "__main__":

    files = glob.glob(
        r"dataset\stroke_source\Brain_Stroke_CT_Dataset\Ischemia\**\*.dcm",
        recursive=True
    )

    print("DICOM files found:", len(files))

    image = load_dicom(files[0])

    print("Test file:", files[0])
    print("Processed image shape:", image.shape)
    print("Minimum pixel value:", image.min())
    print("Maximum pixel value:", image.max())

    if image.shape == (224, 224, 3):
        print("DICOM preprocessing test PASSED!")
    else:
        print("DICOM preprocessing test FAILED!")