import cv2
import numpy as np
import pydicom


IMG_SIZE = 224


def load_dicom(image_path):
    """Load the pixel data from a DICOM file."""
    ds = pydicom.dcmread(image_path)

    image = ds.pixel_array.astype(np.float32)

    # Apply DICOM rescale parameters when available
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    image = image * slope + intercept

    return image


def apply_window(image, window_center=40, window_width=120):
    """Apply CT windowing."""

    lower = window_center - window_width / 2
    upper = window_center + window_width / 2

    image = np.clip(image, lower, upper)

    image = (image - lower) / (upper - lower)

    return image


def preprocess_dicom(image_path):
    """
    Convert a DICOM CT image into
    a 224x224x3 normalized CNN input.
    """

    image = load_dicom(image_path)

    # CT window
    image = apply_window(
        image,
        window_center=40,
        window_width=120
    )

    # Convert 0-1 image to 0-255
    image = (image * 255).astype(np.uint8)

    # Resize
    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Convert grayscale → 3 channels
    image = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2RGB
    )

    # Normalize to 0-1
    image = image.astype(np.float32) / 255.0

    return image


if __name__ == "__main__":

    test_file = (
        r"dataset\stroke_source\Brain_Stroke_CT_Dataset"
        r"\Bleeding\DICOM\10002.dcm"
    )

    image = preprocess_dicom(test_file)

    print("Preprocessing test")
    print("------------------")
    print("Shape:", image.shape)
    print("Dtype:", image.dtype)
    print("Minimum:", image.min())
    print("Maximum:", image.max())

    assert image.shape == (224, 224, 3)
    assert image.dtype == np.float32
    assert image.min() >= 0
    assert image.max() <= 1

    print()
    print("CT preprocessing test PASSED!")