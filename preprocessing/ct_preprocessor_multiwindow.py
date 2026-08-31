import cv2
import numpy as np
import pydicom


IMG_SIZE = 224


# ============================================================
# LOAD DICOM AND CONVERT TO HU
# ============================================================

def load_dicom_hu(image_path):

    ds = pydicom.dcmread(image_path)

    image = ds.pixel_array.astype(np.float32)

    slope = float(
        getattr(ds, "RescaleSlope", 1)
    )

    intercept = float(
        getattr(ds, "RescaleIntercept", 0)
    )

    image = image * slope + intercept

    return image


# ============================================================
# APPLY CT WINDOW
# ============================================================

def apply_window(
    image,
    window_center,
    window_width
):

    lower = (
        window_center
        - window_width / 2
    )

    upper = (
        window_center
        + window_width / 2
    )

    image = np.clip(
        image,
        lower,
        upper
    )

    image = (
        image - lower
    ) / (
        upper - lower
    )

    return image


# ============================================================
# MULTI-WINDOW PREPROCESSING
# ============================================================

def preprocess_dicom_multiwindow(
    image_path
):

    image = load_dicom_hu(
        image_path
    )


    # --------------------------------------------------------
    # Channel 1: Brain window
    # Center = 40
    # Width  = 120
    # --------------------------------------------------------

    brain = apply_window(
        image,
        window_center=40,
        window_width=120
    )


    # --------------------------------------------------------
    # Channel 2: Subdural / blood-sensitive window
    # Center = 80
    # Width = 200
    # --------------------------------------------------------

    subdural = apply_window(
        image,
        window_center=80,
        window_width=200
    )


    # --------------------------------------------------------
    # Channel 3: Wider window
    # Center = 40
    # Width = 400
    # --------------------------------------------------------

    wide = apply_window(
        image,
        window_center=40,
        window_width=400
    )


    # --------------------------------------------------------
    # Resize each channel
    # --------------------------------------------------------

    brain = cv2.resize(
        brain,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    subdural = cv2.resize(
        subdural,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    wide = cv2.resize(
        wide,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )


    # --------------------------------------------------------
    # Stack as RGB-like 3-channel input
    # --------------------------------------------------------

    image_3channel = np.stack(
        [
            brain,
            subdural,
            wide
        ],
        axis=-1
    )


    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    image_3channel = (
        image_3channel
        .astype(np.float32)
    )


    return image_3channel


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    test_file = (
        r"dataset\stroke_source"
        r"\Brain_Stroke_CT_Dataset"
        r"\Bleeding\DICOM\10002.dcm"
    )


    image = preprocess_dicom_multiwindow(
        test_file
    )


    print()
    print("Multi-window CT preprocessing test")
    print("-----------------------------------")

    print(
        "Shape:",
        image.shape
    )

    print(
        "Dtype:",
        image.dtype
    )

    print(
        "Minimum:",
        image.min()
    )

    print(
        "Maximum:",
        image.max()
    )


    print()
    print("Channel statistics:")


    for i, name in enumerate(
        [
            "Brain",
            "Subdural",
            "Wide"
        ]
    ):

        channel = image[:, :, i]

        print(
            f"{name}: "
            f"min={channel.min():.4f}, "
            f"max={channel.max():.4f}, "
            f"mean={channel.mean():.4f}, "
            f"std={channel.std():.4f}"
        )


    # --------------------------------------------------------
    # Verify channels are actually different
    # --------------------------------------------------------

    diff_01 = np.max(
        np.abs(
            image[:, :, 0]
            - image[:, :, 1]
        )
    )

    diff_12 = np.max(
        np.abs(
            image[:, :, 1]
            - image[:, :, 2]
        )
    )


    print()
    print(
        "Brain vs Subdural difference:",
        diff_01
    )

    print(
        "Subdural vs Wide difference:",
        diff_12
    )


    # --------------------------------------------------------
    # Assertions
    # --------------------------------------------------------

    assert image.shape == (
        224,
        224,
        3
    )

    assert image.dtype == np.float32

    assert image.min() >= 0

    assert image.max() <= 1

    assert diff_01 > 0

    assert diff_12 > 0


    print()
    print(
        "MULTI-WINDOW PREPROCESSING TEST PASSED!"
    )