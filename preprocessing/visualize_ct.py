import cv2
import matplotlib.pyplot as plt

from ct_preprocessor import preprocess_dicom


TEST_FILE = (
    r"dataset\stroke_source\Brain_Stroke_CT_Dataset"
    r"\Bleeding\DICOM\10002.dcm"
)


image = preprocess_dicom(TEST_FILE)

plt.imshow(image)
plt.title("Preprocessed Brain CT - Bleeding")
plt.axis("off")

plt.savefig(
    "processed_ct_test.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("Saved: processed_ct_test.png")