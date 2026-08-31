import cv2

image = cv2.imread("test.jpg")

if image is None:
    print("Image not found!")
else:
    print("Image loaded successfully")
    print("Original size:", image.shape)

    resized = cv2.resize(image, (224, 224))

    print("Resized size:", resized.shape)

    cv2.imwrite("processed.jpg", resized)

    print("Processed image saved successfully!")