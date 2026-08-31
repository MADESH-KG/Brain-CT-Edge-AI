import os
import sys
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

# --------------------------------------------------
# Project root
# --------------------------------------------------

PROJECT_ROOT = r"D:\Brain_CT_Edge_AI"

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from preprocessing.ct_preprocessor import preprocess_dicom


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_PATH = r"models\stroke_mobilenetv2.keras"
PREDICTIONS_PATH = r"evaluation\test_predictions.csv"

OUTPUT_DIR = r"gradcam\results"

IMG_SIZE = 224

CLASS_NAMES = [
    "Normal",
    "Ischemia",
    "Bleeding"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# Load model
# --------------------------------------------------

print("Loading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# --------------------------------------------------
# Get MobileNetV2 base model
# --------------------------------------------------

base_model = model.layers[1]

print("Base model:", base_model.name)

# Final convolutional feature layer
LAST_CONV_LAYER = "out_relu"

last_conv_layer = base_model.get_layer(
    LAST_CONV_LAYER
)

print(
    "Grad-CAM layer:",
    last_conv_layer.name
)

print(
    "Grad-CAM output shape:",
    last_conv_layer.output.shape
)


# --------------------------------------------------
# Build Grad-CAM model
# --------------------------------------------------

# Model input
model_input = model.input

# Feature extractor output
conv_output = last_conv_layer.output

# Build a model that returns:
# 1. final convolutional feature maps
# 2. final class predictions
#
# The MobileNetV2 base model is nested inside
# the main model, so we explicitly connect
# through the base model.

base_input = base_model.input

base_features_model = tf.keras.Model(
    base_input,
    [
        last_conv_layer.output,
        base_model.output
    ]
)


# --------------------------------------------------
# Grad-CAM function
# --------------------------------------------------

def generate_gradcam(image, class_index):

    # Create gradient model that connects
    # the final convolutional layer to the
    # classifier portion of the original model.

    with tf.GradientTape() as tape:

        # Watch the input
        inputs = tf.cast(
            image,
            tf.float32
        )

        # Forward through base MobileNetV2
        conv_features = base_model(
            inputs,
            training=False
        )

        # The above gives the final 7x7x1280
        # feature tensor.

        # Rebuild classifier manually using
        # the layers after MobileNetV2.

        x = model.layers[2](conv_features)
        x = model.layers[3](x)
        x = model.layers[4](x)

        predictions = model.layers[5](x)

        class_score = predictions[:, class_index]

    # Gradient of class score with respect
    # to the MobileNetV2 output
    gradients = tape.gradient(
        class_score,
        conv_features
    )

    # Global average pooling of gradients
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Weight feature maps using gradients
    conv_features = conv_features[0]

    pooled_gradients = pooled_gradients[0]

    heatmap = tf.reduce_sum(
        conv_features * pooled_gradients,
        axis=-1
    )

    # ReLU
    heatmap = tf.maximum(
        heatmap,
        0
    )

    # Normalize
    max_value = tf.reduce_max(
        heatmap
    )

    if max_value > 0:
        heatmap /= max_value

    return heatmap.numpy(), predictions.numpy()[0]


# --------------------------------------------------
# Select prediction
# --------------------------------------------------

df = pd.read_csv(
    PREDICTIONS_PATH
)

# We need image paths from the original test CSV
test_df = pd.read_csv(
    r"dataset\stroke_processed\test.csv"
)

# Make sure ordering matches evaluation
assert len(df) == len(test_df)

df["image_path"] = test_df["image_path"].values


# --------------------------------------------------
# Find first Normal -> Ischemia error
# --------------------------------------------------

errors = df[
    (df["actual"] == 0) &
    (df["predicted"] == 1)
]

print()
print(
    "Normal -> Ischemia errors:",
    len(errors)
)

if len(errors) == 0:

    print(
        "No Normal -> Ischemia errors found."
    )

    sys.exit(0)


row = errors.iloc[0]

image_path = row["image_path"]

actual_class = int(
    row["actual"]
)

predicted_class = int(
    row["predicted"]
)

print()
print("Selected image:")
print(image_path)

print(
    "Actual:",
    CLASS_NAMES[actual_class]
)

print(
    "Predicted:",
    CLASS_NAMES[predicted_class]
)


# --------------------------------------------------
# Preprocess image
# --------------------------------------------------

image = preprocess_dicom(
    image_path
)

input_tensor = np.expand_dims(
    image,
    axis=0
)


# --------------------------------------------------
# Generate Grad-CAM
# --------------------------------------------------

heatmap, predictions = generate_gradcam(
    input_tensor,
    predicted_class
)

print()
print(
    "Prediction probabilities:"
)

for i, probability in enumerate(
    predictions
):

    print(
        f"{CLASS_NAMES[i]}: "
        f"{probability:.4f}"
    )


# --------------------------------------------------
# Convert heatmap to image
# --------------------------------------------------

heatmap = cv2.resize(
    heatmap,
    (IMG_SIZE, IMG_SIZE)
)

heatmap_uint8 = np.uint8(
    255 * heatmap
)

colored_heatmap = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)


# --------------------------------------------------
# Original image
# --------------------------------------------------

original = np.uint8(
    image * 255
)

original = cv2.cvtColor(
    original,
    cv2.COLOR_RGB2BGR
)


# --------------------------------------------------
# Overlay
# --------------------------------------------------

overlay = cv2.addWeighted(
    original,
    0.6,
    colored_heatmap,
    0.4,
    0
)


# --------------------------------------------------
# Add labels
# --------------------------------------------------

cv2.putText(
    overlay,
    f"Actual: {CLASS_NAMES[actual_class]}",
    (10, 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (255, 255, 255),
    2
)

cv2.putText(
    overlay,
    f"Predicted: {CLASS_NAMES[predicted_class]}",
    (10, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (255, 255, 255),
    2
)


# --------------------------------------------------
# Save
# --------------------------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "normal_to_ischemia_gradcam.png"
)

cv2.imwrite(
    output_path,
    overlay
)

print()
print(
    "Grad-CAM saved to:"
)

print(output_path)

print()
print("Grad-CAM completed!")