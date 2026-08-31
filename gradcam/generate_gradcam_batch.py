import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from preprocessing.ct_preprocessor import preprocess_dicom


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = r"models\stroke_mobilenetv2.keras"

PREDICTIONS_CSV = (
    r"evaluation\test_predictions.csv"
)

TEST_CSV = (
    r"dataset\stroke_processed\test.csv"
)

OUTPUT_DIR = (
    r"gradcam\batch_results"
)

IMG_SIZE = 224


CLASS_NAMES = {
    0: "Normal",
    1: "Ischemia",
    2: "Bleeding"
}


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("Loading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# GET MOBILENETV2 BASE MODEL
# ============================================================

base_model = model.layers[1]

print("Base model:", base_model.name)


# ============================================================
# GET GRAD-CAM LAYER
# ============================================================

gradcam_layer = base_model.get_layer(
    "out_relu"
)

print(
    "Grad-CAM layer:",
    gradcam_layer.name
)

print(
    "Grad-CAM output shape:",
    gradcam_layer.output.shape
)


# ============================================================
# CREATE FEATURE MODEL
#
# This avoids the Keras 3 nested-model connection problem.
# ============================================================

feature_model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=gradcam_layer.output
)


# ============================================================
# GET CLASSIFIER HEAD
# ============================================================

gap_layer = model.layers[2]

dense_layer = model.layers[3]

dropout_layer = model.layers[4]

output_layer = model.layers[5]


print("Classifier head loaded.")


# ============================================================
# GRAD-CAM FUNCTION
# ============================================================

def generate_gradcam(
    image,
    target_class
):

    # Add batch dimension
    image_tensor = tf.convert_to_tensor(
        image[np.newaxis, ...],
        dtype=tf.float32
    )


    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    with tf.GradientTape() as tape:

        # MobileNetV2 feature maps
        conv_outputs = feature_model(
            image_tensor,
            training=False
        )

        # Save feature maps for gradient calculation
        tape.watch(conv_outputs)


        # ----------------------------------------------------
        # Classifier head
        # ----------------------------------------------------

        x = gap_layer(
            conv_outputs
        )

        x = dense_layer(
            x
        )

        x = dropout_layer(
            x,
            training=False
        )

        predictions = output_layer(
            x
        )


        # Target class score
        class_score = predictions[
            :,
            target_class
        ]


    # --------------------------------------------------------
    # Calculate gradients
    # --------------------------------------------------------

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )


    if gradients is None:

        raise RuntimeError(
            "Gradients are None. "
            "Grad-CAM could not be calculated."
        )


    # Remove batch dimension
    conv_outputs = conv_outputs[0]

    gradients = gradients[0]


    # --------------------------------------------------------
    # Global average pooling of gradients
    # --------------------------------------------------------

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1)
    )


    # --------------------------------------------------------
    # Weighted feature maps
    # --------------------------------------------------------

    cam = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )


    # --------------------------------------------------------
    # ReLU
    # --------------------------------------------------------

    cam = tf.maximum(
        cam,
        0
    )


    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    max_value = tf.reduce_max(
        cam
    )


    if float(max_value) > 0:

        cam = cam / max_value


    cam = cam.numpy()


    # --------------------------------------------------------
    # Resize 7x7 -> 224x224
    # --------------------------------------------------------

    cam = cv2.resize(
        cam,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR
    )


    return (
        cam,
        predictions.numpy()[0]
    )


# ============================================================
# SAVE GRAD-CAM VISUALIZATION
# ============================================================

def save_visualization(
    image,
    heatmap,
    actual_class,
    predicted_class,
    probabilities,
    output_path
):

    # --------------------------------------------------------
    # Convert normalized image to 0-255
    # --------------------------------------------------------

    original = (
        image * 255
    ).astype(
        np.uint8
    )


    # RGB -> BGR
    original_bgr = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2BGR
    )


    # --------------------------------------------------------
    # Heatmap
    # --------------------------------------------------------

    heatmap_uint8 = (
        heatmap * 255
    ).astype(
        np.uint8
    )


    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )


    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = cv2.addWeighted(
        original_bgr,
        0.60,
        heatmap_color,
        0.40,
        0
    )


    # --------------------------------------------------------
    # Text
    # --------------------------------------------------------

    actual_text = (
        f"Actual: "
        f"{CLASS_NAMES[actual_class]}"
    )

    predicted_text = (
        f"Predicted: "
        f"{CLASS_NAMES[predicted_class]}"
    )

    probability_text = (
        f"Confidence: "
        f"{probabilities[predicted_class] * 100:.2f}%"
    )


    # Actual
    cv2.putText(
        overlay,
        actual_text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    # Predicted
    cv2.putText(
        overlay,
        predicted_text,
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    # Confidence
    cv2.putText(
        overlay,
        probability_text,
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    success = cv2.imwrite(
        output_path,
        overlay
    )


    if not success:

        raise RuntimeError(
            f"Could not save image: {output_path}"
        )


# ============================================================
# LOAD TEST PREDICTIONS
# ============================================================

print()
print("Loading test predictions...")

predictions_df = pd.read_csv(
    PREDICTIONS_CSV
)


print(
    "Prediction rows:",
    len(predictions_df)
)


# ============================================================
# LOAD TEST CSV
#
# test_predictions.csv contains predictions but not image
# paths, so we recover the image paths from test.csv.
# ============================================================

test_df = pd.read_csv(
    TEST_CSV
)


print(
    "Test CSV rows:",
    len(test_df)
)


# ------------------------------------------------------------
# Safety check
# ------------------------------------------------------------

if len(predictions_df) != len(test_df):

    raise ValueError(
        "Number of rows in test_predictions.csv "
        "does not match test.csv."
    )


# Add image paths
predictions_df["image_path"] = (
    test_df["image_path"].values
)


# ============================================================
# SELECT REPRESENTATIVE CASES
# ============================================================

cases = []


# ============================================================
# CORRECT CASES
# ============================================================

correct_cases = [

    (
        0,
        0,
        "normal_correct"
    ),

    (
        1,
        1,
        "ischemia_correct"
    ),

    (
        2,
        2,
        "bleeding_correct"
    )

]


for actual, predicted, name in correct_cases:

    subset = predictions_df[
        (predictions_df["actual"] == actual)
        &
        (predictions_df["predicted"] == predicted)
    ]


    if len(subset) > 0:

        cases.append(
            (
                subset.iloc[0],
                name
            )
        )


# ============================================================
# ERROR CASES
# ============================================================

error_cases = [

    (
        0,
        1,
        "normal_to_ischemia"
    ),

    (
        0,
        2,
        "normal_to_bleeding"
    ),

    (
        1,
        0,
        "ischemia_to_normal"
    ),

    (
        2,
        0,
        "bleeding_to_normal"
    )

]


for actual, predicted, name in error_cases:

    subset = predictions_df[
        (predictions_df["actual"] == actual)
        &
        (predictions_df["predicted"] == predicted)
    ]


    if len(subset) > 0:

        cases.append(
            (
                subset.iloc[0],
                name
            )
        )


# ============================================================
# PRINT CASE COUNT
# ============================================================

print()
print(
    "Selected Grad-CAM cases:",
    len(cases)
)

print()


# ============================================================
# GENERATE GRAD-CAM
# ============================================================

print(
    "=" * 60
)

print(
    "Generating Grad-CAM visualizations..."
)

print(
    "=" * 60
)


for row, case_name in cases:

    image_path = row["image_path"]

    actual_class = int(
        row["actual"]
    )

    predicted_class = int(
        row["predicted"]
    )


    print()
    print(
        "Case:",
        case_name
    )

    print(
        "Image:",
        image_path
    )

    print(
        "Actual:",
        CLASS_NAMES[actual_class]
    )

    print(
        "Predicted:",
        CLASS_NAMES[predicted_class]
    )


    # --------------------------------------------------------
    # Preprocess DICOM
    # --------------------------------------------------------

    image = preprocess_dicom(
        image_path
    )


    # --------------------------------------------------------
    # Generate Grad-CAM
    #
    # IMPORTANT:
    # Use the predicted class as the target class.
    # --------------------------------------------------------

    heatmap, probabilities = (
        generate_gradcam(
            image,
            predicted_class
        )
    )


    # --------------------------------------------------------
    # Output path
    # --------------------------------------------------------

    output_path = os.path.join(
        OUTPUT_DIR,
        case_name + ".png"
    )


    # --------------------------------------------------------
    # Save visualization
    # --------------------------------------------------------

    save_visualization(
        image,
        heatmap,
        actual_class,
        predicted_class,
        probabilities,
        output_path
    )


    print(
        "Saved:",
        output_path
    )


    # --------------------------------------------------------
    # Print probabilities
    # --------------------------------------------------------

    print(
        "Probabilities:"
    )


    for class_id in range(3):

        print(
            f"  "
            f"{CLASS_NAMES[class_id]}: "
            f"{probabilities[class_id] * 100:.2f}%"
        )


# ============================================================
# FINISHED
# ============================================================

print()
print(
    "=" * 60
)

print(
    "Grad-CAM batch generation completed!"
)

print(
    "Output folder:",
    OUTPUT_DIR
)

print(
    "=" * 60
)