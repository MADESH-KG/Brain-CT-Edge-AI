import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
import numpy as np
import pandas as pd

from preprocessing.edema_segmentation_generator import (
    EdemaSegmentationGenerator
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT
    / "models/checkpoints/edema_mobilenetv3_v2/best_model.keras"
)

VAL_CSV = (
    PROJECT_ROOT
    / "dataset/edema_processed/validation.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "v2_patient_validation_results.csv"
)

THRESHOLD = 0.30
BATCH_SIZE = 8
SMOOTH = 1e-6


# ============================================================
# HEADER
# ============================================================

print("=" * 80)
print("V2 PATIENT-LEVEL VALIDATION")
print("=" * 80)

print()
print("Model:")
print(MODEL_PATH)

print()
print("Validation CSV:")
print(VAL_CSV)

print()
print("Threshold:", THRESHOLD)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 80)
print("LOADING MODEL")
print("=" * 80)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded.")
print("Input :", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

df = pd.read_csv(
    VAL_CSV
)

print()
print("=" * 80)
print("VALIDATION DATA")
print("=" * 80)

print(
    "Rows:",
    len(df)
)

print(
    "Patients:",
    df["patient_id"].nunique()
)

print(
    "Patient IDs:",
    sorted(
        df["patient_id"].astype(str).unique()
    )
)


# ============================================================
# GENERATOR
# ============================================================

generator = EdemaSegmentationGenerator(
    str(VAL_CSV),
    batch_size=BATCH_SIZE,
    shuffle=False,
    oversample_positive=False
)


# ============================================================
# STORAGE
# ============================================================

patient_results = {}


# ============================================================
# RUN VALIDATION
# ============================================================

print()
print("=" * 80)
print("RUNNING VALIDATION")
print("=" * 80)


for batch_index in range(
    len(generator)
):

    x, y = generator[
        batch_index
    ]

    logits = model.predict(
        x,
        verbose=0
    )

    probabilities = tf.nn.sigmoid(
        logits
    ).numpy()

    start_index = (
        batch_index * BATCH_SIZE
    )

    for j in range(
        len(x)
    ):

        dataset_index = (
            start_index + j
        )

        if dataset_index >= len(df):
            continue

        patient_id = str(
            df.iloc[
                dataset_index
            ]["patient_id"]
        )

        label = int(
            df.iloc[
                dataset_index
            ]["label"]
        )

        mask = np.squeeze(
            y[j]
        )

        probability = np.squeeze(
            probabilities[j]
        )

        prediction = (
            probability >= THRESHOLD
        ).astype(
            np.float32
        )

        true_pixels = float(
            np.sum(
                mask > 0.5
            )
        )

        predicted_pixels = float(
            np.sum(
                prediction
            )
        )

        intersection = float(
            np.sum(
                (mask > 0.5)
                *
                prediction
            )
        )

        union = (
            true_pixels
            +
            predicted_pixels
            -
            intersection
        )

        # ----------------------------------------------------
        # Dice
        # ----------------------------------------------------

        if true_pixels > 0:

            dice = (
                2.0 * intersection
                + SMOOTH
            ) / (
                true_pixels
                +
                predicted_pixels
                +
                SMOOTH
            )

            iou = (
                intersection
                + SMOOTH
            ) / (
                union
                + SMOOTH
            )

        else:

            dice = np.nan
            iou = np.nan

        # ----------------------------------------------------
        # Create patient entry
        # ----------------------------------------------------

        if patient_id not in patient_results:

            patient_results[
                patient_id
            ] = {

                "patient_id":
                    patient_id,

                "total_slices":
                    0,

                "positive_slices":
                    0,

                "negative_slices":
                    0,

                "positive_slices_with_mask":
                    0,

                "positive_slices_detected":
                    0,

                "positive_dice_values":
                    [],

                "positive_iou_values":
                    [],

                "negative_fp_slices":
                    0,

                "positive_true_pixels":
                    0.0,

                "positive_predicted_pixels":
                    0.0,

                "max_probability":
                    0.0,
            }

        entry = patient_results[
            patient_id
        ]

        entry[
            "total_slices"
        ] += 1

        # ----------------------------------------------------
        # Maximum probability
        # ----------------------------------------------------

        entry[
            "max_probability"
        ] = max(
            entry["max_probability"],
            float(
                probability.max()
            )
        )

        # ----------------------------------------------------
        # Positive slice
        # ----------------------------------------------------

        if label == 1:

            entry[
                "positive_slices"
            ] += 1

            if true_pixels > 0:

                entry[
                    "positive_slices_with_mask"
                ] += 1

                entry[
                    "positive_true_pixels"
                ] += true_pixels

                entry[
                    "positive_predicted_pixels"
                ] += predicted_pixels

                entry[
                    "positive_dice_values"
                ].append(
                    dice
                )

                entry[
                    "positive_iou_values"
                ].append(
                    iou
                )

                if predicted_pixels > 0:

                    entry[
                        "positive_slices_detected"
                    ] += 1

        # ----------------------------------------------------
        # Negative slice
        # ----------------------------------------------------

        else:

            entry[
                "negative_slices"
            ] += 1

            if predicted_pixels > 0:

                entry[
                    "negative_fp_slices"
                ] += 1

    if (
        (batch_index + 1) % 10 == 0
        or
        batch_index == len(generator) - 1
    ):

        print(
            f"Processed "
            f"{min((batch_index + 1) * BATCH_SIZE, len(df))}"
            f"/{len(df)}"
        )


# ============================================================
# BUILD PATIENT TABLE
# ============================================================

rows = []

for patient_id, entry in sorted(
    patient_results.items(),
    key=lambda item: int(item[0])
):

    dice_values = np.array(
        entry[
            "positive_dice_values"
        ],
        dtype=np.float64
    )

    iou_values = np.array(
        entry[
            "positive_iou_values"
        ],
        dtype=np.float64
    )

    if len(dice_values) > 0:

        mean_dice = float(
            np.mean(
                dice_values
            )
        )

        median_dice = float(
            np.median(
                dice_values
            )
        )

        mean_iou = float(
            np.mean(
                iou_values
            )
        )

    else:

        mean_dice = np.nan
        median_dice = np.nan
        mean_iou = np.nan

    if entry[
        "positive_slices_with_mask"
    ] > 0:

        detection_rate = (
            entry[
                "positive_slices_detected"
            ]
            /
            entry[
                "positive_slices_with_mask"
            ]
        )

    else:

        detection_rate = np.nan

    if entry[
        "negative_slices"
    ] > 0:

        fp_rate = (
            entry[
                "negative_fp_slices"
            ]
            /
            entry[
                "negative_slices"
            ]
        )

    else:

        fp_rate = np.nan

    rows.append({

        "patient_id":
            patient_id,

        "total_slices":
            entry[
                "total_slices"
            ],

        "positive_slices":
            entry[
                "positive_slices"
            ],

        "positive_slices_with_mask":
            entry[
                "positive_slices_with_mask"
            ],

        "negative_slices":
            entry[
                "negative_slices"
            ],

        "mean_positive_dice":
            mean_dice,

        "median_positive_dice":
            median_dice,

        "mean_positive_iou":
            mean_iou,

        "positive_detection_rate":
            detection_rate,

        "negative_false_positive_rate":
            fp_rate,

        "total_true_positive_pixels":
            entry[
                "positive_true_pixels"
            ],

        "total_predicted_positive_pixels":
            entry[
                "positive_predicted_pixels"
            ],

        "max_probability":
            entry[
                "max_probability"
            ],
    })


results_df = pd.DataFrame(
    rows
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# DISPLAY
# ============================================================

print()
print("=" * 80)
print("PATIENT-LEVEL RESULTS")
print("=" * 80)

print()

print(
    results_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# RANK PATIENTS
# ============================================================

print()
print("=" * 80)
print("LOWEST POSITIVE DICE PATIENTS")
print("=" * 80)

positive_patient_df = results_df[
    results_df[
        "positive_slices_with_mask"
    ] > 0
].copy()

positive_patient_df = (
    positive_patient_df
    .sort_values(
        "mean_positive_dice"
    )
)

print()

print(
    positive_patient_df[
        [
            "patient_id",
            "positive_slices_with_mask",
            "mean_positive_dice",
            "mean_positive_iou",
            "positive_detection_rate",
            "negative_false_positive_rate",
        ]
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# IMAGE166 SPECIFIC RESULT
# ============================================================

print()
print("=" * 80)
print("IMAGE166 / PATIENT 166")
print("=" * 80)

image166 = results_df[
    results_df[
        "patient_id"
    ].astype(str) == "166"
]

if len(image166) > 0:

    print()

    print(
        image166.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.4f}"
        )
    )

else:

    print(
        "Patient 166 not found."
    )


# ============================================================
# OVERALL PATIENT SUMMARY
# ============================================================

print()
print("=" * 80)
print("OVERALL PATIENT SUMMARY")
print("=" * 80)

print()

print(
    "Number of validation patients:",
    len(results_df)
)

print(
    "Patients with positive masks:",
    len(positive_patient_df)
)

print(
    "Mean patient Dice:",
    f"{positive_patient_df['mean_positive_dice'].mean():.6f}"
)

print(
    "Median patient Dice:",
    f"{positive_patient_df['mean_positive_dice'].median():.6f}"
)

print(
    "Worst patient Dice:",
    f"{positive_patient_df['mean_positive_dice'].min():.6f}"
)

print(
    "Best patient Dice:",
    f"{positive_patient_df['mean_positive_dice'].max():.6f}"
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 80)
print("COMPLETE")
print("=" * 80)

print()
print(
    "Saved:"
)

print(
    OUTPUT_CSV
)

print()
print(
    "No model was modified."
)

print(
    "No training was performed."
)