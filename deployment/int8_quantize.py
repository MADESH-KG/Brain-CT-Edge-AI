import tensorflow as tf
import numpy as np
import pandas as pd
import pydicom
import cv2
import os

# ---------------- CONFIG ----------------
STROKE_KERAS = "models/stroke_mobilenetv2.keras"
EDEMA_KERAS  = "models/edema_mobilenetv3_frozen_simple_v2_tversky_final.keras"
STROKE_TRAIN_CSV = "dataset/stroke_processed/train.csv"
EDEMA_TRAIN_CSV  = "dataset/edema_processed/train.csv"
NUM_CALIB_SAMPLES = 150
OUT_DIR = "deployment"
# -----------------------------------------

def preprocess_stroke(path):
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    img = img * float(ds.RescaleSlope) + float(ds.RescaleIntercept)  # HU
    center, width = 40, 120
    lo, hi = center - width/2, center + width/2
    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo)
    img = tf.image.resize(img[..., np.newaxis], [224, 224]).numpy()
    img = np.repeat(img, 3, axis=-1)  # to RGB
    return img.astype(np.float32)

def preprocess_edema(path):
    # already-processed JPG, not DICOM — fix Windows-style backslashes for WSL
    path = path.replace("\\", "/")
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = img.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = tf.image.resize(img[..., np.newaxis], [224, 224]).numpy()
    return img.astype(np.float32)

def quantize(keras_path, csv_path, preprocess_fn, path_col, out_name):
    df_full = pd.read_csv(csv_path)
    n = min(NUM_CALIB_SAMPLES, len(df_full))
    df = df_full.sample(n=n, random_state=42)
    paths = df[path_col].tolist()

    def rep_data_gen():
        count = 0
        for p in paths:
            try:
                img = preprocess_fn(p)
            except Exception as e:
                print(f"Skipping {p}: {e}")
                continue
            count += 1
            yield [np.expand_dims(img, axis=0)]
        print(f"Calibration used {count} samples")

    model = tf.keras.models.load_model(keras_path, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "wb") as f:
        f.write(tflite_model)
    size_mb = os.path.getsize(out_path) / (1024*1024)
    print(f"Saved {out_path} ({size_mb:.2f} MB)")

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    quantize(STROKE_KERAS, STROKE_TRAIN_CSV, preprocess_stroke,
              path_col="image_path", out_name="stroke_mobilenetv2_int8.tflite")
    quantize(EDEMA_KERAS, EDEMA_TRAIN_CSV, preprocess_edema,
              path_col="image_path", out_name="edema_mobilenetv3_int8.tflite")