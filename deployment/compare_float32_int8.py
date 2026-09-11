import tensorflow as tf
import numpy as np
import pandas as pd
import pydicom
import cv2
import time
import os

def preprocess_stroke(path):
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    img = img * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
    center, width = 40, 120
    lo, hi = center - width/2, center + width/2
    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo)
    img = tf.image.resize(img[..., np.newaxis], [224, 224]).numpy()
    img = np.repeat(img, 3, axis=-1)
    return img.astype(np.float32)

def preprocess_edema(path):
    path = path.replace("\\", "/")
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = img.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = tf.image.resize(img[..., np.newaxis], [224, 224]).numpy()
    return img.astype(np.float32)

def run_tflite(model_path, img):
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
    except RuntimeError:
        # XNNPACK delegate failed on this model — fall back to built-in kernels only
        interpreter = tf.lite.Interpreter(
            model_path=model_path,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        )
        interpreter.allocate_tensors()
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    x = np.expand_dims(img, axis=0)
    if inp['dtype'] == np.uint8:
        scale, zero_point = inp['quantization']
        x = (x / scale + zero_point).astype(np.uint8)
    else:
        x = x.astype(np.float32)

    t0 = time.time()
    interpreter.set_tensor(inp['index'], x)
    interpreter.invoke()
    elapsed = time.time() - t0

    y = interpreter.get_tensor(out['index'])
    if out['dtype'] == np.uint8:
        scale, zero_point = out['quantization']
        y = (y.astype(np.float32) - zero_point) * scale
    return y, elapsed

def evaluate_stroke(csv_path, n_samples=100):
    df = pd.read_csv(csv_path).sample(n=n_samples, random_state=1)
    correct_f32, correct_int8 = 0, 0
    t_f32_total, t_int8_total = 0, 0
    max_diff = 0

    for _, row in df.iterrows():
        img = preprocess_stroke(row['image_path'])
        label = row['label']

        pred_f32, t_f32 = run_tflite("deployment/stroke_mobilenetv2_float32.tflite", img)
        pred_int8, t_int8 = run_tflite("deployment/stroke_mobilenetv2_int8.tflite", img)

        max_diff = max(max_diff, np.max(np.abs(pred_f32 - pred_int8)))
        t_f32_total += t_f32
        t_int8_total += t_int8

        if np.argmax(pred_f32) == label:
            correct_f32 += 1
        if np.argmax(pred_int8) == label:
            correct_int8 += 1

    print("\n=== STROKE MODEL ===")
    print(f"Samples tested: {n_samples}")
    print(f"Float32 accuracy: {correct_f32/n_samples*100:.2f}%")
    print(f"INT8 accuracy:    {correct_int8/n_samples*100:.2f}%")
    print(f"Max output diff:  {max_diff:.6f}")
    print(f"Avg inference time - Float32: {t_f32_total/n_samples*1000:.2f} ms")
    print(f"Avg inference time - INT8:    {t_int8_total/n_samples*1000:.2f} ms")

def evaluate_edema_speed_only(csv_path, n_samples=50):
    # Full Dice/IoU comparison needs the mask logic from your eval script;
    # this at least gives you size/speed/output-difference signal quickly.
    df = pd.read_csv(csv_path).sample(n=n_samples, random_state=1)
    t_f32_total, t_int8_total = 0, 0
    max_diff = 0

    for _, row in df.iterrows():
        img = preprocess_edema(row['image_path'])
        pred_f32, t_f32 = run_tflite("deployment/edema_mobilenetv3_float32.tflite", img)
        pred_int8, t_int8 = run_tflite("deployment/edema_mobilenetv3_int8.tflite", img)
        max_diff = max(max_diff, np.max(np.abs(pred_f32 - pred_int8)))
        t_f32_total += t_f32
        t_int8_total += t_int8

    print("\n=== EDEMA MODEL (output-level comparison) ===")
    print(f"Samples tested: {n_samples}")
    print(f"Max output diff:  {max_diff:.6f}")
    print(f"Avg inference time - Float32: {t_f32_total/n_samples*1000:.2f} ms")
    print(f"Avg inference time - INT8:    {t_int8_total/n_samples*1000:.2f} ms")

if __name__ == "__main__":
    evaluate_stroke("dataset/stroke_processed/test.csv", n_samples=100)
    evaluate_edema_speed_only("dataset/edema_processed/test.csv", n_samples=50)