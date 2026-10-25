"""Small, offline inference runtime shared by PC and Raspberry Pi.

No TensorFlow is required on the Pi. Models execute sequentially; interpreters
are released after each invocation to bound peak memory.
"""
from pathlib import Path
import os
import time

import cv2
import numpy as np
import pydicom
from PIL import Image

from preprocessing.edema_image import load_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / 'deployment/demo_outputs'
STROKE_TFLITE = PROJECT_ROOT / 'deployment/edge_models/stroke_mobilenetv2_float32.tflite'
EDEMA_TFLITE = PROJECT_ROOT / 'deployment/edema_mobilenetv3_final_float32.tflite'
CLASS_NAMES = ['Normal', 'Ischemia', 'Bleeding']
EDEMA_THRESHOLD = 0.30


def interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
            return Interpreter
        except ImportError:
            if os.environ.get('BRAINCT_REQUIRE_LITE_RUNTIME') == '1':
                raise RuntimeError('Install the bundled LiteRT wheels; TensorFlow is not needed on the Pi.')
            # Development comparison only. The offline Pi installer uses LiteRT.
            from tensorflow.lite.python.interpreter import Interpreter
            return Interpreter


def run_interpreter(model_path, image):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f'Model missing: {model_path.name}')
    interpreter = interpreter_class()(model_path=str(model_path), num_threads=int(os.environ.get('BRAINCT_THREADS', '2')))
    try:
        interpreter.allocate_tensors()
        inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        array = np.asarray(image, dtype=np.float32)[None, ...]
        if tuple(array.shape) != tuple(inp['shape']):
            raise ValueError(f'Model input shape {inp["shape"]} differs from prepared shape {array.shape}.')
        if np.issubdtype(inp['dtype'], np.integer):
            scale, zero = inp['quantization']
            if scale <= 0:
                raise ValueError('Invalid input quantization scale.')
            limits = np.iinfo(inp['dtype'])
            array = np.clip(np.round(array / scale + zero), limits.min, limits.max).astype(inp['dtype'])
        else:
            array = array.astype(inp['dtype'])
        interpreter.set_tensor(inp['index'], array)
        interpreter.invoke()
        result = interpreter.get_tensor(out['index']).astype(np.float32)
        if np.issubdtype(out['dtype'], np.integer):
            scale, zero = out['quantization']
            if scale <= 0:
                raise ValueError('Invalid output quantization scale.')
            result = (result - zero) * scale
        return result
    finally:
        del interpreter


def resize_bilinear(image, size):
    """TF-compatible half-pixel bilinear resize without antialiasing.

    Float32 arithmetic reproduces TF image.resize coordinate/interpolation order;
    Pillow downsampling would apply a different filter. size is (height, width).
    """
    array = np.asarray(image, dtype=np.float32)
    squeeze = array.ndim == 2
    if squeeze:
        array = array[..., None]
    if array.ndim != 3:
        raise ValueError('Expected one 2D image, optionally with channels.')
    height, width = size
    y = np.maximum((np.arange(height, dtype=np.float32) + np.float32(0.5)) * np.float32(array.shape[0] / height) - np.float32(0.5), 0)
    x = np.maximum((np.arange(width, dtype=np.float32) + np.float32(0.5)) * np.float32(array.shape[1] / width) - np.float32(0.5), 0)
    y0 = np.minimum(y.astype(np.int32), array.shape[0] - 1)
    x0 = np.minimum(x.astype(np.int32), array.shape[1] - 1)
    y1 = np.minimum(y0 + 1, array.shape[0] - 1)
    x1 = np.minimum(x0 + 1, array.shape[1] - 1)
    wy = (y - y0.astype(np.float32))[:, None, None]
    wx = (x - x0.astype(np.float32))[None, :, None]
    top_left = array[y0[:, None], x0[None, :]]
    top = top_left + (array[y0[:, None], x1[None, :]] - top_left) * wx
    bottom_left = array[y1[:, None], x0[None, :]]
    bottom = bottom_left + (array[y1[:, None], x1[None, :]] - bottom_left) * wx
    result = top + (bottom - top) * wy
    return result[..., 0] if squeeze else result


def validate_dimensions(width, height):
    limit=int(os.environ.get('BRAINCT_MAX_PIXELS','0'))
    if limit and int(width)*int(height)>limit:
        raise ValueError(f'Image has {width} x {height} pixels; this device is configured for at most {limit} pixels per 2D slice.')


def load_dicom_hu(path):
    ds = pydicom.dcmread(str(path))
    if int(getattr(ds,'NumberOfFrames',1))!=1:
        raise ValueError('Only one 2D CT slice is supported; multi-frame DICOM is not loaded.')
    validate_dimensions(getattr(ds,'Columns',0),getattr(ds,'Rows',0))
    pixels = ds.pixel_array.astype(np.float32)
    return pixels * float(getattr(ds, 'RescaleSlope', 1)) + float(getattr(ds, 'RescaleIntercept', 0)), ds


def normalize_for_display(image):
    image = np.asarray(image, dtype=np.float32)
    lo, hi = float(image.min()), float(image.max())
    return np.zeros_like(image, dtype=np.uint8) if hi - lo < 1e-6 else np.clip((image - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def looks_like_ct_image(path):
    with Image.open(path) as image:
        array = np.asarray(image.convert('RGB'), dtype=np.float32)
    return float(np.mean(array.max(axis=-1) - array.min(axis=-1))) < 15


def first_float(value, default):
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        try:
            return float(value[0])
        except (TypeError, ValueError, IndexError):
            return float(default)


def run_edema_inference(path, capture_input=None):
    path = Path(path)
    if path.suffix.lower() in ('.dcm', '.dicom'):
        hu, ds = load_dicom_hu(path)
        center = first_float(getattr(ds, 'WindowCenter', None), 40)
        width = first_float(getattr(ds, 'WindowWidth', None), 120)
        if width <= 0:
            center, width = 40.0, 120.0
        low = center - width / 2
        image = np.clip((np.clip(hu, low, low + width) - low) / width, 0, 1).astype(np.float32)
        image = resize_bilinear(image, (224, 224))[..., None]
        stages = {'source_type': 'dicom', 'window_center': center, 'window_width': width}
    else:
        if not looks_like_ct_image(path):
            raise ValueError('Upload a compatible grayscale CT image.')
        image = load_image(path)
        stages = {'source_type': 'image'}
    if capture_input is not None:
        capture_input(image)
    start = time.perf_counter()
    logits = run_interpreter(EDEMA_TFLITE, image)[0, :, :, 0]
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
    mask = (probability >= EDEMA_THRESHOLD).astype(np.uint8) * 255
    stages['display_image'] = np.clip(image[..., 0] * 255, 0, 255).astype(np.uint8)
    return probability, mask, bool(mask.any()), round(float((mask > 0).mean()) * 100, 2), '', round((time.perf_counter() - start) * 1000, 2), stages
