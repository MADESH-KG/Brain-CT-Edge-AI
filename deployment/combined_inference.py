"""Unified CT analysis using the existing classifier and three trained segmenters.

Segmentation maps are model predictions, not clinical diagnoses. Normal is only
reported when all four models succeed and agree that no abnormality is flagged.
"""
from pathlib import Path
from datetime import datetime, timezone
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FINDING_MODELS = {
    'bleeding': ROOT / 'deployment/edge_models/stroke_bleeding_segmentation_float32.tflite',
    'ischemia': ROOT / 'deployment/edge_models/stroke_ischemia_segmentation_float32.tflite',
}
COLORS = {'edema': (245, 158, 11), 'bleeding': (239, 68, 68), 'ischemia': (139, 92, 246)}
NAMES = {'edema': 'Edema', 'bleeding': 'Bleeding', 'ischemia': 'Ischemia'}
ANALYSIS_VERSION = 4
STROKE_MASK_THRESHOLD = 0.5  # Matches training-time segmentation metrics.


def predict_stroke_region(path, grayscale, capture_input=None):
    from deployment.edge_runtime import resize_bilinear, run_interpreter
    image = resize_bilinear(grayscale[..., None], (256, 256)) / np.float32(255.0)
    if capture_input is not None:
        capture_input(image)
    return run_interpreter(path, image)[0, :, :, 0]


def prepare_source(path, runtime):
    """Return a common, uncropped display canvas and classifier input."""
    dicom = path.suffix.lower() in ('.dcm', '.dicom')
    if dicom:
        hu, ds = runtime.load_dicom_hu(path)
        if str(getattr(ds, 'Modality', 'CT')).upper() != 'CT':
            raise ValueError('Only CT DICOM images are supported.')
        if hu.ndim != 2:
            raise ValueError('Upload one 2D CT slice; multi-frame or colour DICOM is not supported.')
        # Fixed brain window for stroke models; the edema runner uses its own
        # DICOM preprocessing. No crop, flip, or rotation is applied to either.
        source = (np.clip((hu + 20.0) / 120.0, 0, 1) * 255).astype(np.uint8)
        from preprocessing.ct_preprocessor import preprocess_dicom
        classifier_image = preprocess_dicom(str(path))
        original = runtime.normalize_for_display(ds.pixel_array)
        metadata = {
            'source_type': 'dicom', 'stroke_window_center': 40, 'stroke_window_width': 120,
            'raw_pixel_min': float(ds.pixel_array.min()), 'raw_pixel_max': float(ds.pixel_array.max()),
            'hu_min': float(hu.min()), 'hu_max': float(hu.max()),
            'rescale_slope': float(getattr(ds, 'RescaleSlope', 1)),
            'rescale_intercept': float(getattr(ds, 'RescaleIntercept', 0)),
        }
    else:
        if path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise ValueError('Upload a DICOM, JPG, or PNG CT slice.')
        if not runtime.looks_like_ct_image(path):
            raise ValueError('Upload a grayscale CT slice, rather than a colour photo or an annotated overlay.')
        with Image.open(path) as image:
            from deployment.edge_runtime import validate_dimensions
            validate_dimensions(*image.size)
            original = np.asarray(image.convert('RGB'), dtype=np.uint8)
            source = np.asarray(image.convert('L'), dtype=np.uint8)
        resized = cv2.resize(source, (224, 224), interpolation=cv2.INTER_AREA)
        classifier_image = np.repeat(resized[..., None], 3, axis=-1).astype(np.float32) / 255.0
        metadata = {'source_type': 'image'}
    if min(source.shape) < 16:
        raise ValueError('The image is too small for CT analysis.')
    metadata['source_dimensions'] = [int(source.shape[1]), int(source.shape[0])]
    return source, classifier_image, metadata, original


def save_model_input(key, tensor, directory, model_inputs):
    """Persist the exact array supplied to the model and a display-only preview."""
    array = np.asarray(tensor, dtype=np.float32)
    preview = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    if preview.ndim == 3 and preview.shape[-1] == 1:
        preview = preview[..., 0]
    image_path = directory / f'{key}_model_input.png'
    tensor_path = directory / f'{key}_model_input.npy'
    Image.fromarray(preview).save(image_path)
    np.save(tensor_path, array)
    model_inputs[key] = {
        'image': str(image_path), 'tensor': str(tensor_path),
        'shape': list(array.shape), 'dtype': str(array.dtype),
        'min': float(array.min()), 'max': float(array.max()),
    }


def region_evidence(probability, threshold, name):
    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 2 or not np.isfinite(probability).all():
        raise ValueError(f'{name} produced an invalid probability map.')
    if probability.min() < 0 or probability.max() > 1:
        raise ValueError(f'{name} model output is outside the probability range.')
    mask = probability >= threshold
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    area_percent = float(mask.mean() * 100)
    peak = float(probability.max())
    regions = []
    for index in sorted(range(1, count), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True):
        x, y, width, height, pixels = map(int, stats[index])
        cx, cy = map(float, centroids[index])
        vertical = 'upper' if cy < mask.shape[0] / 3 else 'lower' if cy >= mask.shape[0] * 2 / 3 else 'middle'
        horizontal = 'left' if cx < mask.shape[1] / 3 else 'right' if cx >= mask.shape[1] * 2 / 3 else 'centre'
        regions.append({
            'location': f'{vertical}-{horizontal} of the image', 'pixels': pixels,
            'bounding_box': [x, y, width, height],
        })
    mean_region = float(probability[mask].mean()) if mask.any() else None
    if regions:
        reason = (
            f'The {name.lower()} segmenter assigned pixels scores at or above {threshold:.2f}. '
            f'The mask contains {len(regions)} connected region(s), covering {area_percent:.3f}% '
            f'of its input image; the largest is in the {regions[0]["location"]}. '
            f'The average score within the mask is {mean_region:.1%}, with a peak of {peak:.1%}. '
            "These values describe the segmenter's candidate region."
        )
    else:
        reason = (
            f'No pixel from the {name.lower()} segmenter reached its {threshold:.2f} threshold. '
            f'The peak pixel score was {peak:.1%}; no region is highlighted for this finding.'
        )
    return {
        'name': name, 'status': 'ok', 'detected': bool(mask.any()),
        'threshold': threshold, 'mask_pixels': int(mask.sum()),
        'affected_area_percent': round(area_percent, 4), 'max_probability': peak,
        'mean_region_probability': mean_region, 'region_count': len(regions),
        'regions': regions, 'input_size': f'{mask.shape[1]}x{mask.shape[0]}',
        'reason': reason,
    }, mask


def blend_regions(source, masks):
    """Average colours at overlapping regions so no finding overwrites another."""
    rgb = np.repeat(source[..., None], 3, axis=-1).astype(np.float32)
    colours = np.zeros_like(rgb)
    counts = np.zeros(source.shape, dtype=np.float32)
    for key, mask in masks.items():
        colours[mask] += COLORS[key]
        counts[mask] += 1
    area = counts > 0
    colours[area] /= counts[area, None]
    rgb[area] = rgb[area] * 0.5 + colours[area] * 0.5
    return np.clip(rgb, 0, 255).astype(np.uint8)


def save_region_outputs(key, probability, mask, source, directory, accepted=True):
    native_mask = cv2.resize(mask.astype(np.uint8), (source.shape[1], source.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    candidate_mask = native_mask.copy()
    if not accepted:
        native_mask[:] = False
    paths = {}
    arrays = {
        'mask_image': native_mask.astype(np.uint8) * 255,
        'candidate_mask_image': candidate_mask.astype(np.uint8) * 255,
        'probability_image': np.clip(probability * 255, 0, 255).astype(np.uint8),
        'heatmap_image': cv2.cvtColor(cv2.applyColorMap(
            np.clip(probability * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET,
        ), cv2.COLOR_BGR2RGB),
        'candidate_overlay_image': blend_regions(source, {key: candidate_mask}),
        'overlay_image': blend_regions(source, {key: native_mask}),
    }
    for label, array in arrays.items():
        path = directory / f'{key}_{label}.png'
        Image.fromarray(array).save(path)
        paths[label] = str(path)
    return paths, native_mask


def final_summary(findings, classification):
    flagged = [value['name'] for value in findings.values() if value.get('detected') is True]
    complete = all(value['status'] == 'ok' for value in findings.values()) and classification['status'] == 'ok'
    stroke_candidates = any(value.get('segmentation_detected', value.get('detected')) for key, value in findings.items() if key != 'edema')
    normal = complete and not flagged and not stroke_candidates and classification['prediction'] == 'Normal'
    disagreement = False
    if classification['status'] == 'ok':
        selected = classification['prediction']
        stroke_flags = {name for name in flagged if name != 'Edema'}
        disagreement = (selected == 'Normal' and stroke_candidates) or (
            selected != 'Normal' and selected not in stroke_flags
        )
    if normal:
        label = 'Normal pattern'
        reason = (
            f'The stroke classifier ranked Normal highest ({classification["confidence_percent"]:.1f}%). '
            'All three segmenters completed and none produced an above-threshold region. '
            'This is a model-level normal pattern for this slice, not proof that disease is absent.'
        )
    elif flagged:
        label = ' + '.join(flagged) + ' region(s) flagged'
        reason = 'Edema is checked independently. Stroke findings require the classifier-selected type and a matching above-threshold segmentation region.'
    else:
        label = 'Review required'
        reason = 'No segmentation region was flagged, but the complete criteria for a normal pattern were not met.'
    review_reasons = []
    if disagreement:
        if label != 'Review required':
            label = 'Review required - ' + label
        selected = classification['prediction']
        candidates = ', '.join(value['name'] for key, value in findings.items()
                               if key != 'edema' and value.get('segmentation_detected', value.get('detected'))) or 'none'
        detail = (f'The classifier selects {selected}, while the stroke segmenter candidate regions are: {candidates}. '
                  'The class selection and region evidence do not agree.')
        review_reasons.append(detail)
        reason += ' ' + detail
    if not complete:
        reason += ' Some model checks could not complete; this result cannot exclude those findings.'
    return {
        'label': label, 'flagged_findings': flagged, 'normal_pattern': bool(normal),
        'status': 'complete' if complete else 'partial',
        'needs_review': bool(disagreement or not complete or (not normal and not flagged)),
        'reason': reason, 'review_reasons': review_reasons,
    }


def analyze_scan(input_path, output_dir=None, runtime=None):
    """Run all models, select the stroke type, and retain usable partial results."""
    if runtime is None:
        from deployment import edge_runtime as runtime
    input_path = Path(input_path).resolve()
    directory = Path(output_dir or (runtime.OUT_DIR / f'{input_path.stem}_combined')).resolve()
    start = time.perf_counter()
    source, classifier_image, metadata, original = prepare_source(input_path, runtime)
    directory.mkdir(parents=True, exist_ok=True)
    original_path = directory / 'original.png'
    Image.fromarray(source).save(original_path)
    uploaded_path = directory / 'uploaded_original.png'
    Image.fromarray(original).save(uploaded_path)
    model_inputs = {}
    save_model_input('classifier', classifier_image, directory, model_inputs)
    findings, masks = {}, {}
    try:
        probabilities = np.asarray(runtime.run_interpreter(runtime.STROKE_TFLITE, classifier_image)[0], dtype=np.float32)
        if (probabilities.shape != (3,) or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or np.any(probabilities > 1.001)
                or not np.isclose(probabilities.sum(), 1.0, atol=0.05)):
            raise ValueError('Invalid stroke classification scores.')
        selected = int(np.argmax(probabilities))
        names = runtime.CLASS_NAMES
        prediction = names[selected]
        ranked = sorted(zip(names, probabilities), key=lambda pair: float(pair[1]), reverse=True)
        classification = {
            'status': 'ok', 'prediction': prediction,
            'confidence_percent': float(probabilities[selected]) * 100,
            'probabilities_percent': {name: float(probabilities[i]) * 100 for i, name in enumerate(names)},
            'model': str(runtime.STROKE_TFLITE.relative_to(ROOT)),
            'reason': (
                f'The classifier ranks {prediction} highest ({float(ranked[0][1]):.1%}), '
                f'followed by {ranked[1][0]} ({float(ranked[1][1]):.1%}). '
                'It selects one stroke category for the whole slice; the matching segmenter supplies its highlighted regions. Edema is checked separately.'
            ),
        }
    except Exception as exc:
        classification = {'status': 'error', 'prediction': None, 'reason': str(exc)}

    for key in NAMES:
        try:
            model_start = time.perf_counter()
            if key == 'edema':
                probability, _, _, _, _, _, edema_stages = runtime.run_edema_inference(
                    input_path, capture_input=lambda tensor: save_model_input('edema', tensor, directory, model_inputs),
                )
                threshold = runtime.EDEMA_THRESHOLD
                model_path = runtime.EDEMA_TFLITE
                if metadata['source_type'] == 'dicom':
                    metadata['edema_window_center'] = edema_stages['window_center']
                    metadata['edema_window_width'] = edema_stages['window_width']
            else:
                probability = predict_stroke_region(
                    FINDING_MODELS[key], source,
                    capture_input=lambda tensor, name=key: save_model_input(name, tensor, directory, model_inputs),
                )
                threshold = STROKE_MASK_THRESHOLD
                model_path = FINDING_MODELS[key]
            evidence, mask = region_evidence(probability, threshold, NAMES[key])
            evidence['model'] = str(model_path.relative_to(ROOT))
            evidence['highlight_color'] = '#%02x%02x%02x' % COLORS[key]
            evidence['processing_time_ms'] = round((time.perf_counter() - model_start) * 1000, 2)
            evidence['segmentation_detected'] = evidence['detected']
            evidence['selection_status'] = 'independent' if key == 'edema' else 'selected'
            if key != 'edema':
                if classification['status'] != 'ok':
                    evidence['detected'] = None
                    evidence['selection_status'] = 'unconfirmed'
                    evidence['reason'] = 'Stroke type cannot be confirmed because classification failed. ' + evidence['reason']
                elif classification['prediction'] != NAMES[key]:
                    evidence['detected'] = False
                    evidence['selection_status'] = 'not_selected'
                    evidence['reason'] = (
                        f'Not accepted as {NAMES[key]}: the classifier selected {classification["prediction"]}. '
                        'This segmenter was trained against normal images, so its candidate mask alone '
                        'cannot distinguish bleeding from ischemia. ' + evidence['reason']
                    )
                else:
                    evidence['reason'] += (
                        f' The whole-slice classifier selected {NAMES[key]} '
                        f'({classification["confidence_percent"]:.1f}% class score). '
                    )
                    if evidence['detected']:
                        evidence['reason'] += 'The selected class and its thresholded mask support this finding together.'
                    else:
                        evidence['reason'] += 'However, the segmenter found no above-threshold region; no lesion highlight can be supplied.'
            evidence['highlighted_area_percent'] = evidence['affected_area_percent'] if evidence['detected'] is True else 0.0
            evidence['outputs'], masks[key] = save_region_outputs(
                key, probability, mask, source, directory, accepted=evidence['detected'] is True,
            )
            findings[key] = evidence
        except Exception as exc:
            findings[key] = {'name': NAMES[key], 'status': 'error', 'detected': None, 'reason': f'Analysis unavailable: {exc}', 'outputs': {}}

    if classification['status'] == 'error' and all(value['status'] == 'error' for value in findings.values()):
        details = '; '.join(f'{value["name"]}: {value["reason"]}' for value in findings.values())
        raise RuntimeError(f'All model checks failed. Classifier: {classification["reason"]}. {details}')
    combined_path = directory / 'combined_overlay.png'
    Image.fromarray(blend_regions(source, masks)).save(combined_path)
    limitations = [
        'Each result describes one 2D slice. Model scores are not measured accuracy or a clinical diagnosis.',
        'Location names refer to image coordinates, not patient left/right. Areas include image background.',
        'The bleeding and ischemia segmenters were trained on PNG images; performance on arbitrary DICOM renderings is not established.',
        'The stroke classifier selects one category: Normal, Bleeding, or Ischemia. Other stroke candidate masks are not additional confirmed findings; simultaneous stroke types cannot be established by this classifier.',
    ]
    if metadata['source_type'] == 'image':
        limitations.append('The stroke classifier was trained on windowed DICOM images; uploaded JPG/PNG classification is experimental.')
    else:
        limitations.append('The edema model was evaluated on PHE-SICH JPG images; DICOM edema predictions are experimental.')
    return {
        'task': 'combined_ct_analysis', 'analysis_version': ANALYSIS_VERSION, 'input_file': str(input_path),
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'input_type': metadata['source_type'], 'preprocessing': metadata,
        'summary': final_summary(findings, classification), 'classification': classification,
        'findings': findings, 'outputs': {'original_image': str(original_path), 'uploaded_original': str(uploaded_path), 'combined_overlay': str(combined_path)},
        'model_inputs': model_inputs,
        'processing_time_ms': round((time.perf_counter() - start) * 1000, 2), 'limitations': limitations,
    }
