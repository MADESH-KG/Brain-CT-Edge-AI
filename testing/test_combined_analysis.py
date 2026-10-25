"""Unified-model regression checks, independent of TensorFlow and its weights."""
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from deployment import combined_inference as combined


class EvidenceTests(unittest.TestCase):
    def test_threshold_and_region_location_come_from_mask(self):
        probability = np.zeros((12, 12), dtype=np.float32)
        probability[0:2, 8:10] = 0.8
        probability[7, 2] = 0.4
        result, mask = combined.region_evidence(probability, 0.5, 'Bleeding')
        self.assertTrue(result['detected'])
        self.assertEqual(result['region_count'], 1)
        self.assertEqual(result['mask_pixels'], 4)
        self.assertEqual(result['regions'][0]['location'], 'upper-right of the image')
        self.assertAlmostEqual(result['mean_region_probability'], 0.8, places=6)
        self.assertFalse(mask[7, 2])

    def test_no_region_does_not_invent_a_location(self):
        result, _ = combined.region_evidence(np.full((10, 10), 0.1), 0.3, 'Edema')
        self.assertFalse(result['detected'])
        self.assertEqual(result['regions'], [])
        self.assertIsNone(result['mean_region_probability'])
        self.assertIn('No pixel', result['reason'])

    def test_invalid_probabilities_are_not_interpreted_as_normal(self):
        for value in [np.nan, -1.0, 1.1]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                combined.region_evidence(np.full((2, 2), value), 0.5, 'Ischemia')

    def test_normal_requires_all_checks_and_no_masks(self):
        findings = {key: {'name': name, 'status': 'ok', 'detected': False} for key, name in combined.NAMES.items()}
        classification = {'status': 'ok', 'prediction': 'Normal', 'confidence_percent': 90}
        self.assertTrue(combined.final_summary(findings, classification)['normal_pattern'])
        findings['edema']['status'] = 'error'
        self.assertFalse(combined.final_summary(findings, classification)['normal_pattern'])
        self.assertEqual(combined.final_summary(findings, classification)['status'], 'partial')
        findings['edema']['status'] = 'ok'
        findings['edema']['detected'] = True
        summary = combined.final_summary(findings, classification)
        self.assertFalse(summary['normal_pattern'])
        self.assertEqual(summary['flagged_findings'], ['Edema'])

    def test_classifier_abnormal_without_mask_requires_review(self):
        findings = {key: {'name': name, 'status': 'ok', 'detected': False} for key, name in combined.NAMES.items()}
        result = combined.final_summary(findings, {'status': 'ok', 'prediction': 'Bleeding'})
        self.assertTrue(result['needs_review'])
        self.assertFalse(result['normal_pattern'])
        self.assertEqual(result['label'], 'Review required')

    def test_overlap_keeps_both_colours_and_background(self):
        source = np.full((4, 4), 100, dtype=np.uint8)
        a = np.zeros((4, 4), dtype=bool)
        a[1, 1] = True
        image = combined.blend_regions(source, {'edema': a, 'bleeding': a})
        expected = (100 * 0.5 + (np.array(combined.COLORS['edema']) + combined.COLORS['bleeding']) * 0.25).astype(np.uint8)
        np.testing.assert_array_equal(image[1, 1], expected)
        np.testing.assert_array_equal(image[0, 0], [100, 100, 100])


class CombinedRunTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.image = self.root / 'ct.png'
        Image.new('L', (64, 96), 120).save(self.image)
        self.runtime = types.SimpleNamespace(
            looks_like_ct_image=lambda path: True,
            run_interpreter=lambda model, image: np.array([[0.9, 0.06, 0.04]]),
            STROKE_TFLITE=combined.ROOT / 'deployment/stroke_mobilenetv2_int8.tflite',
            EDEMA_TFLITE=combined.ROOT / 'deployment/edema_mobilenetv3_final_float32.tflite',
            CLASS_NAMES=['Normal', 'Ischemia', 'Bleeding'], EDEMA_THRESHOLD=0.3,
            run_edema_inference=lambda path, **kwargs: (np.zeros((224, 224)), None, False, 0, '', 1, {}),
        )

    def test_all_models_are_run_and_native_size_overlays_saved(self):
        with patch.object(combined, 'predict_stroke_region', return_value=np.zeros((256, 256))) as predict:
            report = combined.analyze_scan(self.image, self.root / 'out', self.runtime)
        self.assertEqual(predict.call_count, 2)
        self.assertTrue(report['summary']['normal_pattern'])
        for finding in report['findings'].values():
            with Image.open(finding['outputs']['overlay_image']) as overlay:
                self.assertEqual(overlay.size, (64, 96))
        with Image.open(report['outputs']['combined_overlay']) as overlay:
            self.assertEqual(overlay.size, (64, 96))

    def test_exact_model_inputs_and_original_are_saved_for_workflow(self):
        prepared = np.full((256, 256, 1), 0.2, dtype=np.float32)
        edema_prepared = np.full((224, 224, 1), 0.3, dtype=np.float32)
        def stroke(path, grayscale, capture_input=None):
            capture_input(prepared)
            return np.zeros((256, 256))
        def edema(path, capture_input=None):
            capture_input(edema_prepared)
            return np.zeros((224, 224)), None, False, 0, '', 1, {}
        self.runtime.run_edema_inference = edema
        with patch.object(combined, 'predict_stroke_region', side_effect=stroke):
            report = combined.analyze_scan(self.image, self.root / 'out', self.runtime)
        self.assertEqual(set(report['model_inputs']), {'classifier', 'edema', 'bleeding', 'ischemia'})
        np.testing.assert_array_equal(np.load(report['model_inputs']['edema']['tensor']), edema_prepared)
        np.testing.assert_array_equal(np.load(report['model_inputs']['bleeding']['tensor']), prepared)
        self.assertEqual(report['model_inputs']['classifier']['shape'], [224, 224, 3])
        with Image.open(report['outputs']['uploaded_original']) as original:
            self.assertEqual(original.size, (64, 96))
        for finding in report['findings'].values():
            self.assertTrue(Path(finding['outputs']['heatmap_image']).is_file())
            self.assertTrue(Path(finding['outputs']['candidate_overlay_image']).is_file())

    def test_missing_segmenter_returns_partial_and_never_normal(self):
        with patch.object(combined, 'predict_stroke_region', side_effect=FileNotFoundError('missing weights')):
            report = combined.analyze_scan(self.image, self.root / 'out', self.runtime)
        self.assertEqual(report['summary']['status'], 'partial')
        self.assertFalse(report['summary']['normal_pattern'])
        self.assertIsNone(report['findings']['bleeding']['detected'])
        self.assertEqual(report['findings']['edema']['status'], 'ok')

    def test_classifier_selects_stroke_type_and_edema_remains_independent(self):
        probability = np.zeros((256, 256))
        probability[20:40, 20:40] = 0.9
        self.runtime.run_interpreter = lambda model, image: np.array([[0.04, 0.06, 0.9]])
        self.runtime.run_edema_inference = lambda path, **kwargs: (np.full((224, 224), 0.8), None, True, 100, '', 1, {})
        with patch.object(combined, 'predict_stroke_region', return_value=probability):
            report = combined.analyze_scan(self.image, self.root / 'out', self.runtime)
        self.assertEqual(set(report['summary']['flagged_findings']), {'Edema', 'Bleeding'})
        self.assertFalse(report['summary']['normal_pattern'])
        ischemia = report['findings']['ischemia']
        self.assertTrue(ischemia['segmentation_detected'])
        self.assertFalse(ischemia['detected'])
        self.assertEqual(ischemia['selection_status'], 'not_selected')
        self.assertEqual(ischemia['highlighted_area_percent'], 0)
        with Image.open(ischemia['outputs']['overlay_image']) as overlay:
            np.testing.assert_array_equal(np.asarray(overlay)[..., 0], np.full((96, 64), 120))

    def test_normal_classifier_with_candidate_masks_still_requires_review(self):
        probability = np.zeros((256, 256))
        probability[20:40, 20:40] = 0.9
        with patch.object(combined, 'predict_stroke_region', return_value=probability):
            report = combined.analyze_scan(self.image, self.root / 'out', self.runtime)
        self.assertFalse(report['summary']['normal_pattern'])
        self.assertTrue(report['summary']['needs_review'])
        self.assertEqual(report['summary']['label'], 'Review required')

    def test_classification_without_mask_does_not_invent_highlight_or_support(self):
        self.runtime.run_interpreter = lambda model, image: np.array([[0.04, 0.06, 0.9]])
        with patch.object(combined, 'predict_stroke_region', return_value=np.zeros((256, 256))):
            report = combined.analyze_scan(self.image, self.root / 'out', self.runtime)
        self.assertEqual(report['summary']['label'], 'Review required')
        self.assertFalse(report['findings']['bleeding']['detected'])
        self.assertIn('no lesion highlight', report['findings']['bleeding']['reason'])
        self.assertNotIn('support this finding together', report['findings']['bleeding']['reason'])

    def test_failed_classifier_does_not_confirm_stroke_type(self):
        self.runtime.run_interpreter = lambda *args: np.array([[3.0, -1.0, -1.0]])
        with patch.object(combined, 'predict_stroke_region', return_value=np.ones((256, 256))):
            report = combined.analyze_scan(self.image, self.root / 'out', self.runtime)
        self.assertEqual(report['classification']['status'], 'error')
        self.assertIsNone(report['findings']['bleeding']['detected'])
        self.assertFalse(report['summary']['normal_pattern'])
        self.assertEqual(report['summary']['status'], 'partial')


if __name__ == '__main__':
    unittest.main()
