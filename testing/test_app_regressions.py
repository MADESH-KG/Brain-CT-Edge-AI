"""Regression checks that do not require the TensorFlow or Streamlit runtimes."""
import ast
import importlib.util
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from preprocessing.edema_image import load_image

ROOT = Path(__file__).resolve().parents[1]


def load_app():
    streamlit = MagicMock()
    streamlit.session_state = {}
    streamlit.columns.side_effect = lambda count: [MagicMock() for _ in range(count)]
    spec = importlib.util.spec_from_file_location('brain_ct_app_under_test', ROOT / 'app/brain_ct_app.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict('sys.modules', {'streamlit': streamlit}):
        spec.loader.exec_module(module)
    return module, streamlit


class EdemaPreprocessingTests(unittest.TestCase):
    def test_app_tensor_matches_training_resize_exactly(self):
        # Execute the real inference wrapper without importing TensorFlow.
        tree = ast.parse((ROOT / 'deployment/final_inference.py').read_text(encoding='utf-8-sig'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'preprocess_edema_image')
        namespace = {'np': np, 'load_image': load_image}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<inference preprocessing>', 'exec'), namespace)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ct.png'
            pixels = np.random.default_rng(7).integers(0, 256, (512, 512), dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            expected = np.asarray(Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255
            actual, stages = namespace['preprocess_edema_image'](path)
            np.testing.assert_array_equal(actual[..., 0], expected)
            self.assertEqual(actual.shape, (224, 224, 1))
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_array_equal(stages['display_image'], (expected * 255).astype(np.uint8))

    def test_training_uses_the_same_shared_loader(self):
        tree = ast.parse((ROOT / 'preprocessing/edema_segmentation_generator.py').read_text(encoding='utf-8-sig'))
        imports = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == 'preprocessing.edema_image']
        self.assertTrue(any(alias.name == 'load_image' for n in imports for alias in n.names))

    def test_rgb_becomes_grayscale_and_missing_input_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ct.png'
            Image.new('RGB', (60, 90), (100, 100, 100)).save(path)
            image = load_image(path)
            np.testing.assert_allclose(image, 100 / 255, atol=1e-7)
            with self.assertRaises(FileNotFoundError):
                load_image(Path(directory) / 'missing.png')


class AppRegressionTests(unittest.TestCase):
    def setUp(self):
        self.app, self.st = load_app()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.app.ROOT = Path(self.temp.name)
        self.app.DEMO_DIR = self.app.ROOT / 'reports'
        self.app.DEMO_DIR.mkdir()
        self.input_path = self.app.ROOT / 'scan.dcm'

    def test_stdout_inference_error_is_visible(self):
        failed = types.SimpleNamespace(returncode=1, stdout='Edema inference failed: invalid image', stderr='')
        with patch.object(self.app.subprocess, 'run', return_value=failed):
            with self.assertRaisesRegex(RuntimeError, 'invalid image'):
                self.app.run_analysis('edema', self.input_path)

    def test_success_without_report_is_an_error(self):
        success = types.SimpleNamespace(returncode=0, stdout='', stderr='')
        with patch.object(self.app.subprocess, 'run', return_value=success):
            with self.assertRaisesRegex(RuntimeError, 'without producing'):
                self.app.run_analysis('edema', self.input_path)

    def test_report_for_another_input_is_rejected(self):
        report = self.app.DEMO_DIR / 'scan_edema_result.json'
        report.write_text(json.dumps({'input_file': str(self.app.ROOT / 'other.dcm')}))
        success = types.SimpleNamespace(returncode=0, stdout='', stderr='')
        with patch.object(self.app.subprocess, 'run', return_value=success):
            with self.assertRaisesRegex(RuntimeError, 'different input'):
                self.app.run_analysis('edema', self.input_path)

    def test_both_input_types_run_all_models_and_keep_result_on_rerun(self):
        for filename, dicom in [('scan.dcm', True), ('scan.jpg', False)]:
            with self.subTest(filename=filename):
                self.st.session_state.clear()
                upload = io.BytesIO(filename.encode())
                upload.name = filename
                self.st.file_uploader.return_value = upload
                self.st.button.return_value = True
                with patch.object(self.app, 'is_dicom', return_value=dicom), patch.object(self.app, 'run_analysis', return_value={'summary': {}}) as run, patch.object(self.app, 'render_results') as render:
                    self.app.main()
                    self.assertEqual(run.call_args.args[0], 'all')
                    render.assert_called_once()
                    self.st.button.return_value = False
                    self.app.main()
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(render.call_count, 2)

    def test_failure_clears_old_result(self):
        upload = io.BytesIO(b'jpg bytes')
        upload.name = 'scan.jpg'
        self.st.file_uploader.return_value = upload
        self.st.button.return_value = True
        self.st.session_state['analysis_result'] = {'key': ('old', 'scan.jpg', 'all'), 'data': {}}
        with patch.object(self.app, 'is_dicom', return_value=False), patch.object(self.app, 'run_analysis', side_effect=RuntimeError('bad CT image')) as run:
            self.app.main()
            self.assertEqual(run.call_args.args[0], 'all')
            self.st.radio.assert_not_called()
            self.st.error.assert_called_once_with('bad CT image')
            self.assertNotIn('analysis_result', self.st.session_state)
            status = self.st.status.return_value.__enter__.return_value
            status.update.assert_called_once_with(label='Analysis failed', state='error')

    def test_image_grid_keeps_same_width_and_preserves_aspect_ratio(self):
        path = self.app.ROOT / 'tall.png'
        Image.new('L', (80, 160), 255).save(path)
        self.app.image_grid([('CT', 'Caption', str(path))] * 5)
        self.assertEqual([call.args[0] for call in self.st.columns.call_args_list], [3, 3])
        for call in self.st.image.call_args_list:
            preview = np.asarray(call.args[0])
            self.assertEqual(preview.shape, (320, 320, 3))
            self.assertTrue(np.all(preview[:, :70] == 0))
            self.assertTrue(np.all(preview[:, 90:230] == 255))
        self.assertEqual(self.st.container.call_count, 5)


    def test_processing_view_exposes_all_intermediates_and_stages(self):
        findings = {}
        for key, name in [('edema', 'Edema'), ('bleeding', 'Bleeding'), ('ischemia', 'Ischemia')]:
            findings[key] = {
                'name': name, 'status': 'ok', 'threshold': 0.5, 'region_count': 1,
                'affected_area_percent': 1.0, 'highlighted_area_percent': 0.0,
                'detected': False, 'segmentation_detected': True, 'selection_status': 'not_selected',
                'outputs': {label: key + '_' + label for label in [
                    'heatmap_image', 'probability_image', 'candidate_mask_image', 'candidate_overlay_image']},
            }
        inputs = {key: {'shape': [224, 224, 1], 'dtype': 'float32', 'min': 0, 'max': 1, 'image': key + '_input'}
                  for key in ['classifier', 'edema', 'bleeding', 'ischemia']}
        data = {'input_type': 'image', 'findings': findings, 'model_inputs': inputs,
                'outputs': {'uploaded_original': 'uploaded', 'original_image': 'gray'},
                'classification': {'status': 'ok', 'reason': 'Normal highest', 'probabilities_percent': {'Normal': 60, 'Bleeding': 30, 'Ischemia': 10}}}
        self.st.checkbox.return_value = True
        with patch.object(self.app, 'image_grid') as grid:
            self.app.render_processing_pipeline(data)
        self.assertEqual(len(self.st.expander.call_args_list), 5)
        self.assertTrue(all(call.kwargs.get('expanded') for call in self.st.expander.call_args_list))
        calls = grid.call_args_list
        self.assertEqual(calls[0].args[0][0][2], 'uploaded')
        self.assertEqual(calls[0].args[0][1][2], 'gray')
        self.assertEqual(len(calls[1].args[0]), 4)
        self.assertEqual(calls[2].args[0][1][2], 'bleeding_heatmap_image')
        self.assertEqual(calls[3].args[0][1][2], 'bleeding_candidate_mask_image')
        self.assertEqual(calls[4].args[0][1][2], 'bleeding_candidate_overlay_image')

    def test_final_highlights_and_downloads_precede_processing_details(self):
        from testing.test_reporting import sample_report
        data = sample_report()
        events = []
        self.st.subheader.side_effect = lambda text: events.append(text)
        self.st.download_button.side_effect = lambda *args, **kwargs: events.append(args[0])
        with patch.object(self.app, 'image_grid'), patch.object(self.app, 'render_processing_pipeline', side_effect=lambda data: events.append('pipeline')):
            self.app.render_results(data, source_name='scan.dcm')
        self.assertLess(events.index('Download readable report (.txt)'), events.index('pipeline'))
        self.assertLess(events.index('Final highlighted CT scan'), events.index('pipeline'))
        downloads = self.st.download_button.call_args_list
        self.assertEqual(len(downloads), 2)
        self.assertIn('Flagged findings (2): Edema, Bleeding', downloads[0].args[1])
        self.assertEqual(json.loads(downloads[1].args[1])['summary']['flagged_findings'], ['Edema', 'Bleeding'])
        details = next(call for call in self.st.expander.call_args_list if call.args[0] == 'Processing details and candidate review')
        self.assertFalse(details.kwargs['expanded'])


if __name__ == '__main__':
    unittest.main()
