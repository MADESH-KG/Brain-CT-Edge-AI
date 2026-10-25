import copy
import json
import unittest

from deployment.combined_inference import final_summary
from deployment.reporting import build_text_report, finding_status, format_pixel_score


def sample_report(selected='Bleeding', edema=True):
    findings = {}
    for key, name in [('edema', 'Edema'), ('bleeding', 'Bleeding'), ('ischemia', 'Ischemia')]:
        accepted = edema if key == 'edema' else selected == name
        findings[key] = {
            'name': name, 'status': 'ok', 'detected': accepted,
            'segmentation_detected': True,
            'selection_status': 'independent' if key == 'edema' else 'selected' if accepted else 'not_selected',
            'affected_area_percent': 0.5, 'highlighted_area_percent': 0.5 if accepted else 0,
            'threshold': 0.3 if key == 'edema' else 0.5,
            'max_probability': 0.999999, 'region_count': 1,
            'reason': 'Saved model evidence.', 'outputs': {},
            'model': f'deployment/{key}.tflite', 'input_size': '224x224' if key == 'edema' else '256x256',
        }
    classification = {'status': 'ok', 'prediction': selected, 'confidence_percent': 80,
                      'probabilities_percent': {name: 80 if name == selected else 10 for name in ['Normal', 'Bleeding', 'Ischemia']},
                      'reason': f'Classifier selected {selected}.'}
    summary = final_summary(findings, classification)
    return {'input_file': '/local/hash_scan.dcm', 'generated_at_utc': '2026-10-25T12:00:00+00:00',
            'findings': findings, 'classification': classification, 'summary': summary,
            'processing_time_ms': 12000, 'limitations': ['One 2D slice only.'],
            'outputs': {}, 'input_type': 'dicom'}


class ReportingTests(unittest.TestCase):
    def test_both_supported_combinations_survive_json_and_text_export(self):
        for selected in ['Bleeding', 'Ischemia']:
            with self.subTest(selected=selected):
                data = json.loads(json.dumps(sample_report(selected)))
                self.assertEqual(data['summary']['flagged_findings'], ['Edema', selected])
                text = build_text_report(data, 'scan.dcm')
                self.assertIn(f'Flagged findings (2): Edema, {selected}', text)
                self.assertIn('Input: scan.dcm', text)
                self.assertNotIn('/local/', text)
                self.assertIn('cannot confirm simultaneous bleeding and ischemia', text)
                other = 'Ischemia' if selected == 'Bleeding' else 'Bleeding'
                self.assertIn(other + ': Candidate only: not selected by classifier', text)

    def test_normal_classifier_with_raw_candidates_is_review_not_three_diagnoses(self):
        data = sample_report('Normal')
        self.assertEqual(data['summary']['flagged_findings'], ['Edema'])
        self.assertTrue(data['summary']['needs_review'])
        text = build_text_report(data)
        self.assertIn('Review required: Yes', text)
        self.assertIn('Flagged findings (1): Edema', text)
        self.assertEqual(text.count(': Candidate only: not selected by classifier'), 2)

    def test_unavailable_model_remains_unknown_in_readable_report(self):
        data = sample_report()
        data['findings']['edema'] = {'name': 'Edema', 'status': 'error', 'detected': None,
                                    'reason': 'Model missing.'}
        data['summary'] = final_summary(data['findings'], data['classification'])
        text = build_text_report(data)
        self.assertIn('Edema: Check unavailable', text)
        self.assertIn('Analysis: partial; completed checks: 3/4', text)
        self.assertIn('Model missing.', text)
        self.assertIn('Review required: Yes', text)

    def test_candidate_report_does_not_treat_zero_final_area_as_absence(self):
        text = build_text_report(sample_report())
        self.assertIn('Candidate image area: 0.5000%', text)
        self.assertIn('Final highlighted image area: 0.0000%', text)
        self.assertIn('Zero final highlighted area does not rule out disease', text)

    def test_export_does_not_modify_result(self):
        data = sample_report()
        expected = copy.deepcopy(data)
        build_text_report(data)
        self.assertEqual(data, expected)

    def test_classifier_failure_is_unconfirmed_not_negative(self):
        finding = {'status': 'ok', 'detected': None, 'segmentation_detected': True,
                   'selection_status': 'unconfirmed'}
        self.assertEqual(finding_status(finding), 'Unconfirmed: classifier unavailable')

    def test_extreme_scores_do_not_round_to_false_certainty(self):
        self.assertEqual(format_pixel_score(0.999999), '>99.99%')
        self.assertEqual(format_pixel_score(0.000001), '<0.01%')
        self.assertEqual(format_pixel_score(0.5), '50.00%')


if __name__ == '__main__':
    unittest.main()
