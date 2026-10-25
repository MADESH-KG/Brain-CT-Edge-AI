"""Consistent finding labels and readable reports for local CT research results."""
from pathlib import Path


CAPABILITY_NOTE = (
    'The current models can flag edema together with bleeding or ischemia. '
    'The stroke classifier selects one type and cannot confirm simultaneous bleeding and ischemia.'
)


def finding_status(finding):
    if finding.get('status') != 'ok':
        return 'Check unavailable'
    if finding.get('detected') is True:
        return 'Region flagged'
    if finding.get('selection_status') == 'unconfirmed':
        return 'Unconfirmed: classifier unavailable'
    if finding.get('segmentation_detected'):
        return 'Candidate only: not selected by classifier'
    return 'No above-threshold region'


def format_pixel_score(score):
    """Avoid rounding a finite score into a claim of absolute certainty."""
    if score is None:
        return 'Unavailable'
    if 0 < score < 0.0001:
        return '<0.01%'
    if 0.9999 < score < 1:
        return '>99.99%'
    return f'{score:.2%}'


def build_text_report(data, source_name=None):
    summary = data.get('summary', {})
    classification = data.get('classification', {})
    findings = data.get('findings', {})
    flagged = summary.get('flagged_findings', [])
    completed = sum(f.get('status') == 'ok' for f in findings.values()) + int(classification.get('status') == 'ok')
    lines = [
        'BRAIN CT EDGE AI - RESEARCH ANALYSIS REPORT',
        '=' * 49,
        f"Input: {source_name or Path(data.get('input_file', 'Unknown')).name}",
        f"Report time (UTC): {data.get('generated_at_utc', 'Not recorded in saved result')}",
        'Scope: One 2D CT slice; not a diagnosis or a full-study assessment.',
        '',
        'SUMMARY',
        f"Result: {summary.get('label', 'Review required')}",
        f"Analysis: {summary.get('status', 'unknown')}; completed checks: {completed}/4",
        f"Review required: {'Yes' if summary.get('needs_review', True) else 'No automated disagreement flag'}",
        f"Flagged findings ({len(flagged)}): {', '.join(flagged) if flagged else 'None'}",
        f"Processing time: {data.get('processing_time_ms', 0) / 1000:.2f} seconds",
        summary.get('reason', ''),
        '',
        'MODEL CAPABILITY', CAPABILITY_NOTE,
        '', 'FINDING DETAILS',
    ]
    for key in ['edema', 'bleeding', 'ischemia']:
        finding = findings.get(key, {'name': key.title(), 'status': 'error', 'reason': 'No result available.'})
        lines.extend(['', f"{finding.get('name', key.title())}: {finding_status(finding)}"])
        if finding.get('status') == 'ok':
            lines.extend([
                f"  Candidate image area: {finding.get('affected_area_percent', 0):.4f}%",
                f"  Final highlighted image area: {finding.get('highlighted_area_percent', 0):.4f}%",
                f"  Candidate regions: {finding.get('region_count', 0)}",
                f"  Peak pixel score: {format_pixel_score(finding.get('max_probability'))}",
                f"  Pixel threshold: {finding.get('threshold', 0):.2f}",
            ])
        lines.append('  ' + finding.get('reason', 'No evidence description available.'))
    lines.extend(['', 'WHOLE-SLICE STROKE CLASSIFICATION'])
    if classification.get('status') == 'ok':
        lines.append(f"Selected class: {classification.get('prediction')}")
        for name, score in classification.get('probabilities_percent', {}).items():
            lines.append(f'  {name}: {score:.2f}% class score')
    lines.append(classification.get('reason', 'Classification unavailable.'))
    lines.extend(['', 'INTERPRETATION AND LIMITATIONS',
                  'Class and pixel scores are model outputs, not measured accuracy or proof of disease.',
                  'A candidate-only region is unconfirmed. Zero final highlighted area does not rule out disease.',
                  'Area percentages include image background; they are not lesion volume.',
                  'Locations refer to displayed image coordinates, not patient left/right.'])
    lines.extend('- ' + limitation for limitation in data.get('limitations', []))
    lines.extend(['', 'Clinical review is required. This research report must not be used as a diagnosis.', ''])
    return '\n'.join(lines)
