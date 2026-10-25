from html import escape
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pydicom
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from deployment.reporting import CAPABILITY_NOTE, build_text_report, finding_status, format_pixel_score

INFERENCE = ROOT / "deployment" / "edge_inference.py"
DEMO_DIR = ROOT / "deployment" / "demo_outputs"


def is_dicom(path):
    if path.suffix.lower() in (".dcm", ".dicom"):
        return True
    try:
        pydicom.dcmread(str(path), stop_before_pixels=True)
        return True
    except Exception:
        return False


def run_analysis(task, input_path):
    """Read only a successful run's report and surface stdout CLI errors too."""
    result = subprocess.run(
        [sys.executable, str(INFERENCE), task, str(input_path)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    if result.returncode:
        details = "\n".join(
            part.strip() for part in (result.stdout, result.stderr) if part.strip()
        )
        raise RuntimeError(details or "Inference exited without an error message.")
    report = DEMO_DIR / f"{input_path.stem}_{task}_result.json"
    if not report.is_file():
        raise RuntimeError("Inference finished without producing a result report.")
    data = json.loads(report.read_text(encoding="utf-8"))
    if Path(data["input_file"]).resolve() != input_path.resolve():
        raise RuntimeError("The result report belongs to a different input file.")
    return data


def image_grid(specs, columns=3):
    """Use native containers and equal-width rows with a fixed display canvas."""
    if not specs:
        return
    width = min(columns, len(specs))
    for offset in range(0, len(specs), width):
        row = st.columns(width)
        for column, (title, caption, path_value) in zip(row, specs[offset:offset + width]):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    if path_value and (ROOT / path_value).is_file():
                        with Image.open(ROOT / path_value) as source:
                            preview = ImageOps.pad(
                                source.convert("RGB"), (320, 320),
                                method=Image.Resampling.BILINEAR, color="black",
                            )
                        st.image(preview, width=360)
                    else:
                        st.caption("Image unavailable")
                    st.caption(caption)


def apply_blue_theme():
    st.markdown('''
    <style>
    .stApp {background: #eef4ff; color: #102b50;}
    [data-testid="stHeader"] {background: transparent; pointer-events: none;}
    [data-testid="stHeader"] button {pointer-events: auto;}
    [data-testid="stAppDeployButton"], .stDeployButton {display: none;}
    [data-testid="stSidebar"] {background: #102e59; color: #e7efff;}
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span {color: #e7efff;}
    .block-container {max-width: 1380px; padding-top: 3.5rem;}
    .blue-hero {padding: 2.2rem 2.5rem; border-radius: 24px; margin-bottom: 1.5rem;
        color: white; background: linear-gradient(120deg,#123d84 0%,#2563eb 62%,#0284c7 100%);
        box-shadow: 0 16px 36px rgba(30,64,175,.16);}
    .blue-hero h1 {color: white; font-size: clamp(1.8rem,4vw,2.8rem); padding: .3rem 0;}
    .blue-hero p {color: #e0edff; max-width: 760px; margin: .5rem 0; line-height: 1.7;}
    .hero-tag {font-size: .72rem; font-weight: 700; letter-spacing: .15em; color:#bfdbfe;}
    .hero-chips {display:flex; flex-wrap:wrap; gap:.6rem; margin-top:1.1rem;}
    .hero-chips span {font-size:.75rem; border:1px solid #93c5fd66; border-radius:100px;
        padding:.3rem .8rem; background:#ffffff14; color:white;}
    .workflow-step {padding: 1rem 1.1rem; background: #fff; border: 1px solid #d6e4ff;
        border-radius: 14px; color: #1e40af; margin-bottom: 1rem; font-size:.88rem;}
    .workflow-step strong {display:block; color:#123d84; margin-bottom:.2rem;}
    [data-testid="stFileUploader"] {padding: .5rem; border-radius:16px; background:#fff;}
    [data-testid="stFileUploaderDropzone"] {background:#f5f9ff; border:1px dashed #7daaff;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-color: #d6e4ff !important; border-radius:16px;}
    [data-testid="stMetric"] {background:#fff; border:1px solid #d6e4ff; border-radius:14px; padding:.85rem;}
    [data-testid="stMetricValue"] {color: #1647a4; font-size:1.55rem;}
    [data-testid="stImage"] {margin-inline: auto; max-width:100%;}
    [data-testid="stBaseButton-primary"] {background:linear-gradient(100deg,#1d4ed8,#0284c7);
        border:0; border-radius:12px; min-height:3rem; font-weight:700;}
    .finding-name {font-weight:750; font-size:1.12rem; margin-bottom:.4rem; color:#102b50;}
    .colour-dot {display:inline-block; width:.7rem; height:.7rem; border-radius:50%; margin-right:.5rem;}
    .result-heading {background:#fff; border:1px solid #bcd3fc; border-left:5px solid #2563eb;
        border-radius:14px; padding:1.2rem 1.4rem; margin:.8rem 0 1.2rem;}
    .result-heading h3 {margin:0; padding:0; color:#123d84; overflow-wrap:anywhere;}
    .result-heading p {margin:.5rem 0 0; color:#355579; line-height:1.6;}
    @media(max-width:700px) {.blue-hero {padding:1.4rem;} .block-container {padding-top:1rem;}}
    </style>
    ''', unsafe_allow_html=True)


def render_processing_pipeline(data):
    """Show saved intermediate arrays rather than simulated processing stages."""
    findings = data['findings']
    inputs = data.get('model_inputs', {})
    metadata = data.get('preprocessing', {})
    dicom = data.get('input_type') == 'dicom'
    st.subheader('Analysis process')
    st.caption('Original scan -> preprocessing -> probability maps -> segmentation -> class selection -> final highlights')

    with st.expander('1 | Original scan and grayscale preparation', expanded=True):
        image_grid([
            ('Original scan', 'Stored DICOM pixels scaled for display only' if dicom else 'Uploaded image before grayscale conversion', data['outputs'].get('uploaded_original')),
            ('Brain-windowed CT' if dicom else 'Grayscale CT', 'HU conversion and brain window C40 / W120' if dicom else 'Grayscale conversion without cropping, flipping, or rotation', data['outputs'].get('original_image')),
        ])
        if dicom and 'hu_min' in metadata:
            st.write(
                f"HU = stored pixel * {metadata['rescale_slope']:g} + {metadata['rescale_intercept']:g}. "
                f"HU range: {metadata['hu_min']:.1f} to {metadata['hu_max']:.1f}."
            )
        st.caption('The original DICOM display is not a model input; windowing and normalization happen before inference.' if dicom else 'The uploaded image is converted to grayscale and resized separately for each model.')

    with st.expander('2 | Preprocessing and exact model inputs', expanded=True):
        if not inputs:
            st.info('This saved result has no preprocessing previews. Select Analyse CT scan again to generate the complete workflow.')
        else:
            labels = {'classifier': 'Stroke classifier', 'edema': 'Edema segmenter', 'bleeding': 'Bleeding segmenter', 'ischemia': 'Ischemia segmenter'}
            specs, rows = [], []
            for key, label in labels.items():
                value = inputs.get(key)
                if value:
                    specs.append((label, f"Shape: {' x '.join(map(str, value['shape']))} | {value['dtype']} | normalized to [0, 1]", value['image']))
                    rows.append({'Model input': label, 'Tensor shape': str(value['shape']), 'Type': value['dtype'], 'Minimum': value['min'], 'Maximum': value['max']})
                else:
                    st.caption(f'{label}: no input preview was captured for this check.')
            image_grid(specs, columns=2)
            st.dataframe(rows, hide_index=True, width='stretch')
        st.caption('Previews scale normalized arrays back to display brightness. The recorded values are the per-image model inputs; one batch dimension is added for inference.')
        if dicom:
            st.write('Stroke models use brain window C40/W120.')
            if 'edema_window_center' in metadata and 'edema_window_width' in metadata:
                st.write(f"Edema model window for this run: C{metadata['edema_window_center']:g}/W{metadata['edema_window_width']:g}.")
            else:
                st.caption('The edema DICOM window was not recorded for this run.')
        else:
            st.write('Classifier: area resize to 224 x 224 RGB. Edema: Pillow bilinear resize to 224 x 224 grayscale. Stroke segmentation: Half-pixel bilinear resize to 256 x 256 grayscale.')

    with st.expander('3 | Model probability maps', expanded=True):
        heatmaps = st.checkbox('Show colour heatmaps', value=True, key='workflow_heatmaps')
        specs = []
        for key, finding in findings.items():
            outputs = finding.get('outputs', {})
            path = outputs.get('heatmap_image') if heatmaps else outputs.get('probability_image')
            if not path:
                path = outputs.get('probability_image')
            specs.append((finding['name'], 'Model pixel scores before thresholding; not a lesion diagnosis', path))
        image_grid(specs)
        st.caption('Colour scale: blue near 0, green/yellow near 0.5, red near 1. In grayscale, brighter means higher score. A high peak pixel score does not measure detection accuracy.')

    with st.expander('4 | Segmentation before class selection', expanded=True):
        specs = []
        for key, finding in findings.items():
            outputs = finding.get('outputs', {})
            threshold = finding.get('threshold')
            caption = f"White = pixel score >= {threshold:.2f}; {finding.get('region_count', 0)} candidate region(s)" if threshold is not None else 'Model check unavailable'
            specs.append((finding['name'] + ' candidate mask', caption, outputs.get('candidate_mask_image')))
        image_grid(specs)
        st.caption('These are raw model candidate masks. Stroke candidates still need class selection; they are not automatically final findings.')

    with st.expander('5 | Classification and candidate review', expanded=True):
        classification = data['classification']
        st.write(classification['reason'])
        if classification['status'] == 'ok':
            st.dataframe([{'Stroke class': name, 'Class score (%)': round(score, 2)}
                          for name, score in classification['probabilities_percent'].items()], hide_index=True, width='stretch')
        candidates = []
        for key, finding in findings.items():
            decision = finding_status(finding)
            candidates.append({'Finding': finding['name'], 'Candidate area (%)': finding.get('affected_area_percent'),
                               'Final highlighted area (%)': finding.get('highlighted_area_percent'), 'Decision': decision})
        st.dataframe(candidates, hide_index=True, width='stretch')
        image_grid([(finding['name'] + ' raw candidate overlay',
                     finding_status(finding) + '; this view shows the raw segmentation before selection.',
                     finding.get('outputs', {}).get('candidate_overlay_image')) for finding in findings.values()])
        st.caption('Edema is evaluated independently. The stroke classifier selects one stroke type; the matching segmenter supplies its final highlight. Candidate masks are preserved here even when not selected.')


def render_results(data, source_name=None):
    summary = data['summary']
    findings = data['findings']
    st.subheader('AI result and review status')
    heading = summary['label']
    if summary.get('needs_review') and not heading.startswith('Review required'):
        heading = 'Review required | ' + heading
    st.markdown(
        f'<div class="result-heading"><h3>{escape(heading)}</h3>'
        f'<p>{escape(summary["reason"])}</p></div>', unsafe_allow_html=True,
    )
    if summary['status'] == 'partial':
        st.warning('Some checks are unavailable. Review the individual findings; this is an incomplete analysis.')
    elif summary.get('needs_review'):
        st.warning('The models disagree or could not establish a normal pattern. Review the classifier and region maps together.')

    completed = sum(item['status'] == 'ok' for item in findings.values()) + int(data['classification']['status'] == 'ok')
    columns = st.columns(3)
    columns[0].metric('Model checks completed', f'{completed} / 4')
    columns[1].metric('Findings with regions', str(len(summary['flagged_findings'])))
    columns[2].metric('Processing time', f'{data.get("processing_time_ms", 0) / 1000:.2f} s')

    st.caption(CAPABILITY_NOTE)
    report_columns = st.columns(2)
    report_stem = Path(source_name or data.get('input_file', 'scan')).stem
    with report_columns[0]:
        st.download_button('Download readable report (.txt)', build_text_report(data, source_name),
                           file_name=f'{report_stem}_ct_analysis.txt', mime='text/plain', width='stretch', on_click='ignore')
    with report_columns[1]:
        st.download_button('Download full JSON report', json.dumps(data, indent=2),
                           file_name=f'{report_stem}_ct_analysis.json', mime='application/json', width='stretch', on_click='ignore')

    st.subheader('Final highlighted CT scan')
    image_grid([
        ('CT slice', 'DICOM is displayed using a brain window; uploaded images retain their grayscale values.', data['outputs'].get('original_image')),
        ('Accepted regions', 'Amber: edema · Red: bleeding · Violet: ischemia. Candidate-only regions are excluded.', data['outputs'].get('combined_overlay')),
    ])
    st.caption('Highlights are predicted segmentation masks. Areas use each model input grid, including background; image-left/right is not patient-left/right.')

    columns = st.columns(3)
    for column, (key, finding) in zip(columns, findings.items()):
        with column:
            with st.container(border=True):
                colour = finding.get('highlight_color', '#64748b')
                st.markdown(
                    f'<div class="finding-name"><span class="colour-dot" style="background:{escape(colour)}"></span>'
                    f'{escape(finding["name"])}</div>', unsafe_allow_html=True,
                )
                if finding['status'] != 'ok':
                    st.warning('Check unavailable')
                    st.write(finding['reason'])
                else:
                    st.write('**' + finding_status(finding) + '**')
                    st.metric('Final highlighted area', f'{finding.get("highlighted_area_percent", finding["affected_area_percent"]):.3f}%')
                    st.caption(f'Candidate area: {finding["affected_area_percent"]:.3f}% · Candidate regions: {finding["region_count"]}')
                    st.caption(f'Peak pixel score: {format_pixel_score(finding["max_probability"])} · Threshold: {finding["threshold"]:.2f}')

    st.caption('Candidate only means unconfirmed. A 0% final highlight does not rule out that condition. Pixel scores are not diagnostic confidence.')

    with st.expander('Processing details and candidate review', expanded=False):
        render_processing_pipeline(data)

    st.subheader('Why the AI produced these findings')
    for key, finding in findings.items():
        with st.expander(f'{finding["name"]} — model evidence', expanded=finding.get('detected') is True):
            st.write(finding['reason'])
            if finding['status'] == 'ok':
                outputs = finding['outputs']
                st.caption(f'Model: {finding["model"]} · Input: {finding["input_size"]}')

    classification = data['classification']
    with st.expander('Whole-slice stroke classification', expanded=summary.get('needs_review', False)):
        st.write(classification['reason'])
        if classification['status'] == 'ok':
            for name, score in classification['probabilities_percent'].items():
                st.write(f'{name}: {score:.2f}%')
                st.progress(min(1.0, max(0.0, score / 100)))
    st.caption('Pixel and class scores describe model output; they are not accuracy measurements or a clinical explanation of disease cause.')
    with st.expander('Input compatibility and interpretation'):
        for limitation in data.get('limitations', []):
            st.write(f'• {limitation}')


def main():
    st.set_page_config(page_title='Brain CT Edge AI', page_icon='🧠', layout='wide', initial_sidebar_state='collapsed')
    apply_blue_theme()
    with st.sidebar:
        st.header('Brain CT Edge AI')
        st.caption('SINGLE-SCAN ANALYSIS')
        st.markdown('**One upload. Four model checks.**\n\nEdema segmentation\n\nBleeding segmentation\n\nIschemia segmentation\n\nNormal / stroke classification')
        st.divider()
        st.caption('DICOM · JPG · PNG')
        st.caption('All processing stays on your device.')
        st.caption('Research preview · one 2D CT slice')
        st.caption(CAPABILITY_NOTE)
    st.markdown('''
    <div class="blue-hero">
        <div class="hero-tag">LOCAL INTELLIGENCE · CLEARER INSIGHT</div>
        <h1>Brain CT Edge AI</h1>
        <p>Explore your CT slice with a unified analysis of edema, bleeding,
        and ischemia — with highlighted regions and evidence behind every finding.</p>
        <div class="hero-chips"><span>Region highlighting</span><span>Model evidence</span>
        <span>Local inference</span></div>
    </div>
    ''', unsafe_allow_html=True)
    for column, title, description in zip(
        st.columns(3), ['01 · Upload', '02 · Analyse', '03 · Understand'],
        ['Choose a DICOM or grayscale CT image.', 'Run all four model checks together.', 'View regions, scores, and explanations.'],
    ):
        with column:
            st.markdown(f'<div class="workflow-step"><strong>{title}</strong>{description}</div>', unsafe_allow_html=True)

    st.subheader('Upload your CT scan')
    st.caption('One slice per analysis. Edema may coexist with one classifier-selected stroke finding.')
    uploaded = st.file_uploader('Brain CT slice', type=['dcm', 'dicom', 'jpg', 'jpeg', 'png'])
    if uploaded is None:
        st.session_state.pop('analysis_result', None)
        return
    content = bytes(uploaded.getbuffer())
    digest = hashlib.sha256(content).hexdigest()[:20]
    filename = Path(uploaded.name).name
    upload_dir = ROOT / 'deployment' / 'demo_uploads'
    upload_dir.mkdir(parents=True, exist_ok=True)
    input_path = upload_dir / f'{digest}_{filename}'
    if not input_path.exists() or input_path.read_bytes() != content:
        input_path.write_bytes(content)
    st.caption(f'Loaded: {filename} · {"DICOM" if is_dicom(input_path) else "Image"} · All four checks will run')
    result_key = (digest, filename, 'all-v4-reports')
    previous = st.session_state.get('analysis_result')
    if previous and previous['key'] != result_key:
        st.session_state.pop('analysis_result', None)

    if st.button('Analyse CT scan', type='primary', width='stretch'):
        st.session_state.pop('analysis_result', None)
        with st.status('Analysing your CT slice...', expanded=True) as status:
            st.write('Running edema, bleeding, ischemia, and whole-slice classification checks.')
            try:
                data = run_analysis('all', input_path)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                status.update(label='Analysis failed', state='error')
                st.error(str(exc))
            else:
                st.session_state['analysis_result'] = {'key': result_key, 'data': data}
                if data.get('summary', {}).get('status') == 'partial':
                    status.update(label='Analysis finished with unavailable checks', state='error', expanded=False)
                elif data.get('summary', {}).get('needs_review'):
                    status.update(label='Analysis finished · review required', state='complete', expanded=False)
                else:
                    status.update(label='Analysis complete', state='complete', expanded=False)

    result = st.session_state.get('analysis_result')
    if result and result['key'] == result_key:
        data = result['data']
        render_results(data, source_name=filename)
        st.caption('AI research output for this slice. Clinical review is required to establish a diagnosis.')


if __name__ == '__main__':
    main()
