import json
import subprocess
import sys
import time
from pathlib import Path

import pydicom
import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
INFERENCE = ROOT / "deployment" / "final_inference.py"
DEMO_DIR = ROOT / "deployment" / "demo_outputs"


# ============================================================
# HELPERS
# ============================================================

def is_dicom(path: Path) -> bool:
    if path.suffix.lower() in (".dcm", ".dicom"):
        return True

    try:
        pydicom.dcmread(
            str(path),
            stop_before_pixels=True,
        )
        return True
    except Exception:
        return False


def safe_image(path_value):
    path = ROOT / path_value
    if path.exists():
        return Image.open(path)
    return None


def metric_card(label, value, icon=""):
    return (
        f'<div class="metric-card">'
        f'<div class="metric-icon">{icon}</div>'
        f'<div>'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'</div>'
        f'</div>'
    )


def stage_card(number, title, subtitle, state="done"):
    state_class = {
        "done": "stage-done",
        "active": "stage-active",
        "pending": "stage-pending",
    }.get(state, "stage-done")

    return (
        f'<div class="pipeline-stage {state_class}">'
        f'<div class="pipeline-dot">{number}</div>'
        f'<div>'
        f'<div class="pipeline-title">{title}</div>'
        f'<div class="pipeline-subtitle">{subtitle}</div>'
        f'</div>'
        f'</div>'
    )


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Brain CT Edge AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROFESSIONAL MEDICAL / TECHNICAL THEME
# ============================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    :root {
        --bg: #07111f;
        --panel: rgba(15, 27, 45, 0.82);
        --panel-soft: rgba(20, 34, 54, 0.62);
        --border: rgba(148, 163, 184, 0.15);
        --text: #edf4ff;
        --muted: #91a2bb;
        --cyan: #38bdf8;
        --blue: #60a5fa;
        --violet: #818cf8;
        --green: #34d399;
        --red: #fb7185;
        --amber: #fbbf24;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                circle at 12% 5%,
                rgba(56,189,248,0.15),
                transparent 28%
            ),
            radial-gradient(
                circle at 86% 14%,
                rgba(129,140,248,0.14),
                transparent 30%
            ),
            radial-gradient(
                circle at 52% 100%,
                rgba(14,165,233,0.09),
                transparent 32%
            ),
            linear-gradient(
                135deg,
                #06101d 0%,
                #091625 52%,
                #07111e 100%
            );
        color: var(--text);
    }

    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        pointer-events: none;
        opacity: 0.18;
        background-image:
            linear-gradient(
                rgba(148,163,184,0.05) 1px,
                transparent 1px
            ),
            linear-gradient(
                90deg,
                rgba(148,163,184,0.05) 1px,
                transparent 1px
            );
        background-size: 44px 44px;
        mask-image: linear-gradient(
            to bottom,
            black 0%,
            transparent 90%
        );
    }

    [data-testid="stHeader"] {
        background: rgba(0,0,0,0);
    }

    [data-testid="stSidebar"] {
        background:
            linear-gradient(
                180deg,
                rgba(8,20,35,0.96),
                rgba(7,15,28,0.96)
            );
        border-right: 1px solid var(--border);
    }

    .block-container {
        max-width: 1440px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 30px 32px;
        border: 1px solid rgba(96,165,250,0.16);
        border-radius: 24px;
        background:
            linear-gradient(
                135deg,
                rgba(14,165,233,0.13),
                rgba(99,102,241,0.08)
            ),
            rgba(8,20,35,0.72);
        box-shadow:
            0 25px 60px rgba(0,0,0,0.24);
        margin-bottom: 20px;
    }

    .eyebrow {
        color: #7dd3fc;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1.8px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .hero h1 {
        margin: 0;
        font-size: 42px;
        line-height: 1.05;
        font-weight: 800;
        letter-spacing: -1px;
        background:
            linear-gradient(
                90deg,
                #ecfeff,
                #7dd3fc 45%,
                #a5b4fc
            );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero p {
        margin-top: 12px;
        color: var(--muted);
        font-size: 15px;
        max-width: 860px;
        line-height: 1.7;
    }

    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 9px;
        margin-top: 18px;
    }

    .badge {
        padding: 7px 12px;
        border-radius: 999px;
        background: rgba(56,189,248,0.07);
        border: 1px solid rgba(56,189,248,0.16);
        color: #bae6fd;
        font-size: 11px;
        font-weight: 700;
    }

    .section-title {
        font-size: 23px;
        font-weight: 800;
        margin: 10px 0 4px 0;
        color: var(--text);
    }

    .section-subtitle {
        color: var(--muted);
        font-size: 13px;
        margin-bottom: 16px;
    }

    .glass {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 20px;
        box-shadow: 0 18px 50px rgba(0,0,0,0.18);
    }

    .upload-card {
        padding: 22px;
        border-radius: 18px;
        border: 1px dashed rgba(96,165,250,0.32);
        background:
            linear-gradient(
                135deg,
                rgba(56,189,248,0.055),
                rgba(129,140,248,0.04)
            );
    }

    .pipeline {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 10px;
        margin: 12px 0 20px 0;
    }

    .pipeline-stage {
        position: relative;
        min-height: 92px;
        padding: 14px;
        border: 1px solid var(--border);
        border-radius: 14px;
        background: rgba(255,255,255,0.025);
        display: flex;
        gap: 11px;
        align-items: flex-start;
    }

    .pipeline-stage:not(:last-child)::after {
        content: "→";
        position: absolute;
        right: -18px;
        top: 33px;
        color: #64748b;
        font-weight: 800;
        z-index: 2;
    }

    .pipeline-dot {
        width: 27px;
        height: 27px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        font-size: 11px;
        font-weight: 800;
    }

    .stage-done .pipeline-dot {
        background: linear-gradient(
            135deg,
            var(--cyan),
            var(--violet)
        );
        color: #03111e;
    }

    .stage-active .pipeline-dot {
        background: var(--amber);
        color: #201000;
    }

    .stage-pending .pipeline-dot {
        background: #243247;
        color: #94a3b8;
    }

    .pipeline-title {
        font-size: 12px;
        color: #e2e8f0;
        font-weight: 800;
    }

    .pipeline-subtitle {
        margin-top: 4px;
        font-size: 10.5px;
        line-height: 1.45;
        color: var(--muted);
    }

    .result-banner {
        padding: 22px;
        border-radius: 18px;
        margin: 18px 0;
        border: 1px solid;
        text-align: center;
    }

    .result-positive {
        background: rgba(248,113,113,0.09);
        border-color: rgba(248,113,113,0.28);
    }

    .result-negative {
        background: rgba(52,211,153,0.08);
        border-color: rgba(52,211,153,0.25);
    }

    .result-title {
        font-size: 24px;
        font-weight: 800;
    }

    .result-sub {
        margin-top: 5px;
        color: var(--muted);
        font-size: 12px;
    }

    .metrics {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin: 14px 0;
    }

    .metric-card {
        display: flex;
        gap: 12px;
        align-items: center;
        padding: 15px;
        background: var(--panel-soft);
        border: 1px solid var(--border);
        border-radius: 14px;
    }

    .metric-icon {
        width: 38px;
        height: 38px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(56,189,248,0.09);
        color: #7dd3fc;
        font-size: 18px;
    }

    .metric-label {
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        color: var(--muted);
        font-weight: 700;
    }

    .metric-value {
        font-size: 21px;
        color: var(--text);
        font-weight: 800;
        margin-top: 2px;
    }

    .why-card {
        margin-top: 16px;
        padding: 20px;
        border-radius: 16px;
        background:
            linear-gradient(
                135deg,
                rgba(56,189,248,0.08),
                rgba(129,140,248,0.07)
            );
        border: 1px solid rgba(96,165,250,0.20);
    }

    .why-title {
        color: #bae6fd;
        font-size: 14px;
        font-weight: 800;
        margin-bottom: 7px;
    }

    .why-text {
        color: #d6deea;
        font-size: 13px;
        line-height: 1.65;
    }

    .image-panel {
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 10px;
        background: rgba(255,255,255,0.02);
        height: 100%;
    }

    .image-label {
        color: #e2e8f0;
        font-weight: 800;
        font-size: 12px;
        margin-bottom: 2px;
    }

    .image-caption {
        color: var(--muted);
        font-size: 10px;
        margin-bottom: 8px;
    }

    .disclaimer {
        margin-top: 18px;
        padding: 13px 15px;
        border-radius: 10px;
        background: rgba(148,163,184,0.05);
        border-left: 3px solid #64748b;
        color: #9aa8ba;
        font-size: 11.5px;
        line-height: 1.55;
    }

    .side-card {
        padding: 14px 2px;
    }

    .side-title {
        color: #dbeafe;
        font-size: 13px;
        font-weight: 800;
        margin-bottom: 7px;
    }

    .side-text {
        color: #8fa1b8;
        font-size: 11px;
        line-height: 1.55;
    }

    @media (max-width: 900px) {
        .pipeline {
            grid-template-columns: 1fr;
        }

        .pipeline-stage:not(:last-child)::after {
            display: none;
        }

        .metrics {
            grid-template-columns: repeat(2, 1fr);
        }

        .hero h1 {
            font-size: 34px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="side-card">
            <div class="side-title">SYSTEM</div>
            <div class="side-text">
                Brain CT Edge AI<br>
                Local TFLite inference<br>
                No cloud inference required
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="side-card">
            <div class="side-title">MODELS</div>
            <div class="side-text">
                <b>Stroke</b><br>
                MobileNetV2 · INT8<br><br>
                <b>Edema</b><br>
                MobileNetV3Small + U-Net · V2 · Float32<br><br>
                Input size: 224 × 224
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="side-card">
            <div class="side-title">SUPPORTED INPUTS</div>
            <div class="side-text">
                DICOM → Stroke analysis<br>
                JPG / PNG → Edema segmentation
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Edge AI · Medical Imaging Research</div>
        <h1>🧠 Brain CT Edge AI</h1>
        <p>
            A local, lightweight brain CT analysis interface that exposes
            the complete processing flow — from image preparation and
            segmentation to the final model output and evidence behind it.
        </p>
        <div class="badge-row">
            <span class="badge">MobileNetV2 · Stroke · INT8</span>
            <span class="badge">MobileNetV3Small + U-Net · Edema · V2</span>
            <span class="badge">TensorFlow Lite</span>
            <span class="badge">Raspberry Pi Ready</span>
            <span class="badge">Local / Offline Inference</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">Scan Analysis</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-subtitle">'
    'Upload a brain CT file to start the analysis pipeline.'
    '</div>',
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Upload Brain CT scan",
    type=[
        "dcm",
        "dicom",
        "jpg",
        "jpeg",
        "png",
    ],
)


if uploaded:
    upload_dir = (
        ROOT
        / "deployment"
        / "demo_uploads"
    )

    upload_dir.mkdir(
        exist_ok=True
    )

    input_path = (
        upload_dir
        / uploaded.name
    )

    input_path.write_bytes(
        uploaded.getbuffer()
    )

    file_is_dicom = is_dicom(
        input_path
    )

    file_type = (
        "DICOM"
        if file_is_dicom
        else "CT image"
    )

    st.markdown(
        f"""
        <div class="glass">
            <b>Loaded file:</b> {uploaded.name}
            &nbsp;&nbsp;·&nbsp;&nbsp;
            <b>Detected input:</b> {file_type}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    if st.button(
        "🔍  START AI ANALYSIS",
        type="primary",
        use_container_width=True,
    ):

        # ----------------------------------------------------
        # DICOM / STROKE
        # ----------------------------------------------------

        if file_is_dicom:
            status = st.status(
                "Running DICOM analysis...",
                expanded=True,
            )

            status.write(
                "① Reading DICOM pixel data"
            )
            time.sleep(0.2)

            status.write(
                "② Converting pixel values to Hounsfield Units"
            )
            time.sleep(0.2)

            status.write(
                "③ Applying brain CT window C40 / W120"
            )
            time.sleep(0.2)

            status.write(
                "④ Running MobileNetV2 INT8 classifier"
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(INFERENCE),
                    "stroke",
                    str(input_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )

            status.update(
                label="Analysis complete",
                state="complete",
                expanded=False,
            )

            if result.returncode != 0:
                st.error(
                    "Inference failed."
                )
                st.code(
                    result.stderr
                )
            else:
                result_file = (
                    DEMO_DIR
                    / f"{input_path.stem}_stroke_result.json"
                )

                if result_file.exists():
                    data = json.loads(
                        result_file.read_text()
                    )

                    prediction = data[
                        "prediction"
                    ]

                    confidence = data[
                        "confidence_percent"
                    ]

                    st.markdown(
                        '<div class="section-title">'
                        'Processing Pipeline'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        '<div class="pipeline">'
                        + stage_card(
                            "1",
                            "Raw DICOM",
                            "Original slice data",
                        )
                        + stage_card(
                            "2",
                            "HU Conversion",
                            "Pixel values → HU",
                        )
                        + stage_card(
                            "3",
                            "Brain Window",
                            "C40 / W120",
                        )
                        + stage_card(
                            "4",
                            "224 × 224",
                            "Model-ready input",
                        )
                        + stage_card(
                            "5",
                            "AI Classification",
                            "MobileNetV2 INT8",
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )

                    col1, col2 = st.columns(2)

                    raw_img = safe_image(
                        data["raw_image"]
                    )
                    windowed_img = safe_image(
                        data["display_image"]
                    )

                    with col1:
                        st.markdown(
                            '<div class="image-panel">'
                            '<div class="image-label">Stage 1 · Raw DICOM</div>'
                            '<div class="image-caption">Before brain-window preprocessing</div>',
                            unsafe_allow_html=True,
                        )

                        if raw_img:
                            st.image(
                                raw_img,
                                use_container_width=True,
                            )

                        st.markdown(
                            '</div>',
                            unsafe_allow_html=True,
                        )

                    with col2:
                        st.markdown(
                            '<div class="image-panel">'
                            '<div class="image-label">Stage 2/3 · Model Input</div>'
                            '<div class="image-caption">Brain-windowed 224 × 224 image</div>',
                            unsafe_allow_html=True,
                        )

                        if windowed_img:
                            st.image(
                                windowed_img,
                                use_container_width=True,
                            )

                        st.markdown(
                            '</div>',
                            unsafe_allow_html=True,
                        )

                    is_normal = (
                        prediction == "Normal"
                    )

                    if is_normal:
                        result_class = "result-negative"
                        result_title = "✅ NORMAL CLASSIFICATION"
                    elif prediction == "Ischemia":
                        result_class = "result-positive"
                        result_title = "⚠️ ISCHEMIA CLASSIFICATION"
                    else:
                        result_class = "result-positive"
                        result_title = "🩸 BLEEDING CLASSIFICATION"

                    st.markdown(
                        f"""
                        <div class="result-banner {result_class}">
                            <div class="result-title">{result_title}</div>
                            <div class="result-sub">
                                Predicted class: {prediction}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        '<div class="metrics">'
                        + metric_card(
                            "Confidence",
                            f"{confidence:.2f}%",
                            "◎",
                        )
                        + metric_card(
                            "Inference",
                            f"{data.get('inference_time_ms', 0):.0f} ms",
                            "⚡",
                        )
                        + metric_card(
                            "Input",
                            "224 × 224",
                            "◫",
                        )
                        + metric_card(
                            "Model",
                            "INT8",
                            "AI",
                        )
                        + '</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f"""
                        <div class="why-card">
                            <div class="why-title">
                                🔎 Why did the model produce this result?
                            </div>
                            <div class="why-text">
                                {data.get("reason", "No explanation was generated.")}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        '<div class="section-title">'
                        'Class Probability Profile'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                    for label, value in data[
                        "probabilities_percent"
                    ].items():
                        st.markdown(
                            f"**{label}** · {value:.2f}%"
                        )
                        st.progress(
                            float(value) / 100.0
                        )

                    st.download_button(
                        "⬇️ Download JSON Report",
                        result_file.read_bytes(),
                        file_name=result_file.name,
                        mime="application/json",
                        use_container_width=True,
                    )

                    st.markdown(
                        '<div class="disclaimer">'
                        '⚠ This is an AI-assisted research/screening system. '
                        'The explanation describes model output and does not '
                        'establish a medical diagnosis or causal explanation.'
                        '</div>',
                        unsafe_allow_html=True,
                    )

        # ----------------------------------------------------
        # IMAGE / EDEMA
        # ----------------------------------------------------

        else:
            status = st.status(
                "Running edema segmentation...",
                expanded=True,
            )

            status.write(
                "① Validating CT image representation"
            )
            time.sleep(0.2)

            status.write(
                "② Converting to grayscale and resizing to 224 × 224"
            )
            time.sleep(0.2)

            status.write(
                "③ Running MobileNetV3Small + U-Net segmentation"
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(INFERENCE),
                    "edema",
                    str(input_path),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )

            status.write(
                "④ Generating probability map, binary mask and overlay"
            )
            status.update(
                label="Segmentation complete",
                state="complete",
                expanded=False,
            )

            if result.returncode != 0:
                st.error(
                    "Edema inference failed."
                )
                st.code(
                    result.stderr
                )
            else:
                result_file = (
                    DEMO_DIR
                    / f"{input_path.stem}_edema_result.json"
                )

                if result_file.exists():
                    data = json.loads(
                        result_file.read_text()
                    )

                    detected = data[
                        "edema_detected"
                    ]

                    affected_pct = data.get(
                        "affected_area_percent",
                        0.0,
                    )

                    st.markdown(
                        '<div class="section-title">'
                        'Edema Segmentation Pipeline'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        '<div class="pipeline">'
                        + stage_card(
                            "1",
                            "Original CT",
                            "Uploaded image",
                        )
                        + stage_card(
                            "2",
                            "Preprocessing",
                            "Grayscale + 224 × 224",
                        )
                        + stage_card(
                            "3",
                            "Probability",
                            "Pixel-level model output",
                        )
                        + stage_card(
                            "4",
                            "Segmentation",
                            "Thresholded mask",
                        )
                        + stage_card(
                            "5",
                            "Affected Area",
                            "Highlighted on CT",
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )

                    image_specs = [
                        (
                            "Original CT",
                            "Uploaded image",
                            data["outputs"].get(
                                "original_image"
                            ),
                        ),
                        (
                            "Preprocessed CT",
                            "224 × 224 grayscale model input",
                            data["outputs"].get(
                                "preprocessed_image"
                            ),
                        ),
                        (
                            "Probability Heatmap",
                            "Model confidence distribution",
                            data["outputs"].get(
                                "heatmap_image"
                            ),
                        ),
                        (
                            "Binary Segmentation",
                            f"Threshold = {data['threshold']:.2f}",
                            data["outputs"].get(
                                "mask_image"
                            ),
                        ),
                        (
                            "Affected Area",
                            "Predicted region highlighted",
                            data["outputs"].get(
                                "overlay_image"
                            ),
                        ),
                    ]

                    first = st.columns(3)

                    for column, (
                        title,
                        caption,
                        path,
                    ) in zip(
                        first,
                        image_specs[:3],
                    ):
                        with column:
                            st.markdown(
                                f"""
                                <div class="image-panel">
                                    <div class="image-label">
                                        {title}
                                    </div>
                                    <div class="image-caption">
                                        {caption}
                                    </div>
                                """,
                                unsafe_allow_html=True,
                            )

                            img = safe_image(
                                path
                            )

                            if img:
                                st.image(
                                    img,
                                    use_container_width=True,
                                )

                            st.markdown(
                                "</div>",
                                unsafe_allow_html=True,
                            )

                    second = st.columns(2)

                    for column, (
                        title,
                        caption,
                        path,
                    ) in zip(
                        second,
                        image_specs[3:],
                    ):
                        with column:
                            st.markdown(
                                f"""
                                <div class="image-panel">
                                    <div class="image-label">
                                        {title}
                                    </div>
                                    <div class="image-caption">
                                        {caption}
                                    </div>
                                """,
                                unsafe_allow_html=True,
                            )

                            img = safe_image(
                                path
                            )

                            if img:
                                st.image(
                                    img,
                                    use_container_width=True,
                                )

                            st.markdown(
                                "</div>",
                                unsafe_allow_html=True,
                            )

                    if detected:
                        result_class = "result-positive"
                        result_title = "🔴 EDEMA REGION DETECTED"
                    else:
                        result_class = "result-negative"
                        result_title = "✅ NO ABOVE-THRESHOLD REGION"

                    st.markdown(
                        f"""
                        <div class="result-banner {result_class}">
                            <div class="result-title">
                                {result_title}
                            </div>
                            <div class="result-sub">
                                Segmentation result from the V2 deployment model
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        '<div class="metrics">'
                        + metric_card(
                            "Affected Area",
                            f"{affected_pct:.2f}%",
                            "◈",
                        )
                        + metric_card(
                            "Max Probability",
                            f"{data.get('max_probability', 0) * 100:.2f}%",
                            "◉",
                        )
                        + metric_card(
                            "Threshold",
                            f"{data['threshold']:.2f}",
                            "⊙",
                        )
                        + metric_card(
                            "Inference",
                            f"{data.get('inference_time_ms', 0):.0f} ms",
                            "⚡",
                        )
                        + '</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f"""
                        <div class="why-card">
                            <div class="why-title">
                                🔎 Why did the model produce this result?
                            </div>
                            <div class="why-text">
                                {data.get("reason", "No explanation was generated.")}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.download_button(
                        "⬇️ Download JSON Report",
                        result_file.read_bytes(),
                        file_name=result_file.name,
                        mime="application/json",
                        use_container_width=True,
                    )

                    st.markdown(
                        '<div class="disclaimer">'
                        '⚠ The highlighted region represents the model\'s '
                        'segmentation output. It is not proof of a clinical '
                        'diagnosis or a statement of disease cause. Clinical '
                        'confirmation is required.'
                        '</div>',
                        unsafe_allow_html=True,
                    )
