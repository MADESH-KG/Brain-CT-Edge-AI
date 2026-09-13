import json
import subprocess
import sys
from pathlib import Path

import pydicom
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INFERENCE = ROOT / "deployment" / "final_inference.py"
DEMO_DIR = ROOT / "deployment" / "demo_outputs"


def is_dicom(path: Path) -> bool:
    """Detect DICOM by extension first, then by trying to actually read it."""
    if path.suffix.lower() in (".dcm", ".dicom"):
        return True
    try:
        pydicom.dcmread(str(path), stop_before_pixels=True)
        return True
    except Exception:
        return False


st.set_page_config(page_title="Brain CT Edge AI", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
    .title { text-align:center; font-size:42px; font-weight:700; }
    .subtitle { text-align:center; font-size:18px; color:#666; margin-bottom:30px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="title">🧠 Brain CT Edge AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload a brain CT scan — DICOM or image — for automatic analysis</div>',
    unsafe_allow_html=True,
)

st.info(
    "Upload a **DICOM (.dcm)** file for Stroke analysis, or a **PHE-SICH-compatible "
    "CT image (.jpg/.png)** for Edema analysis. The system detects the file type "
    "and runs the analysis that is validated for it."
)

uploaded = st.file_uploader(
    "Upload Brain CT scan (DICOM or Image)",
    type=["dcm", "dicom", "jpg", "jpeg", "png"],
)

if uploaded:
    upload_dir = ROOT / "deployment" / "demo_uploads"
    upload_dir.mkdir(exist_ok=True)
    input_path = upload_dir / uploaded.name
    input_path.write_bytes(uploaded.getbuffer())

    file_is_dicom = is_dicom(input_path)
    st.success(f"Loaded: {uploaded.name} — detected as {'DICOM' if file_is_dicom else 'Image'}")

    if st.button("🔍 ANALYZE SCAN", type="primary", use_container_width=True):

        if file_is_dicom:
            # ---------------- STROKE PATH ----------------
            with st.spinner("Running Stroke AI..."):
                result = subprocess.run(
                    [sys.executable, str(INFERENCE), "stroke", str(input_path)],
                    cwd=str(ROOT), capture_output=True, text=True,
                )

            if result.returncode != 0:
                st.error("Inference failed.")
                st.code(result.stderr)
            else:
                result_file = DEMO_DIR / f"{input_path.stem}_stroke_result.json"
                image_file = DEMO_DIR / f"{input_path.stem}_ct.png"

                if result_file.exists():
                    data = json.loads(result_file.read_text())
                    st.markdown("---")
                    st.header("Stroke Analysis Report")

                    col1, col2 = st.columns(2)
                    with col1:
                        if image_file.exists():
                            st.image(Image.open(image_file), caption="Processed CT Image", width="stretch")
                    with col2:
                        prediction = data["prediction"]
                        confidence = data["confidence_percent"]
                        st.subheader("AI Finding")
                        if prediction == "Normal":
                            st.success("NORMAL")
                        elif prediction == "Ischemia":
                            st.warning("ISCHEMIA DETECTED")
                        else:
                            st.error("BLEEDING DETECTED")
                        st.metric("Confidence", f"{confidence:.2f}%")
                        st.write("Class probabilities")
                        for label, value in data["probabilities_percent"].items():
                            st.write(f"**{label}: {value:.2f}%**")
                            st.progress(float(value) / 100)

                    st.markdown("---")
                    st.subheader("Report")
                    st.write(f"**Input:** {uploaded.name}")
                    st.write(f"**Stroke finding:** {prediction}")
                    st.write(f"**Confidence:** {confidence:.2f}%")
                    st.write(f"**Model test accuracy (reference):** 83.91%")

                    st.info(
                        "ℹ️ Edema analysis was not run for this file. This system's edema "
                        "model is validated only on the PHE-SICH image representation, "
                        "not on raw DICOM input — running it here would not be a scientifically "
                        "validated result."
                    )
                    st.warning(
                        "This is an experimental AI system and is not a substitute "
                        "for interpretation by a qualified medical professional."
                    )

        else:
            # ---------------- EDEMA PATH ----------------
            with st.spinner("Running Edema AI..."):
                result = subprocess.run(
                    [sys.executable, str(INFERENCE), "edema", str(input_path)],
                    cwd=str(ROOT), capture_output=True, text=True,
                )

            if result.returncode != 0:
                st.error("Inference failed.")
                st.code(result.stderr)
            else:
                result_file = DEMO_DIR / f"{input_path.stem}_edema_result.json"

                if result_file.exists():
                    data = json.loads(result_file.read_text())
                    st.markdown("---")
                    st.header("Edema Analysis Report")

                    paths = data["outputs"]
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        p = ROOT / paths["probability_image"]
                        if p.exists():
                            st.image(Image.open(p), caption="Probability Map")
                    with col2:
                        p = ROOT / paths["mask_image"]
                        if p.exists():
                            st.image(Image.open(p), caption="Edema Mask")
                    with col3:
                        p = ROOT / paths["overlay_image"]
                        if p.exists():
                            st.image(Image.open(p), caption="CT + Edema Overlay")

                    st.markdown("---")
                    st.subheader("Report")
                    if data["edema_detected"]:
                        st.error("EDEMA DETECTED")
                    else:
                        st.success("NO EDEMA DETECTED")
                    st.write(f"**Threshold:** {data['threshold']:.2f}")
                    st.write(f"**Model reference performance:** mean patient Dice ≈ 0.333 (moderate/limited)")

                    st.info(
                        "ℹ️ Stroke analysis was not run for this file. This system's stroke "
                        "model is validated only on raw DICOM CT input, not on standalone "
                        "images — running it here would not be a scientifically validated result."
                    )
                    st.warning(
                        "This edema model is validated for the compatible PHE-SICH image "
                        "representation and has limited localization accuracy — it is not a "
                        "substitute for interpretation by a qualified medical professional."
                    )