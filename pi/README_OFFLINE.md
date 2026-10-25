# Brain CT Edge AI: Raspberry Pi 3 Model B offline bundle

This bundle includes the current blue Streamlit UI, all processing views,
classifier, edema segmentation, bleeding segmentation and ischemia segmentation.
All four models are local TFLite files. TensorFlow/Keras is not required on the Pi.
Interpreters run sequentially and are released between models.

## Target and prerequisites

- Raspberry Pi 3 Model B running a 64-bit Linux OS (uname -m: aarch64).
- Python 3.11 with venv/ensurepip support already installed.
- glibc 2.28 or newer; this bundle is not for 32-bit armv7l or a different Python ABI.
- A functioning OS, storage, local display/browser or local LAN browser.
- This Python 3.11 bundle is a separate target. The verified current Pi uses Python 3.13; see README_OFFLINE_PY313.md in the source repository.

Do not copy a Windows virtual environment onto the Pi. The wheelhouse contains
ARM64 Python 3.11 dependencies and the installer rejects incompatible platforms.
The OS and Python/venv prerequisites must be prepared before disconnecting.

## Install without internet

Transfer this complete extracted directory to the Pi using USB/SD/local LAN.
From its directory:

```bash
bash setup_offline.sh
bash run_offline.sh
```

Installation uses pip --no-index and the bundled wheels, with hashes checked.
No apt update, package download, model download, Google fonts or cloud inference
is used. Streamlit usage statistics are disabled.

Open http://localhost:8501 on the Pi, or http://PI_LOCAL_IP:8501 from a browser
on the same local network. Internet is not required. Using a second device's
browser leaves more of the Pi's 1 GB RAM available for inference.

## Test the actual device

The installer runs a self-test with Python socket/DNS calls blocked. It writes
pi-self-test.json with the Pi architecture, wall time, peak process memory and
results. This tests the model process, not browser memory or clinical accuracy.
To repeat it:

```bash
BRAINCT_REQUIRE_LITE_RUNTIME=1 .venv/bin/python pi/check_device.py --self-test
```

Keep pi-self-test.json for hardware verification. No Pi latency or peak-memory
number is claimed until this runs on the actual Pi.

## Why the classifier changed

The previous stroke INT8 export predicted Normal 64.45% on dataset-labeled
Bleeding sample 10049.dcm. The original Keras model predicted Bleeding 78.80%.
A balanced 60-image validation diagnostic scored 86.67% for Keras and 73.33%
for the INT8 export. This bundle uses a Float32 export of the original weights;
it does not retrain or relabel the model. See VALIDATION.json for export parity.
These are diagnostic sample results, not clinical accuracy certification.

Edema remains a separate model, threshold 0.30. Bleeding/ischemia segmentation
thresholds remain 0.50. Stroke class selection and candidate-mask review are
unchanged. More than one abnormality can coexist; the single-class stroke
classifier cannot establish simultaneous bleeding and ischemia diagnoses.
Disagreement or unavailable models must remain Review required, not Normal.

Current limitations include dataset-dependent model accuracy, experimental
DICOM edema performance, and unsupported compressed DICOM transfer syntaxes
without additional decoder packages. Errors are shown rather than classified
as Normal. Validation on independent patient data is still required.
