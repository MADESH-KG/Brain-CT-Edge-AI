# Brain CT Edge AI

**Offline brain CT slice analysis with four local AI models, a blue Streamlit dashboard, and automatic Raspberry Pi TV startup.**

Upload one DICOM, JPG, or PNG CT slice to run a stroke classifier and three segmenters, inspect their inputs and candidate regions, and download a JSON report. Processing runs on the local PC or Raspberry Pi without cloud inference.

> Academic research prototype only. The models make errors and have not undergone independent clinical validation. A model score is not an accuracy measurement or a diagnosis. The app analyzes one 2D slice, not a complete CT examination.

**Updated 25 October 2026:** the current four-model pipeline passed a physical Raspberry Pi 3 Model B test. The app and full-screen TV browser started automatically after a real reboot.

## Contents

- [Interface](#interface)
- [Architecture and models](#architecture-and-models)
- [Preprocessing and decision rules](#preprocessing-and-decision-rules)
- [Run on Windows](#run-on-windows)
- [Raspberry Pi deployment](#raspberry-pi-deployment)
- [CLI and outputs](#cli-and-outputs)
- [Datasets and training](#datasets-and-training)
- [Evaluation and limitations](#evaluation-and-limitations)
- [Verification](#verification)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Report updates and future work](#report-updates-and-future-work)

## Interface

The current app is [`app/brain_ct_app.py`](app/brain_ct_app.py), shared by the PC and Pi.

1. Upload one `.dcm`, `.dicom`, `.jpg`, `.jpeg`, or `.png` CT slice.
2. Select **Analyse CT scan** to run all four checks sequentially.
3. Review overall status, completed checks, processing time, and individual findings.
4. Inspect original/preprocessed images, exact normalized inputs, probability maps, heatmaps, raw masks, classification scores, candidate decisions, and accepted overlays.
5. Use **Download readable report (.txt)** or **Download full JSON report** below the summary. The CLI also saves both formats.

Highlights use amber for edema, red for bleeding, and violet for ischemia; overlapping accepted regions blend colors. Raw stroke candidates remain visible when another class is selected. Partial results and model disagreements remain explicit review states.

Final highlights appear before the optional **Processing details and candidate review** section. Candidate-only regions are explicitly unconfirmed; zero final highlighted area does not rule out a condition. Downloading a report preserves the current view without rerunning analysis.

Current explanations are segmentation maps and descriptions of model evidence. Historical Grad-CAM utilities remain in `gradcam/`; Grad-CAM is not part of the current dashboard.

## Architecture and models

```mermaid
flowchart TD
    A[One CT slice] --> B[Validate and preprocess]
    B --> C[MobileNetV2 stroke classifier]
    B --> D[MobileNetV3Small + U-Net edema segmenter]
    B --> E[U-Net bleeding segmenter]
    B --> F[U-Net ischemia segmenter]
    C --> G[Stroke class selection and candidate review]
    E --> G
    F --> G
    D --> H[Independent edema evidence]
    G --> I[Summary and accepted overlays]
    H --> I
    I --> J[Streamlit dashboard and JSON report]
```

The UI launches [`edge_inference.py`](deployment/edge_inference.py), which calls [`combined_inference.py`](deployment/combined_inference.py). [`edge_runtime.py`](deployment/edge_runtime.py) creates/releases interpreters sequentially to reduce memory use. The Pi uses LiteRT without importing TensorFlow or Keras.

All four active models are **Float32 TFLite exports**, included in this repository. Input shapes below exclude the batch dimension.

| Component | Architecture / input | Output and threshold | File | Size |
|---|---|---|---|---:|
| Stroke classifier | MobileNetV2; `224 × 224 × 3` | Softmax: Normal, Ischemia, Bleeding | [`stroke_mobilenetv2_float32.tflite`](deployment/edge_models/stroke_mobilenetv2_float32.tflite) | 9.10 MiB |
| Edema segmenter | MobileNetV3Small + U-Net V2; `224 × 224 × 1` | Raw logits → sigmoid; `0.30` | [`edema_mobilenetv3_final_float32.tflite`](deployment/edema_mobilenetv3_final_float32.tflite) | 7.62 MiB |
| Bleeding segmenter | Compact U-Net; `256 × 256 × 1` | Sigmoid probabilities; `0.50` | [`stroke_bleeding_segmentation_float32.tflite`](deployment/edge_models/stroke_bleeding_segmentation_float32.tflite) | 7.42 MiB |
| Ischemia segmenter | Compact U-Net; `256 × 256 × 1` | Sigmoid probabilities; `0.50` | [`stroke_ischemia_segmentation_float32.tflite`](deployment/edge_models/stroke_ischemia_segmentation_float32.tflite) | 7.42 MiB |

The older INT8 classifier remains for comparison. Float32 preserves the original model's predictions and improves bleeding recall on the evaluated split, while not improving every aggregate metric. Fingerprints and conversion checks are in the [audit](results/project_audit/REPORT.md) and [export verification](deployment/edge_export_verification.json).

## Preprocessing and decision rules

**DICOM:** read pixels with `pydicom` and apply rescale slope/intercept to obtain Hounsfield Units. Stroke models use brain window center `40`, width `120`. The classifier receives a normalized `224 × 224` image repeated into three channels; stroke segmenters receive normalized `256 × 256` grayscale inputs. Edema uses the first usable DICOM Window Center/Width, falling back to `40/120`, and a normalized `224 × 224` grayscale input.

**JPG/PNG:** edema uses the shared training-compatible Pillow grayscale/bilinear loader. Stroke models receive their respective resized normalized inputs. A simple channel-difference check rejects many color photos/annotated overlays, but cannot establish that an image is a CT scan. JPG/PNG files do not preserve DICOM HU metadata.

**Result rules:**

- Edema is evaluated independently.
- The classifier selects one whole-slice class: Normal, Ischemia, or Bleeding.
- A stroke region is accepted only when the classifier selects its type and the corresponding segmenter produces an above-threshold mask.
- Unselected raw candidates remain available for review; they are not additional confirmed findings.
- **Normal pattern** requires all four checks to succeed, Normal to be selected, and no candidate region from any segmenter.
- Missing checks, class/region disagreement, or an abnormal class without a matching region produce review/partial states.

Edema can coexist with an accepted stroke finding. The single-class classifier cannot establish simultaneous bleeding and ischemia. Image-left/right means displayed coordinates, not patient orientation. Area percentages include image background; they are not lesion volume or clinical severity.

## Run on Windows

The current Windows development environment uses Python 3.11. Inference does not require a GPU.

```powershell
git clone https://github.com/MADESH-KG/Brain-CT-Edge-AI.git
cd Brain-CT-Edge-AI
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app\brain_ct_app.py
```

Open **http://localhost:8501**. Stop the app with `Ctrl+C` in the terminal.

For the existing development folder:

```powershell
cd D:\Brain_CT_Edge_AI
.\venv\Scripts\python.exe -m streamlit run app\brain_ct_app.py
```

`requirements.txt` records the PC environment, including TensorFlow for training/export and the development interpreter fallback. Use separate Pi dependencies on ARM64; do not copy a Windows environment onto the Pi.

## Raspberry Pi deployment

| Item | Verified configuration / result |
|---|---|
| Board | Raspberry Pi 3 Model B, 1 GB class RAM |
| OS / architecture | Debian 13 trixie, 64-bit `aarch64` |
| Python | 3.13.5 |
| Inference | Local LiteRT; one thread; four models run sequentially |
| Display | HDMI TV, Chromium kiosk mode |
| Startup | `brainct-ai.service` and desktop browser autostart; verified after reboot |
| Offline test | Four models completed with socket/DNS calls blocked |
| Sample pipeline time | **18.78 seconds** |
| Peak model-test process RSS | **172.98 MiB** |

Timing is one sample pipeline run, not a throughput guarantee. Peak RSS excludes the complete Streamlit/Chromium/OS footprint. See the [physical-device record](results/device_verification/raspberry_pi3_2026-10-25.json).

### Offline installation

Use `brain_ct_pi3_offline_py313.zip` for the verified Python 3.13 ARM64 target. The delivery includes local ARM64 wheels, hash-pinned requirements, all models, the UI, and a sample image. Prepare/download it while connected and transfer it by USB or LAN. Large delivery archives/wheelhouses are excluded from Git source history.

On the Pi, from the directory containing the archive:

```bash
python3 -m zipfile -e brain_ct_pi3_offline_py313.zip ~/brainct-current
cd ~/brainct-current/brainct-pi3
bash setup_offline.sh
bash run_offline.sh
```

Open **http://localhost:8501** on the Pi or **http://PI_LOCAL_IP:8501** on the same LAN. Find the address using `hostname -I`.

The installer checks architecture, Python ABI, glibc, and bundle hashes, uses pip `--no-index`/`--require-hashes`, and runs a device test. No downloads are needed during prepared offline installation or inference. Streamlit usage telemetry is disabled. The Python 3.13 bundle limits uploads to 10 MiB and slices to 1,048,576 pixels. The older Python 3.11 bundle is a separate ABI target.

See the [offline instructions](pi/README_OFFLINE_PY313.md) and [deployment guide](docs/PI_DEPLOYMENT.md) for source installation, package preparation, TV startup, and recovery.

### Existing deployed device

The current installation is `/home/madesh/brainct-ui-20261025/brainct-pi3`, managed by **`brainct-ai.service`**. Competing `brainct-streamlit.service` and `brainct-web.service` instances were disabled. The old installation and startup settings remain backed up.

```bash
systemctl status brainct-ai.service --no-pager
journalctl -b -u brainct-ai.service --no-pager -n 40
sudo systemctl restart brainct-ai.service
```

At power-on, the service starts the app and the desktop launcher waits for port 8501 before opening Chromium full screen. Another device's browser can reduce Pi display/browser memory use.

## CLI and outputs

Run from the project root:

```powershell
.\venv\Scripts\python.exe deployment\edge_inference.py all "C:\path\to\slice.dcm"
```

On a prepared Pi:

```bash
BRAINCT_REQUIRE_LITE_RUNTIME=1 BRAINCT_THREADS=1 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python deployment/edge_inference.py all /path/to/slice.dcm
```

Reports are saved to `deployment/demo_outputs/<input-stem>_all_result.json` and the matching `.txt` file, with images/arrays under `<input-stem>_combined/`. Reports include a UTC generation timestamp. UI uploads use content-hashed filenames under `deployment/demo_uploads/`.

| Output | Purpose |
|---|---|
| Original/windowed images | Compare uploaded pixels with the processing canvas |
| `*_model_input.npy` and preview PNG | Inspect exact normalized inputs |
| Probability images/heatmaps | Inspect spatial model scores |
| Candidate masks/overlays | Review segmentation before class selection |
| Accepted masks/overlays | Review selected final regions |
| `combined_overlay.png` | Display accepted findings together |
| JSON | Class scores, thresholds, evidence, regions, model paths, review state, preprocessing, timing, output paths |
| Readable text | Summary, multiple flagged findings, candidate-only and unavailable checks, class scores, area statistics, and interpretation limits |

Uploads/reports stay on the host with no automatic deletion policy. LAN access transfers data between that host and the browser. The default app has no authentication, TLS, or role-based access; offline inference alone does not provide these controls.

## Datasets and training

Raw datasets, Keras checkpoints, environments, uploads, and generated medical-image outputs are excluded from new additions. Obtain datasets separately under their original terms.

### Stroke

Scripts use `dataset/stroke_source/Brain_Stroke_CT_Dataset/` with Normal, Ischemia, and Bleeding directories. Classification reads DICOM; segmentation uses PNG images and annotation overlays.

| Classification split | Slices | Normal | Ischemia | Bleeding |
|---|---:|---:|---:|---:|
| Training | 5,320 | 3,542 | 904 | 874 |
| Validation | 665 | 442 | 113 | 110 |
| Test | 665 | 443 | 113 | 109 |

[`prepare_stroke.py`](preprocessing/prepare_stroke.py) creates stratified slice/file splits with seed 42. [`train_stroke.py`](training/train_stroke.py) trains MobileNetV2 with class weighting. Patient independence is not established.

[`prepare_stroke_segmentation.py`](training/prepare_stroke_segmentation.py) derives masks by differencing images against annotation overlays. [`train_stroke_type_segmenters.py`](training/train_stroke_type_segmenters.py) trains separate U-Nets using positive/normal sampling and BCE + Dice loss. The derived masks have not been independently adjudicated.

### Edema

Preparation uses `PHE-SICH-CT-IDS/SubdatasetB_JPG` under `dataset/edema_source/`.

| Split | Slices | Patients |
|---|---:|---:|
| Training | 2,448 | 84 |
| Validation | 527 | 18 |
| Test | 536 | 18 |
| Total | 3,511 | 120 |

Edema manifests have disjoint patient IDs/paths. V2 training uses MobileNetV3Small + U-Net, normalized grayscale input, positive-slice oversampling, and weighted BCE-with-logits + Dice loss. V3/V4/V5 scripts are experiments; they do not change which exported model the app loads.

After restoring datasets, entry points include:

```powershell
python -m preprocessing.prepare_stroke
python -m training.train_stroke
python -m preprocessing.prepare_edema
python -m preprocessing.split_edema_dataset
python -m training.train_edema_segmentation_v2
python -m training.prepare_stroke_segmentation
python -m training.train_stroke_type_segmenters
```

Training/export require development dependencies and original inputs. Some research scripts retain Windows-oriented paths. Training may fetch ImageNet weights; the offline guarantee applies to prepared inference deployments, not first-time training/downloads.

## Evaluation and limitations

Results come from the saved [component audit](results/project_audit/REPORT.md) and [summary](results/project_audit/summary.json). Accuracy and segmentation Dice measure different things.

| Component | Split / samples | Metric | Result |
|---|---|---|---:|
| Float32 stroke classifier | 665 test slices | Accuracy | **83.91%** |
| Float32 stroke classifier | Same split | Balanced accuracy | **82.48%** |
| Bleeding classification | 109 bleeding test slices | Recall | **79.82%** |
| Edema raw segmenter | 108 positive / 536 total test | Positive-image mean Dice / IoU | **0.270 / 0.175** |
| Bleeding raw segmenter | 179 positive / 998 total validation | Positive-image mean Dice / IoU | **0.766 / 0.668** |
| Ischemia raw segmenter | 174 positive / 998 total validation | Positive-image mean Dice / IoU | **0.605 / 0.488** |

Previous INT8 results on the same classifier split were 84.36% accuracy, 76.70% balanced accuracy, and 55.05% bleeding recall. Float32 improves balanced accuracy/bleeding recall while overall accuracy is slightly lower.

Current confusion matrix, with reference labels as rows:

| Reference / predicted | Normal | Ischemia | Bleeding |
|---|---:|---:|---:|
| Normal | 378 | 51 | 14 |
| Ischemia | 8 | 93 | 12 |
| Bleeding | 7 | 15 | 87 |

![Classifier comparison on the existing test split](results/project_audit/stroke_confusion_comparison.png)

**There is no independently established combined-system accuracy.**

- 558/665 classifier test slices appeared in stroke segmenter training through PNG representations.
- Pixel hashing found duplicate groups across stroke splits. No usable patient/study/series grouping fields were found in the audited 6,650 DICOM files.
- Edema localization remains weak: 102/108 positive test slices produced some mask, but only 83/108 had any reference overlap. A nonempty mask is not correct localization.
- Raw stroke segmenters produce cross-class candidates; class selection inherits classifier errors.
- DICOM edema and arbitrary JPG/PNG stroke classification remain experimental input domains.
- Multi-frame/full-volume analysis, PACS integration, automatic USB batch scanning, GPIO alarms, and authenticated clinical workflows are outside the verified app.
- Compressed DICOM may require additional decoder packages.

## Verification

Run the focused suite without training:

```powershell
python -m unittest testing.test_app_regressions testing.test_combined_analysis testing.test_edge_runtime testing.test_offline_target testing.test_reporting -v
```

**39 tests passed** for UI/report behavior, both supported two-finding combinations, text/JSON consistency, stale results, preprocessing, class/region selection, partial failures, integer tensors, and offline target checks. Browser checks also exercised real JPG/DICOM inputs, both report downloads, and desktop/mobile layouts. Avoid indiscriminate discovery across research scripts: some start experiments or require datasets/checkpoints.

The [UI and reporting verification record](results/device_verification/ui_reports_2026-10-25.json) records live Pi browser tests: one example retained a review state with stroke candidates, and another flagged Edema + Bleeding. Both text and JSON downloads agreed with their respective results. These checks verify software behavior, not clinical accuracy.

On a prepared Pi bundle:

```bash
BRAINCT_REQUIRE_LITE_RUNTIME=1 BRAINCT_THREADS=1 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python pi/check_device.py --self-test
cat pi-self-test.json
```

This validates manifest hashes, runs all models with Python network calls blocked, checks TensorFlow was not imported, and records timing/peak process RSS. Repeat after changing runtime/models.

With original datasets/checkpoints restored:

```powershell
python deployment/evaluate_project.py
python deployment/audit_dataset_integrity.py
python deployment/render_project_audit.py
python deployment/verify_edge_exports.py
```

Float32 classifier predictions matched Keras on all 60 checked validation examples; sampled stroke segmentation exports matched reference masks. Export parity verifies conversion fidelity, not medical accuracy.

## Project structure

```text
app/                     Current Streamlit interface
.streamlit/              Theme and server configuration
deployment/              Inference, LiteRT runtime, exports, audits, packaging
deployment/edge_models/  Classifier and stroke segmenter TFLite files
preprocessing/           Windowing, shared loaders, dataset preparation
models/                  Architecture source; Keras weights are ignored
training/                Training scripts and experiments
inference/               Historical inference/diagnostic utilities
evaluation/              Classification evaluation utilities
gradcam/                 Historical Grad-CAM utilities
testing/                 Regression tests and research experiments
pi/                      ARM64 dependencies, offline installers, device checks
docs/                    Deployment and report correction guides
results/project_audit/   Component metrics and integrity findings
results/device_verification/  Physical Pi verification record
```

## Troubleshooting

| Symptom | Action |
|---|---|
| Old UI on TV | Inspect `systemctl cat brainct-ai.service`; use the current environment and `app/brain_ct_app.py`. Check for competing services. |
| Port 8501 occupied | Inspect Streamlit processes and retain one intended service on that port. |
| Pi package rejects target | Check `uname -m` / `python3 --version`; match ARM64/Python wheels. |
| Missing model | Restore the four exact files above; unavailable checks cannot establish Normal. |
| DICOM decoding fails | Inspect transfer syntax; install a compatible decoder separately if needed. |
| Pi slow | Keep one thread, one app service, and one analysis at a time. Consider another device's browser. |
| Image rejected | Supply one compatible grayscale CT slice within device limits. |
| Class and mask disagree | Inspect candidate review and JSON; the review state is deliberate. |

## Report updates and future work

The supplied `FINALCHAPTER.pdf` mixes early four-class/INT8 proposals with a later edema-only implementation. This README reflects the current four-model app, actual exports, component audit, and Pi verification. See the [chapter-by-chapter correction guide](docs/PROJECT_REPORT_UPDATES.md).

Priorities: jointly aligned patient-disjoint datasets, improved edema localization, stronger cross-condition negatives, independent end-to-end evaluation, multi-slice analysis, and full-device memory/power measurements.

**Maintainer:** [MADESH-KG](https://github.com/MADESH-KG). No project license is currently specified. Dataset/pretrained-weight terms must be checked separately before redistribution.
