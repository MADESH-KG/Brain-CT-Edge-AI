# Corrections to FINALCHAPTER.pdf

This guide reconciles the supplied 54-page report with the source, saved evaluation audit, and physical-device work completed on 25 October 2026. It is a revision guide for the original document; the PDF itself has not been edited or presented as a current report.

## Updated project description

Brain CT Edge AI is an offline academic prototype for individual 2D brain CT slices. One upload runs a three-class MobileNetV2 classifier, a MobileNetV3Small + U-Net V2 edema segmenter, and separate bleeding/ischemia U-Net segmenters. All four deployed exports are Float32 TFLite files executed sequentially. A blue Streamlit dashboard presents original and processed images, exact model inputs, probability maps, candidate masks, class selection, accepted regions, review states, and a downloadable JSON report. The application runs on a PC or Raspberry Pi 3 Model B. The Pi application and Chromium TV kiosk start automatically after boot.

## Chapter-by-chapter changes

| Original report area | Required current revision |
|---|---|
| Chapter 1: four-class MobileNetV2, INT8-only proposal | Describe four models. The classifier has three classes (Normal, Ischemia, Bleeding); edema is independent segmentation. All active exports are Float32. |
| Chapters 1–3: multi-window input as the deployed default | Document the fixed C40/W120 stroke path and separate edema window handling. Multi-window files are historical experiments. |
| Chapters 1–3: clinical/urgent-triage benefits | Present these as motivation or future potential, not established clinical outcomes. This prototype has no prospective clinical validation. |
| Chapter 3: GPIO LEDs, buzzer, mute button | Keep as proposed hardware extensions. They are not in the verified current inference/UI deployment. |
| Chapter 3: Flask and authenticated dashboard | Streamlit is the current dashboard on port 8501. Authentication, TLS, roles, and patient access control are not implemented. |
| Chapters 3–4: touchscreen-specific display | The current verified display is an HDMI TV with Chromium kiosk mode; a touchscreen is not required. |
| Chapter 5: edema-only pipeline | Expand to classification plus three segmenters, their input sizes, and sequential LiteRT execution. |
| Chapter 5.12 / Chapter 6.11: old analysis button and UI | Replace screenshots/text with the blue single-upload UI and **Analyse CT scan**. Final highlights and text/JSON downloads appear before optional processing details. Clearly distinguish raw candidates from accepted findings. |
| Chapter 5.15: `brainct-web.service` and old venv | Current service is `brainct-ai.service`; the new deployment is `/home/madesh/brainct-ui-20261025/brainct-pi3/.venv`. Legacy duplicate services were disabled. |
| Chapters 5.14 / 6.13: USB batch processing | Keep as unfinished/experimental. The verified workflow is manual single-slice upload, including selecting a file from a mounted USB drive. |
| Chapter 6: one final edema model | List all four actual TFLite files, shapes, thresholds, and sizes from the README. The edema architecture/output/0.30 threshold remain valid. |
| Chapter 6.5: 94.44% detection wording | 102/108 positive test slices produced nonempty masks, but only 83/108 overlapped reference edema. Do not describe nonempty output as correct localization or clinical sensitivity. |
| Chapters 5–6: approximately 184–219 ms example | Do not apply an older single-model/example time to the new four-model Pi pipeline. The current device sample completed in 18.78 seconds. |
| Chapter 6: conversion parity | Keep conversion agreement separate from disease accuracy. Keras/TFLite agreement means the export reproduces the model, including its errors. |
| Chapter 6: model performance | Use the latest component audit below and disclose cross-component training/test overlap. No independent whole-project accuracy is available. |
| Chapter 6: power, cost, battery life | Treat estimates as design assumptions unless measured on the complete current device. No new full-device power/battery benchmark was performed. |

## Current model configuration

| Model | Input | Output | Threshold |
|---|---|---|---:|
| MobileNetV2 classifier | Float32 `224×224×3`, `[0,1]` | Normal / Ischemia / Bleeding softmax | Highest class |
| MobileNetV3Small + U-Net V2 edema | Float32 `224×224×1`, `[0,1]` | Raw logits, then sigmoid | 0.30 |
| Bleeding U-Net | Float32 `256×256×1`, `[0,1]` | Probability map | 0.50 |
| Ischemia U-Net | Float32 `256×256×1`, `[0,1]` | Probability map | 0.50 |

Edema is independent. Stroke masks are accepted only for the classifier-selected class. Other candidates remain visible for review. The classifier cannot establish simultaneous bleeding and ischemia. A normal-pattern result requires successful, agreeing checks with no segmenter candidates.

## Results to use in the revised report

| Measurement | Current recorded result | Scope |
|---|---:|---|
| Stroke accuracy | 83.91% | Existing 665-slice classifier test split |
| Stroke balanced accuracy | 82.48% | Same split |
| Bleeding recall | 79.82% | 109 bleeding test slices |
| Edema positive mean Dice / IoU | 0.270 / 0.175 | 108 positive of 536 test slices |
| Bleeding positive mean Dice / IoU | 0.766 / 0.668 | 179 positive of 998 validation slices |
| Ischemia positive mean Dice / IoU | 0.605 / 0.488 | 174 positive of 998 validation slices |
| Physical Pi sample pipeline | 18.78 s | One four-model sample run, one thread |
| Physical Pi peak test-process RSS | 172.98 MiB | Excludes full UI/browser/OS memory |
| Focused software regressions | 39 passed | Software/report behavior, including both supported two-finding combinations; not clinical accuracy |

Small differences from the PDF's edema figures reflect the latest saved TFLite component audit; use that audit consistently rather than mixing evaluation runs/metric definitions.

The Float32 classifier improves bleeding recall over the old INT8 export (55.05% → 79.82%) but has slightly lower overall accuracy (84.36% → 83.91%). The test set contains 443 Normal, 113 Ischemia, and 109 Bleeding slices.

## Required validity discussion

The edema manifests retain disjoint patient groups (84 training / 18 validation / 18 test; 2,448 / 527 / 536 slices). This does not establish independence for the combined pipeline. Of the 665 classifier test images, 558 were used for training the stroke segmenters through their PNG equivalents. Stroke pixel duplicates cross splits, and usable patient grouping fields were absent in the audited DICOM collection. The raw stroke masks are derived from annotation overlays rather than independently adjudicated clinical masks.

DICOM edema inference and arbitrary JPG/PNG stroke classification remain experimental. Successful input decoding, a high pixel/class score, conversion parity, or successful Pi execution does not establish clinical accuracy.

## Evidence and revised conclusion

Sources of current project facts:

- [Current README](../README.md)
- [Component audit](../results/project_audit/REPORT.md) and [summary](../results/project_audit/summary.json)
- [Export verification](../deployment/edge_export_verification.json)
- [Physical-device record](../results/device_verification/raspberry_pi3_2026-10-25.json)
- [Reproducible Pi deployment guide](PI_DEPLOYMENT.md)

The project demonstrates local execution of a four-model CT slice analysis pipeline on a Raspberry Pi 3, with transparent intermediate views and verified automatic startup. Its current model/data limitations prevent claims of a clinically reliable disease-detection device. Future work should prioritize independent patient-disjoint end-to-end evaluation, edema localization, cross-condition segmentation negatives, and complete-study workflows.
