# \# Brain CT Edge AI

# 

# \## Project Title

# 

# \*\*Edge AI-Based Multi-Label Brain CT Analysis System for Resource-Limited Healthcare\*\*

# 

# \---

# 

# \## Project Objective

# 

# To develop a lightweight and explainable Edge AI system for preliminary analysis of brain CT scans.

# 

# The system is designed to detect multiple clinically relevant abnormalities from brain CT images, including:

# 

# \- Ischemic Stroke

# \- Intracranial Hemorrhage

# \- Cerebral Edema

# 

# Unlike a conventional single-class classification system, the proposed system will use a \*\*multi-label approach\*\*, allowing more than one abnormality to be detected in the same patient.

# 

# The final system is intended for deployment on resource-constrained hardware such as a \*\*Raspberry Pi\*\*, enabling local inference without depending on continuous cloud connectivity.

# 

# > This system is intended as an AI-assisted screening/research system and not as a replacement for diagnosis by a qualified medical professional.

# 

# \---

# 

# \## Key Features

# 

# \- DICOM CT image processing

# \- Hounsfield Unit (HU) conversion

# \- Multi-window CT preprocessing

# \- Multi-label abnormality detection

# \- Patient-level analysis

# \- Grad-CAM visual explainability

# \- Lightweight deep learning architecture

# \- TensorFlow Lite optimization

# \- Edge deployment on Raspberry Pi

# \- Local/offline inference

# \- Automated patient-level report generation

# 

# \---

# 

# \## Target Output

# 

# The final system should generate a report similar to:

# 

# ```text

# BRAIN CT ANALYSIS REPORT

# \------------------------

# 

# Ischemic Stroke : PRESENT

# Hemorrhage      : PRESENT

# Edema           : PRESENT

# 

# Detected findings:

# Ischemic stroke + Hemorrhage + Edema

# 

# Confidence:

# Ischemic Stroke : 94.2%

# Hemorrhage      : 91.7%

# Edema           : 88.5%

# 

# Explainability:

# Grad-CAM visualization available

# 

# Note:

# AI-assisted screening result.

# Clinical confirmation is required.



System Architecture:



&#x20;                Brain CT / DICOM

&#x20;                       |

&#x20;                       v

&#x20;             DICOM Preprocessing

&#x20;                       |

&#x20;                       v

&#x20;             Hounsfield Unit (HU)

&#x20;                   Conversion

&#x20;                       |

&#x20;                       v

&#x20;             Multi-Window Processing

&#x20;                /       |       \\

&#x20;               /        |        \\

&#x20;         Brain       Subdural     Wide

&#x20;         Window       Window      Window

&#x20;               \\        |        /

&#x20;                \\       |       /

&#x20;                       v

&#x20;               Deep Learning Model

&#x20;                       |

&#x20;             Multi-Label Prediction

&#x20;                /       |       \\

&#x20;               /        |        \\

&#x20;       Ischemia    Hemorrhage    Edema

&#x20;         0/1          0/1         0/1

&#x20;               \\       |       /

&#x20;                \\      |      /

&#x20;                       v

&#x20;               Patient-Level

&#x20;                 Aggregation

&#x20;                       |

&#x20;                       v

&#x20;               AI Analysis Report

&#x20;                       |

&#x20;            +----------+----------+

&#x20;            |                     |

&#x20;            v                     v

&#x20;        Confidence             Grad-CAM

&#x20;                               Explanation

&#x20;                       |

&#x20;                       v

&#x20;                Edge Deployment

&#x20;                 TensorFlow Lite

&#x20;                       |

&#x20;                       v

&#x20;                 Raspberry Pi



Project Novelty / Research Direction



The project is being developed toward a combination of:



Multi-label brain CT abnormality detection

Multi-window CT representation

Patient-level aggregation

Explainable AI using Grad-CAM

Lightweight Edge AI architecture

Offline/local inference

TensorFlow Lite optimization

Raspberry Pi deployment

Automated patient-level reporting



The project will be compared against existing research rather than making an unsupported claim that the system is the first of its kind.



The objective is to achieve strong predictive performance while maintaining a model size and computational cost suitable for Edge AI deployment.



Project Roadmap

**Phase 1** — Project Foundation

&#x20;Project structure

&#x20;Python virtual environment

&#x20;GitHub repository

&#x20;Requirements setup

**Phase 2** — CT Preprocessing

&#x20;DICOM loading

&#x20;HU conversion

&#x20;CT normalization

&#x20;224 × 224 preprocessing

&#x20;Multi-window preprocessing

**Phase 3** — Baseline Model

&#x20;Stroke dataset preparation

&#x20;Train/validation/test split

&#x20;MobileNetV2 baseline

&#x20;Model training

&#x20;Model evaluation

&#x20;Confusion matrix

**Phase 4** — Explainable AI

&#x20;Grad-CAM implementation

&#x20;Error-case Grad-CAM

&#x20;Batch Grad-CAM analysis

**Phase 5** — Multi-Window Model

&#x20;Multi-window preprocessing

&#x20;Multi-window generator

&#x20;Multi-window MobileNetV2

&#x20;Multi-window training

&#x20;Multi-window evaluation

**Phase 6** — Multi-Label Dataset

&#x20;Analyze available ground-truth labels

&#x20;Establish patient-level labels

&#x20;Establish slice-level labels

&#x20;Integrate stroke/hemorrhage/edema information

&#x20;Verify label combinations

&#x20;Create final multi-label dataset

&#x20;Document dataset construction

**Phase 7** — Final AI Model

&#x20;Multi-label architecture

&#x20;Sigmoid output

&#x20;Multi-label loss

&#x20;Class imbalance handling

&#x20;Data augmentation

&#x20;Fine-tuning

&#x20;Multi-slice context

&#x20;Model comparison

&#x20;Hyperparameter optimization

**Phase 8** — Explainability \& Reporting

&#x20;Multi-label Grad-CAM

&#x20;Patient-level aggregation

&#x20;Confidence calculation

&#x20;Automated report generation

&#x20;Error analysis

**Phase 9** — Edge AI Optimization

&#x20;TensorFlow Lite conversion

&#x20;FP16 optimization

&#x20;INT8 quantization

&#x20;Accuracy comparison

&#x20;Model size comparison

&#x20;Inference-time measurement

&#x20;Memory/CPU measurement

**Phase 10** — Raspberry Pi Deployment

&#x20;Raspberry Pi setup

&#x20;TFLite inference

&#x20;Local CT preprocessing

&#x20;Local report generation

&#x20;Grad-CAM support

&#x20;End-to-end testing

**Phase 11** — Final Application

&#x20;User interface

&#x20;CT upload

&#x20;AI prediction

&#x20;Confidence display

&#x20;Grad-CAM visualization

&#x20;Patient report

&#x20;Final system testing

**Phase 12** — Research \& Documentation

&#x20;Literature review

&#x20;Existing-system comparison

&#x20;Performance comparison

&#x20;Ablation study

&#x20;Edge deployment comparison

&#x20;Final documentation

&#x20;Final presentation

&#x20;Research paper/report



