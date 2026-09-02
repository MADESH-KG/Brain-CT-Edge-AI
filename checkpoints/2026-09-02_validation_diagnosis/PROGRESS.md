# Brain-CT-Edge-AI — Progress Checkpoint
## Date: 2026-09-02

### Current focus
Edema segmentation validation and diagnosis.

### Confirmed findings

1. Dataset label consistency verified.

TRAIN:
- 2448 slices
- 84 patients
- label 0: 1970
- label 1: 478
- label=1 with edema_pixels=0: 0
- label=0 with edema_pixels>0: 0

VALIDATION:
- 527 slices
- 18 patients
- label 0: 430
- label 1: 97
- label=1 with edema_pixels=0: 0
- label=0 with edema_pixels>0: 0

Therefore CSV labels are consistent with edema masks.

2. Patient split verified previously:
- Train: 84 patients
- Validation: 18 patients
- Patient overlap: 0

3. Positive-mask distribution checked.

TRAIN:
- 478 positive slices
- mean edema pixels: 581.09
- median: 455.5
- >500 pixels: 216

VALIDATION:
- 97 positive slices
- mean edema pixels: 527.56
- median: 269
- >500 pixels: 41

The train/validation mask-size distributions are reasonably similar.

4. Image intensity distribution checked.

TRAIN:
- patient mean intensity: 0.182287
- patient image std: 0.303309
- mean intensity range: 0.087117–0.263885

VALIDATION:
- patient mean intensity: 0.167956
- patient image std: 0.295183
- mean intensity range: 0.103426–0.209764

There is a mild intensity shift, but validation remains within the training distribution.

5. Model architecture/output verified.
- MobileNetV3Small encoder + decoder
- input: 224x224x1
- output: 224x224x1
- final layer: edema_logits
- final activation: linear
- parameters: 1,988,977
- logits -> sigmoid interpretation is correct.

6. Overfit validation succeeded.
The integrated model was able to memorize four positive CT slices:
- Dice: 0.9863
- Dice: 0.9923
- Dice: 0.9961
- Dice: 0.9823
- mean Dice approximately 0.9893

Therefore the architecture, decoder, gradients, and basic training mechanism work.

7. Real validation remains weak.
Previously measured thresholded positive-slice Dice was approximately 0.214.
Patient-level mean Dice was approximately 0.214.
Changing threshold from 0.2 to 0.8 did not materially improve performance.

### Current diagnosis

The main problem appears to be poor generalization to unseen patients rather than:
- CSV label mismatch
- patient leakage
- basic image/mask shape mismatch
- inability of the architecture to learn segmentation
- threshold selection

### Image/mask loading check completed today

Using the project's own load_image/load_mask functions:
- Train sample: 100 checked, 0 problems
- Validation sample: 100 checked, 0 problems

Therefore sampled image/mask pairs have compatible shapes and load correctly.

### Important conclusion

DO NOT retrain yet.

Next investigation should focus on the remaining generalization/pipeline causes, especially spatial image-mask alignment/content and the training objective/sampling behavior.

### Files changed today

- testing/edema_overfit_frozen_encoder_test.py
  - added project-root import path so the script can run directly from the project root.

### Last known good checkpoint

Previous GitHub checkpoint:
9b940ff — Checkpoint: MobileNet feature decoder overfit succeeds

### Next session

Continue from validation diagnosis.
Do not discard the current best model.
Do not start a new full training run until the remaining cause is investigated.
