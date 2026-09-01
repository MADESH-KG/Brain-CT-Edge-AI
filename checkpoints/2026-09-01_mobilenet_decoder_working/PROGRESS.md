# Brain CT Edge AI - Progress Checkpoint

Date: 2026-09-01

## Current architecture

MobileNetV3Small encoder + feature-based decoder for brain CT edema segmentation.

Input:
224 x 224 x 1

MobileNet input:
224 x 224 x 3

Selected encoder features:

skip112:
(None, 112, 112, 16)

skip56:
(None, 56, 56, 16)

skip28:
(None, 28, 28, 24)

skip14:
(None, 14, 14, 48)

bottleneck:
(None, 7, 7, 576)

## Successful test

Test:
testing/mobilenet_feature_decoder_test.py

MobileNet encoder:
FROZEN

Decoder:
TRAINABLE

Decoder output:
(None, 224, 224, 1)

Decoder parameters:
1,049,857

## Overfit result

Training:
4 positive images

Steps:
300

Final soft Dice:
0.9814786911010742

Final per-image Dice:

Image 1:
0.978142

Image 2:
0.986408

Image 3:
0.978131

Image 4:
0.988814

## Important conclusion

MobileNetV3Small feature extraction is working.

The extracted MobileNet features contain enough spatial information for the decoder to learn the edema masks.

The standalone feature decoder successfully overfits the four positive images.

This indicates that the previous ~0.01 Dice problem in the complete U-Net is not simply caused by MobileNet feature extraction.

## Previous diagnostic results

Full U-Net overfit:
Dice approximately 0.01

Simple image decoder:
Final Dice approximately 0.774

MobileNet feature + simple decoder:
Final Dice approximately 0.9815

## Next step

Do NOT make random architecture changes.

Next:
Integrate the successful feature-decoder pathway into the main edema U-Net and test the complete model again.

Then:
1. Full 4-image overfit test
2. Validation test
3. Positive/negative CT test
4. Real training
5. Edge-device optimization

