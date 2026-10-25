# Brain CT Edge AI - Raspberry Pi 3 Deployment

> Historical edema-only deployment guide. For the current four-model UI and
> Python 3.13 Pi, use [the current deployment guide](../docs/PI_DEPLOYMENT.md)
> and [Python 3.13 offline instructions](README_OFFLINE_PY313.md).

## 1. Recommended Pi setup

Raspberry Pi 3 supports 64-bit Raspberry Pi OS. For the easiest
`tflite-runtime` compatibility, a Debian Bookworm/Legacy 64-bit image
with Python 3.11 is preferred.

Check the Pi first:

```bash
uname -m
python3 --version
cat /etc/os-release
```

A good target is:

```text
uname -m      -> aarch64
python3      -> 3.11.x
```

Do not install the full TensorFlow package on the Pi just to run the
TFLite model.

## 2. Copy these files to the Pi

From the PC:

```bash
scp pi/edge_edema_inference.py pi@<PI_IP>:/home/pi/brainct-edge/
scp deployment/edema_mobilenetv3_v2_float32.tflite pi@<PI_IP>:/home/pi/brainct-edge/
```

Then copy a test CT image:

```bash
scp test_ct.jpg pi@<PI_IP>:/home/pi/brainct-edge/
```

## 3. Install runtime

On Pi:

```bash
cd ~/brainct-edge
chmod +x install_rpi3.sh
./install_rpi3.sh
source ~/brainct-rpi-env/bin/activate
```

Verify:

```bash
python -c "import tflite_runtime.interpreter as tflite; print('TFLite OK')"
python -c "from PIL import Image; import numpy; print('Python image stack OK')"
```

## 4. Run inference

```bash
cd ~/brainct-edge
source ~/brainct-rpi-env/bin/activate

python edge_edema_inference.py \
    edema_mobilenetv3_v2_float32.tflite \
    test_ct.jpg
```

Results will be written under:

```text
edge_outputs/
```

Expected files:

```text
<name>_edema_probability.png
<name>_edema_mask.png
<name>_edema_overlay.png
<name>_edema_result.json
```

## 5. Important model behavior

The current edema model is trained on a compatible grayscale CT image
representation. This Pi demo therefore uses:

```text
Grayscale
   ↓
Resize 224x224
   ↓
Normalize 0..1
   ↓
MobileNetV3Small + U-Net
   ↓
Raw logits
   ↓
Sigmoid
   ↓
Edema probability map
   ↓
Threshold 0.50
   ↓
Binary mask + overlay
```

Do not claim that this automatically makes arbitrary hospital DICOM files
equivalent to the training data.

## 6. Final demo flow

```text
CT image
   ↓
Raspberry Pi 3
   ↓
TFLite MobileNetV3Small-U-Net
   ↓
Edema probability
   ↓
Edema mask
   ↓
Highlighted CT
   ↓
JSON result
```

This is an AI-assisted research/demo system and not a clinical diagnosis
device.
