# Pi 3 Model B: Debian 13 / Python 3.13 offline package

This package matches the supplied device information:
Raspberry Pi 3 Model B Rev 1.2, Debian GNU/Linux 13 trixie, aarch64,
Python 3.13.5. It replaces the incompatible CPython 3.11 wheel bundle.

It contains the current blue UI, all intermediate processing views, and four
local TFLite models. Full TensorFlow/Keras is not required on the Pi.

On 2026-10-25 this configuration passed the physical Pi four-model test,
the current UI AppTest, and a reboot/startup check. See the repository's
results/device_verification/raspberry_pi3_2026-10-25.json and
docs/PI_DEPLOYMENT.md for the device record and automatic TV startup guide.

## Copy and install

Copy brain_ct_pi3_offline_py313.zip to the Pi over USB or your local LAN.
Extract it to a new folder. Keep any existing installation until this passes.

From Windows PowerShell, for example:

```powershell
scp D:\Brain_CT_Edge_AI\brain_ct_pi3_offline_py313.zip USER@PI_LOCAL_IP:~/
```

In your Pi SSH terminal:

```bash
python3 -m zipfile -e ~/brain_ct_pi3_offline_py313.zip ~/brainct-py313
cd ~/brainct-py313/brainct-pi3
bash setup_offline.sh
bash run_offline.sh
```

Open http://PI_LOCAL_IP:8501 from your Windows browser while connected to
the same local network. No internet connection is needed for installation or
inference. If the Pi address changes, use its new local IP.

The installer uses the standard venv module without ensurepip and bootstraps
pip from a bundled wheel. It does not call apt, download pip, or install into
system Python. Package installation uses --no-index, local ARM64 CPython 3.13
wheels, and SHA-256 hashes. Python and its standard library must already work.

## Memory and physical-device test

The physical Pi sample completed in 18.78 seconds with 172.98 MiB peak
model-test process RSS. This excludes the full server/browser/OS footprint.
Keep inference sequential with one thread. The TV kiosk is verified; a browser
on another LAN device can leave more Pi RAM available. No services are stopped
by this package. This
package limits uploads to 10 MiB and 2D images to 1,048,576 pixels (1024 x 1024)
to bound intermediate image memory. Larger scans produce an explicit error;
changing this limit requires retesting memory on the actual board.

setup_offline.sh runs all four models with Python network calls blocked and
writes pi-self-test.json containing actual device time and peak process RSS.
This does not measure the entire browser/server memory footprint. To repeat:

```bash
BRAINCT_REQUIRE_LITE_RUNTIME=1 BRAINCT_THREADS=1 \
  .venv/bin/python pi/check_device.py --self-test
cat pi-self-test.json
```

If the self-test is killed or fails, do not call that a successful deployment.
Keep the terminal output and pi-self-test.json. Every new device or changed
model/runtime must pass its own physical-board test.

## Accuracy and interpretation

The Float32 classifier replaces the previous INT8 export to preserve the
original classifier's predictions. Sample 10049.dcm now ranks Bleeding highest
at approximately 78.8%, versus Normal 64.5% in the old INT8 export.
This change does not retrain the model or certify medical accuracy.

See PROJECT_AUDIT.md and PROJECT_AUDIT.json when included for the full current
component evaluation. Component splits are not jointly aligned: 558 of the
665 classifier test scans were used to train the stroke segmenters. Therefore
there is no independently established combined-system accuracy.

The edema model is still weak at region overlap. DICOM edema performance and
arbitrary JPG/PNG stroke classification have not been clinically validated.
Do not interpret class/pixel scores as accuracy percentages. Review required
is retained for missing checks or model disagreement.

## Runtime and network behavior

The UI and models run on the Pi. Network is only needed for local browser/SSH
access if a second computer is used. Streamlit usage statistics are disabled;
fonts and images are local. No cloud inference or model downloads are used.
Compressed DICOM files may require additional decoder dependencies that are
not included. Such failures must show as errors, not as Normal results.
