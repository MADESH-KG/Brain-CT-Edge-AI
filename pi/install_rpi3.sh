#!/bin/bash
set -e

echo "=============================================="
echo "Brain CT Edge AI - Raspberry Pi 3 setup"
echo "=============================================="

sudo apt update
sudo apt install -y python3 python3-pip python3-venv

python3 --version
uname -m

python3 -m venv --system-site-packages ~/brainct-rpi-env
source ~/brainct-rpi-env/bin/activate

python -m pip install --upgrade pip

# The current upstream tflite-runtime release provides CPython 3.10/3.11
# wheels for ARMv7l and AArch64. If the Pi reports Python 3.12/3.13,
# use a Python 3.11 environment instead of forcing this wheel.
python -m pip install numpy==1.26.4 Pillow==12.3.0 pydicom==3.0.2
python -m pip install tflite-runtime==2.14.0

echo
echo "Environment ready."
echo "Activate with:"
echo "source ~/brainct-rpi-env/bin/activate"
