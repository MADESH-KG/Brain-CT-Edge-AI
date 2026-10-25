#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 pi/check_device.py --platform-only
python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check --no-index --only-binary=:all: --find-links wheelhouse --require-hashes -r requirements-lock.txt
export BRAINCT_REQUIRE_LITE_RUNTIME=1
export BRAINCT_THREADS=1
export OPENBLAS_NUM_THREADS=1
.venv/bin/python pi/check_device.py --self-test
printf '\nOffline installation finished. Start with: bash run_offline.sh\n'
