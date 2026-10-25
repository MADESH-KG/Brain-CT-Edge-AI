#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 pi/install_offline.py
export BRAINCT_REQUIRE_LITE_RUNTIME=1
export BRAINCT_THREADS=1
export OPENBLAS_NUM_THREADS=1
.venv/bin/python pi/check_device.py --self-test
printf '\nOffline installation finished. Start with: bash run_offline.sh\n'
