#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export BRAINCT_REQUIRE_LITE_RUNTIME=1
export BRAINCT_THREADS=1
export BRAINCT_MAX_PIXELS=1048576
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
exec .venv/bin/python -m streamlit run app/brain_ct_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false
