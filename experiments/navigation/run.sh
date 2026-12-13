#!/usr/bin/env bash
set -euo pipefail
: "${MS_RUN_DIR:?Run on a RunPod worker}"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 -m pip install -q --disable-pip-version-check -r experiments/navigation/requirements.txt
python3 -V
python3 -m pip freeze > "$MS_RUN_DIR/freeze.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python3 -m unittest discover -s experiments/fourrooms_adaptation/tests -v
python3 -m unittest discover -s experiments/navigation -v
python3 -m experiments.navigation."$@"
