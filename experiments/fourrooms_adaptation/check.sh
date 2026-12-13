#!/usr/bin/env bash
# Run inside the allocated worker, from the repository root.
set -euo pipefail
: "${MS_RUN_DIR:?Set by ms or the RunPod worker}"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
root=experiments/fourrooms_adaptation
python3 -m pip install --disable-pip-version-check -q -r "$root/requirements.txt"
python3 -V
python3 -m pip freeze > "$MS_RUN_DIR/freeze.txt"
python3 -m unittest discover -s "$root/tests" -v 2>&1 | tee "$MS_RUN_DIR/tests.txt"
python3 -m experiments.fourrooms_adaptation.environment.demo | tee "$MS_RUN_DIR/routes.txt"
