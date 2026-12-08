#!/usr/bin/env bash
# Run via ms on a compute node. Only bootstrap uses the synced worktree.
set -eo pipefail
: "${SLURM_JOB_ID:?expected ms compute job}" "${MS_RUN_DIR:?expected ms run directory}"
sha=${1:?full commit required}
stage=${2:?stage required}
shift 2
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || exit 2
base="$HOME/pointmaze-worktrees"
checkout="$base/$sha"
if [[ "$stage" == bootstrap ]]; then
    mkdir -p "$base"
    (
        flock -x 9
        if [[ ! -e "$checkout" ]]; then git worktree add --detach "$checkout" "$sha"; fi
    ) 9>"$base/worktree.lock"
fi
cd "$checkout"
[[ "$(git rev-parse HEAD)" == "$sha" ]] || exit 3
printf '%s\n' "$sha" > "$MS_RUN_DIR/worker-commit.txt"
export POINTMAZE_EXPECTED_SHA="$sha" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONNOUSERSITE=1
source /etc/profile.d/lmod.sh
module load pytorch/pytorch-cuda13.3-ubuntu26.04-00
req=experiments/pointmaze/requirements.txt
key=$(sha256sum "$req" | cut -d' ' -f1)
prefix="$HOME/pointmaze-envs/$key"
image=(apptainer exec --bind "/datasets/$USER" "$PYTORCH_SIF")
if [[ "$stage" == bootstrap ]]; then
    mkdir -p "$HOME/pointmaze-envs"
    (
        flock -x 9
        if [[ ! -f "$prefix/ready" ]]; then
            "${image[@]}" python3 -m venv --system-site-packages "$prefix"
            "${image[@]}" "$prefix/bin/python" -m pip install -r "$req"
            "${image[@]}" "$prefix/bin/python" -m experiments.pointmaze.smoke
            "${image[@]}" "$prefix/bin/python" -m pip freeze > "$prefix/freeze.txt"
            sha256sum "$PYTORCH_SIF" > "$prefix/image.sha256"
            touch "$prefix/ready"
        fi
    ) 9>"$prefix.lock"
    cp "$prefix/freeze.txt" "$prefix/image.sha256" "$MS_RUN_DIR/"
    exit
fi
[[ -f "$prefix/ready" ]] || exit 4
if [[ "$stage" == tests ]]; then
    exec "${image[@]}" "$prefix/bin/python" -m unittest discover -s experiments/pointmaze -p "${1:-test_*.py}" -v
fi
exec "${image[@]}" "$prefix/bin/python" -m "experiments.pointmaze.$stage" "$@"
