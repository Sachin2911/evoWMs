#!/usr/bin/env bash
# Invoke on a compute node through ms. The immutable commit is the first argument.
set -eo pipefail
: "${SLURM_JOB_ID:?Use ms submit on a compute node}"
: "${MS_RUN_DIR:?Missing ms output directory}"
sha=${1:?expected full Git SHA}
stage=${2:?expected stage}
shift 2
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || exit 2
sourcedir="$HOME/fourrooms-worktrees/$sha"
if [[ "$stage" == bootstrap ]]; then
    mkdir -p "$HOME/fourrooms-worktrees"
    (
        flock -x 9
        if [[ ! -e "$sourcedir" ]]; then
            git worktree add --detach "$sourcedir" "$sha"
        fi
    ) 9>"$HOME/fourrooms-worktrees/worktree.lock"
fi
cd "$sourcedir"
[[ "$(git rev-parse HEAD)" == "$sha" ]] || exit 3
printf '%s\n' "$sha" > "$MS_RUN_DIR/worker-commit.txt"
export FOURROOMS_EXPECTED_SHA="$sha"
source /etc/profile.d/lmod.sh
module load pytorch/pytorch-cuda13.3-ubuntu26.04-00
req=experiments/fourrooms/requirements.txt
key=$(sha256sum "$req" | cut -d' ' -f1)
prefix="$HOME/fourrooms-envs/$key"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
image=(apptainer exec --nv --bind "/datasets/$USER" "$PYTORCH_SIF")
if [[ "$stage" == bootstrap ]]; then
    mkdir -p "$HOME/fourrooms-envs"
    (
        flock -x 9
        if [[ ! -f "$prefix/ready" ]]; then
            "${image[@]}" python3 -m venv --system-site-packages "$prefix"
            "${image[@]}" "$prefix/bin/python" -m pip install -r "$req"
            "${image[@]}" "$prefix/bin/python" -m pip freeze > "$prefix/freeze.txt"
            sha256sum "$PYTORCH_SIF" > "$prefix/image.sha256"
            touch "$prefix/ready"
        fi
    ) 9>"$prefix.lock"
    cp "$prefix/freeze.txt" "$prefix/image.sha256" "$MS_RUN_DIR/"
    "${image[@]}" "$prefix/bin/python" -c 'import minigrid, gymnasium, torch, imageio_ffmpeg, PIL, huggingface_hub; print(torch.__version__, minigrid.__version__)'
    exit
fi
[[ -f "$prefix/ready" ]] || exit 4
if [[ "$stage" == tests ]]; then
    export FOURROOMS_EVIDENCE_DIR="$MS_RUN_DIR/media" FOURROOMS_EXPECTED_SHA="$sha"
    exec "${image[@]}" "$prefix/bin/python" -m unittest discover -s experiments/fourrooms -p "${1:-test_*.py}" -v
fi
exec "${image[@]}" "$prefix/bin/python" -m "experiments.fourrooms.$stage" "$@"
