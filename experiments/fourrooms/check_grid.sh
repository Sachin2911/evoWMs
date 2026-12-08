#!/usr/bin/env bash
set -eu
sha=$1
root=$2
bash experiments/fourrooms/check_methods.sh "$sha"
cd "$HOME/fourrooms-worktrees/$sha"
bash experiments/fourrooms/run.sh "$sha" grid dev --root "$root" --workers 78 --block 8
