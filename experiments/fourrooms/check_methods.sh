#!/usr/bin/env bash
# No held-out episodes are evaluated here.
set -eu
sha=${1:?expected commit}
bash experiments/fourrooms/run.sh "$sha" bootstrap
cd "$HOME/fourrooms-worktrees/$sha"
bash experiments/fourrooms/run.sh "$sha" tests
