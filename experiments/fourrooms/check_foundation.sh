#!/usr/bin/env bash
# Create the immutable worktree before running checks through its own launcher.
set -eu
sha=${1:?expected full SHA}
bash experiments/fourrooms/run.sh "$sha" bootstrap
cd "$HOME/fourrooms-worktrees/$sha"
bash experiments/fourrooms/run.sh "$sha" tests test_world.py
bash experiments/fourrooms/run.sh "$sha" tests test_evidence.py
