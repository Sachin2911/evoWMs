#!/usr/bin/env bash
set -eu
sha=$1
root=$2
bash experiments/fourrooms/check_methods.sh "$sha"
cd "$HOME/fourrooms-worktrees/$sha"
bash experiments/fourrooms/run.sh "$sha" pilot_report --root "$root" --output "$root/reports/dev"
cp "$root/reports/dev/pilot-review.json" "$root/reports/dev/pilot-review.md" "$MS_RUN_DIR/"
