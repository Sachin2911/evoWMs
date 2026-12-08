#!/usr/bin/env bash
set -eu
sha=$1
stage=$2
root=$3
milestone=$4
shift 4
run=(bash experiments/fourrooms/run.sh "$sha" pilot_hub)
if [[ "$stage" == upload ]]; then
    "${run[@]}" stage --root "$root" --milestone "$milestone" "$@"
fi
"${run[@]}" "$stage" --root "$root" --milestone "$milestone"
