#!/usr/bin/env bash
set -eu
sha=$1
root=$2
seed=$3
run=(bash experiments/fourrooms/run.sh "$sha" qualify)
dir="$root/models/seed-$seed"
"${run[@]}" fit --manifest "$root/splits" --output "$dir" --seed "$seed"
"${run[@]}" qualify --manifest "$root/splits" --checkpoint "$dir/dynamics.pt" \
    --output "$dir/qualification" --seed "$seed"
cp "$dir/qualification/qualification.json" "$dir/fit.json" "$MS_RUN_DIR/"
