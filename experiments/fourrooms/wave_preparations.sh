#!/usr/bin/env bash
# Fold independent seed/method jobs into a CPU-packed array. Seed 0's learned
# methods are the development run. Exact-dynamics preparations have their own namespace.
set -eu
sha=$1
root=$2
group=$3
idx=$4
case "$group" in
    learned-archives) seed=$((1 + idx / 10)); slot=$((idx % 10)); if ((slot >= 5)); then slot=$((slot+1)); fi; exact=() ;;
    exact-archives) seed=$((idx/10)); slot=$((idx%10)); exact=(--exact) ;;
    bc-only) seed=$((1+idx/2)); slots=(5 11); slot=${slots[idx%2]}; exact=() ;;
    ccpo-only) seed=$((1+idx)); slot=12; exact=() ;;
    policies) seed=$((1 + idx / 3)); slots=(5 11 12); slot=${slots[idx%3]}; exact=() ;;
    *) exit 2 ;;
esac
((seed >= 0 && seed <= 9))
exec bash experiments/fourrooms/run.sh "$sha" prepare --root "$root" --seed "$seed" --task "$slot" "${exact[@]}"
