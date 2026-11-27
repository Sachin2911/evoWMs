#!/bin/bash
# Runs a search and then plays the adapter it chose on the scoreboard's seeds, as one task.
#
#   bash search_and_score.sh search.py --predictor PREDICTOR --hold ... --task=mw-reach --seed=0
#
# The first argument is the search's script (search.py or search_real.py) and the rest are
# its arguments, as on_task.sh takes them. When the search has saved final.npz, that
# adapter plays BOARD_EPISODES episodes (100 unless set) from seed 5000 with
# scoreboard.py --kind saved, and the scoreboard is written to board/ in the run folder.
# A --cost given to the search is given to the scoreboard too.
#
# A sweep of searches then needs no second sweep for its scoreboards:
#
#   ../msCli/ms submit --grid="--task=mw-reach,mw-door-close --seed=0,1,2" --per-node 2 -t 4h -n search -- \
#       bash search_and_score.sh search.py --predictor PREDICTOR --generations 10 --hold --step 0.05
set -euo pipefail

script=$1
shift
bash on_task.sh "$script" "$@"

task=
cost=()
previous=
for argument in "$@"; do
    case "$argument" in --task=*) task=$argument ;; --cost=*) cost=("$argument") ;; esac
    if [ "$previous" = --cost ]; then cost=(--cost "$argument"); fi
    previous=$argument
done
run=${MS_RUN_DIR:-.}
mkdir -p "$run/board"
MS_RUN_DIR=$run/board bash on_task.sh scoreboard.py --kind saved --adapter "$run/final.npz" \
    --episodes "${BOARD_EPISODES:-100}" "${cost[@]}" "$task"
