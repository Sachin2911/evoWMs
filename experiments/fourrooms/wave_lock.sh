#!/usr/bin/env bash
# Called once on the pinned checkout after the development adjudication review.
set -eu
sha=${1:?expected SHA}
root=${2:?study root}
workers=${3:?number of workers}
block=${4:?geometry block size}
bash experiments/fourrooms/run.sh "$sha" bootstrap
cd "$HOME/fourrooms-worktrees/$sha"
[[ "$(git rev-parse HEAD)" == "$sha" ]]
mkdir -p "$root/environment" "$root/reports/dev"
install_once() {
    if [[ -e "$2" ]]; then
        cmp "$1" "$2"
    else
        tmp=$(mktemp "$2.XXXXXX")
        install -m 644 "$1" "$tmp"
        mv -T "$tmp" "$2"
    fi
}
install_once "$MS_RUN_DIR/image.sha256" "$root/environment/image.sha256"
install_once "$MS_RUN_DIR/freeze.txt" "$root/environment/freeze.txt"
review="$root/reports/dev/pilot-adjudication.json"
install_once experiments/fourrooms/reviews/pilot-adjudication.json "$review"
bash experiments/fourrooms/run.sh "$sha" grid lock --root "$root" \
    --pilot-review "$review" --workers "$workers" --block "$block"
bash experiments/fourrooms/run.sh "$sha" supplement lock --root "$root"
cp "$root/grids/test/protocol.json" "$MS_RUN_DIR/protocol.json"
cp "$root/grids/ccpo-supplement/protocol.json" "$MS_RUN_DIR/supplement-protocol.json"
