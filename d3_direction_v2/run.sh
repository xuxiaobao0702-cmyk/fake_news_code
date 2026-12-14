#!/usr/bin/env bash
set -euo pipefail
variant=${1:-main}
seed=${2:-123}
case "$variant" in
    main|d3|plain|unsigned|capacity|ot_stats|no_landmark|row_ot) ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
[[ "$seed" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( seed < 4294967296 )) || exit 2
root=$(cd -- "$(dirname -- "$0")" && pwd)
out="$root/runs/${variant}_seed${seed}"
mkdir -p "$root/runs"
if ! mkdir "$out"; then
    echo "Run directory already exists or is not writable: $out" >&2
    exit 1
fi
cd "$out"
exec python -u "$root/train.py" --variant "$variant" --fusion_mode tot --dataset weibo \
    --batch_size 32 --seed "$seed" --ot_reg 0.002 --save_dir .
