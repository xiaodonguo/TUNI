#!/bin/bash
# Evaluate the released TUNI weights and compare with Table I of the paper.
# Usage: run_demo.sh [fmb] [pst900] [cart]   (default: every dataset found in $TUNI_DATA)
set -euo pipefail
export TUNI_DATA=${TUNI_DATA:-/data}
export TUNI_OUT=${TUNI_OUT:-$TUNI_DATA/out}
if [ $# = 0 ]; then
    [ -f "$TUNI_DATA/FMB/test.txt" ] && set -- "$@" fmb
    [ -f "$TUNI_DATA/PST900/test.txt" ] && set -- "$@" pst900
    [ -f "$TUNI_DATA/CART/rgbt_splits/rgb_test.txt" ] && set -- "$@" cart
fi
if [ $# = 0 ]; then
    echo "No data in $TUNI_DATA: mount a folder on /data and run docker/fetch_data.sh first (see Dockerfile)" >&2
    exit 2
fi
declare -A authors=([fmb]=FMB [pst900]=PST900 [cart]=CART)
declare -A saved=([fmb]=FMB/TFormer1 [pst900]=PST900/CLNet_T [cart]=CART/TFormer)

python docker/complexity.py
for name in "$@"; do
    python docker/evaluate.py "$name"
    python docker/recompute.py "$name" "$TUNI_OUT/$name/result/${saved[$name]}" > "$TUNI_OUT/$name/recomputed.json"
    python docker/recompute.py "$name" "$TUNI_DATA/release/TUNI/prediction images/${authors[$name]}" \
        > "$TUNI_OUT/$name/recomputed_authors_images.json"
done
python docker/verdict.py "$@"
