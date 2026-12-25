#!/bin/bash
# Download the released weights and the public test data into $TUNI_DATA (default /data).
# Usage: fetch_data.sh [fmb] [pst900] [cart] | all
# CART is not downloaded by this script: CaltechDATA refuses scripted clients. Download labeled_rgbt_pairs.zip
# (4.3 GB) in a web browser from https://data.caltech.edu/records/cks6g-ps927 and save it as <data>/zips/cart.zip.
set -euo pipefail
D=${TUNI_DATA:-/data}
[ "${1:-}" = all ] && set -- fmb pst900 cart
mkdir -p "$D/zips"
get() { # url file
    [ -f "$D/zips/$2.done" ] && return
    curl -fsSL --retry 5 -C - -o "$D/zips/$2" "$1"
    touch "$D/zips/$2.done"
}
gdrive() { get "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t" "$2"; }

get https://github.com/xiaodonguo/TUNI/releases/download/v1.0.0/TUNI.zip TUNI.zip
echo "d9e63ff44a8723299e511d848528590cebb55887129f688091fd0a142ee3bbb9  $D/zips/TUNI.zip" | sha256sum -c -
ready=()
for s in "$@"; do
    case $s in
        fmb) gdrive 1AamLVgMG5JCkhUOZi-xKTymZXCNklnaq fmb_test.zip ;;
        pst900) gdrive 1hZeM-MvdUC_Btyok7mdF00RV-InbAadm pst900.zip ;;
        cart)
            base=https://raw.githubusercontent.com/aerorobotics/caltech-aerial-rgbt-dataset/main/splits/rgbt_splits
            get "$base/rgb_test.txt" rgb_test.txt
            get "$base/thermal16_test.txt" thermal16_test.txt
            if [ ! -f "$D/zips/cart.zip" ]; then
                echo "CART left out: save labeled_rgbt_pairs.zip from https://data.caltech.edu/records/cks6g-ps927 as zips/cart.zip in the data folder, then run this again with: cart" >&2
                continue
            fi ;;
        *) echo "unknown dataset $s" >&2; exit 2 ;;
    esac
    ready+=("$s")
done
python docker/prepare_data.py "${ready[@]}"
