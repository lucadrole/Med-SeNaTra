#!/usr/bin/env bash
#
# Link the best checkpoint in each run folder to <folder>/best.ckpt.
#
# Walks every checkpoint folder under a wandb_logs tree and, for each one that
# contains metric-tagged checkpoints, symlinks the best one to `best.ckpt`.
#
# "Best" = highest trailing metric value in the filename. Both metrics we save
# are monitored with mode=max (val_psnr for reconstruction, val_dice_epoch for
# segmentation), so higher is always better. Files are named like:
#   senatra-recon-epoch=269-val_psnr=21.5111.ckpt
#   senatra-epoch=249-val_dice_epoch=0.8482.ckpt
# The value is the number after the last '=' (before .ckpt).
#
# `last.ckpt` and any existing `best.ckpt` are ignored when picking the best.
#
# Usage:
#   scripts/link_best_ckpt.sh [ROOT]
# ROOT defaults to wandb_logs/senatra. Each */checkpoints dir below ROOT is scanned.

set -euo pipefail

ROOT="${1:-wandb_logs/senatra}"

if [[ ! -d "$ROOT" ]]; then
    echo "error: root '$ROOT' is not a directory" >&2
    exit 1
fi

linked=0
skipped=0

# Find every folder that directly contains *.ckpt files.
while IFS= read -r -d '' ckpt_dir; do
    best_file=""
    best_val=""

    for ckpt in "$ckpt_dir"/*.ckpt; do
        [[ -e "$ckpt" ]] || continue
        base="$(basename "$ckpt")"

        # Skip the rolling-last and any prior best link/copy.
        case "$base" in
            last.ckpt|best.ckpt) continue ;;
        esac

        # Extract the trailing metric value: strip .ckpt, take text after last '='.
        stem="${base%.ckpt}"
        val="${stem##*=}"

        # Only consider files that actually carry a numeric metric.
        [[ "$val" =~ ^[0-9]+([.][0-9]+)?$ ]] || continue

        # Keep the max (numeric compare via awk to handle floats).
        if [[ -z "$best_val" ]] || awk "BEGIN{exit !($val > $best_val)}"; then
            best_val="$val"
            best_file="$base"
        fi
    done

    if [[ -z "$best_file" ]]; then
        echo "skip   $ckpt_dir  (no metric checkpoint found)"
        skipped=$((skipped + 1))
        continue
    fi

    # Relative symlink so it survives the tree being moved/mounted elsewhere.
    ln -sfn "$best_file" "$ckpt_dir/best.ckpt"
    echo "link   $ckpt_dir/best.ckpt -> $best_file  (metric=$best_val)"
    linked=$((linked + 1))
done < <(find "$ROOT" -type d -exec bash -c 'compgen -G "$1/*.ckpt" > /dev/null' _ {} \; -print0)

echo
echo "done: linked $linked, skipped $skipped"
