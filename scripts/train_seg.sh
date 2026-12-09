#!/bin/sh
#SBATCH --job-name=med_senatra_seg
#SBATCH --mail-type=END,FAIL
#SBATCH --output=out/%j.out
#SBATCH --error=out/%j.err
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00

# Usage (submit from the repo root, so the relative --output/--error above and
# SLURM_SUBMIT_DIR below resolve correctly):
#   sbatch scripts/train_seg.sh                                  # base config only
#   sbatch scripts/train_seg.sh configs/experiments/debug.yaml   # layer an experiment on top
#
# Later --config files win (see configs/base.yaml header for override rules).
#
# Set CONDA_ENV below to your own environment before submitting.

# Exit on error
set -o errexit

# Allocator + perf hygiene
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.8,expandable_segments:True
export OMP_NUM_THREADS=6

# Log important info to output log
echo "Script name:	train_seg.sh"
echo "Running on node:	$(hostname -f)"
echo "In directory:	$(pwd)"
echo "Starting on:	$(date)"
echo "SLURM_JOB_ID:	${SLURM_JOB_ID:-N/A}"
echo "SLURM_NTASKS=${SLURM_NTASKS:-<unset>}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Activate environment (edit to your own conda env name or path)
CONDA_ENV=/path/to/conda/env
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

# Debug: confirm python works after activation
echo "After conda activate:"
echo "  which python: $(which python || echo 'none')"
echo "  python --version: $(python --version 2>&1 || echo 'none')"

# Training defaults to a wandb-free CSVLogger (configs/base.yaml) — nothing to
# set up. Only pass configs/experiments/wandb.yaml as $1 if you want W&B
# logging instead; that requires WANDB_API_KEY to be exported (or `wandb login`).
case "$1" in
    *wandb.yaml)
        if [ -z "${WANDB_API_KEY}" ]; then
            echo "ERROR: WANDB_API_KEY is not set. Export it before submitting, or run 'wandb login'." >&2
            exit 1
        fi
        export WANDB_API_KEY
        export WANDB_MODE=online
        ;;
esac

# Repo root: SLURM sets this to the directory `sbatch` was invoked from.
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPATH=${REPO}:${PYTHONPATH}
cd "${REPO}"

# Build config args: always base.yaml, plus an optional experiment config ($1).
CONFIG_ARGS="--config configs/base.yaml"
if [ -n "$1" ]; then
    CONFIG_ARGS="${CONFIG_ARGS} --config $1"
fi

# Execute (single GPU / single proc, no DDP — base.yaml sets trainer.devices: 1)
# --cpu-bind=none avoids a "CPU binding outside of job step allocation" srun
# error seen on some nodes' cgroup setups.
srun --ntasks=1 --cpu-bind=none python scripts/train.py fit ${CONFIG_ARGS}

# Log end information
echo "Finished at:	$(date)"

exit 0
