#!/bin/sh
#SBATCH --job-name=med_senatra_eval
#SBATCH --mail-type=END,FAIL
#SBATCH --output=out/eval_%j.out
#SBATCH --error=out/eval_%j.err
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00

# Usage (submit from the repo root, so the relative --output/--error above and
# SLURM_SUBMIT_DIR below resolve correctly):
#   sbatch scripts/eval_seg.sh <ckpt_path> [test_sets_yaml] [out_dir]
#
# Config chain is always configs/base.yaml — only its data-preprocessing
# fields are read (img_size, input_mode, ...); the test set(s) come from
# test_sets_yaml, independent of base.yaml's own train_path/val_path.
#
# Set CONDA_ENV below to your own environment before submitting.

set -o errexit

CKPT="$1"
if [ -z "${CKPT}" ]; then
    echo "ERROR: usage: sbatch scripts/eval_seg.sh <ckpt_path> [test_sets_yaml] [out_dir]" >&2
    exit 1
fi
TEST_SETS="${2:-configs/eval/test_sets.yaml}"
OUT_DIR="${3:-results/eval}"

# Allocator + perf hygiene
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.8,expandable_segments:True
export OMP_NUM_THREADS=6

# Log important info to output log
echo "Script name:	eval_seg.sh"
echo "Running on node:	$(hostname -f)"
echo "In directory:	$(pwd)"
echo "Starting on:	$(date)"
echo "SLURM_JOB_ID:	${SLURM_JOB_ID:-N/A}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# Activate environment (edit to your own conda env name or path)
CONDA_ENV=/path/to/conda/env
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

echo "After conda activate:"
echo "  which python: $(which python || echo 'none')"
echo "  python --version: $(python --version 2>&1 || echo 'none')"

# Repo root: SLURM sets this to the directory `sbatch` was invoked from.
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
export PYTHONPATH=${REPO}:${PYTHONPATH}
cd "${REPO}"

echo "Checkpoint:  ${CKPT}"
echo "Test sets:   ${TEST_SETS}"
echo "Out dir:     ${OUT_DIR}"

# --cpu-bind=none avoids a "CPU binding outside of job step allocation" srun
# error seen on some nodes' cgroup setups.
srun --ntasks=1 --cpu-bind=none python scripts/evaluate.py \
    --ckpt "${CKPT}" \
    --config configs/base.yaml \
    --test_sets "${TEST_SETS}" \
    --out_dir "${OUT_DIR}" \
    --timestamp

echo "Finished at:	$(date)"

exit 0
