# Med-SeNaTra

Med-SeNaTra is a hierarchical vision transformer for medical image
segmentation. Instead of pooling or strided convolutions, each stage uses a
content-aware **spatial grouping layer** that merges tokens based on image
boundaries and semantics, so the encoder produces segmentation masks natively.

The architecture builds on SeNaTra from
[*Native Segmentation Vision Transformers*](https://research.nvidia.com/labs/dvl/projects/native-segmentation)
(Brasó, Ošep and Leal-Taixé).

This repository contains the code to train and evaluate the segmentation model.

## Installation

```bash
conda create -n med-senatra python=3.10
conda activate med-senatra

# CUDA 11.8 builds of torch and NATTEN (adjust tags for your setup)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
pip install natten==0.17.4+torch250cu118 \
    -f https://shi-labs.com/natten/wheels/cu118/torch2.5.0/ --trusted-host shi-labs.com
pip install -r requirements.txt

export PYTHONPATH=/path/to/Med-SeNaTra   # run everything from the repo root
```

## Data

Each split is one HDF5 file with two root datasets, `images` and `labels`, of
shape `(N, H, W)`. Volumes are stored as contiguous 2D slices, `volume_depth`
slices each (default 256), so 20 volumes give `N = 5120`.

Set your paths before running:

| File | Field | Points to |
|---|---|---|
| `configs/base.yaml` | `train_path`, `val_path` | Training / validation HDF5 |
| `configs/base.yaml` | `val_path_2` | Optional second co-registered modality (e.g. T2); `null` to disable |
| `configs/eval/test_sets.yaml` | `path`, `path_2` | Test HDF5 file(s) |
| `scripts/*_seg.sh` | `CONDA_ENV` | Your conda env (SLURM only) |

## Training

Configs are layered: `configs/base.yaml` holds the defaults and files in
`configs/experiments/` override them (later `--config` wins).

```bash
# smoke test: 2 epochs, 5 batches each
python scripts/train.py fit --config configs/base.yaml --config configs/experiments/debug.yaml

# full run
python scripts/train.py fit --config configs/base.yaml

# any value can be overridden inline
python scripts/train.py fit --config configs/base.yaml --trainer.max_epochs 100 --model.init_args.lr 1e-4
```

With SLURM (edit the `#SBATCH` header first, submit from the repo root):

```bash
mkdir -p out   # SLURM log directory
sbatch scripts/train_seg.sh [configs/experiments/<exp>.yaml]
```

Metrics and checkpoints go to `runs/senatra/version_N/`. To log to Weights &
Biases instead, `pip install wandb` and add `--config configs/experiments/wandb.yaml`.

Training starts from scratch by default. To start from the ImageNet-1k
pretrained SeNaTra-T backbone, download
[`senatra_t_imagenet1k.ckpt`](https://github.com/lucadrole/Med-SeNaTra/releases/download/v1.0/senatra_t_imagenet1k.ckpt)
and pass:

```bash
--model.init_args.load_backbone_ckp true --model.init_args.backbone_ckpt_path /path/to/senatra_t_imagenet1k.ckpt
```

Tip: elastic deformation augmentation generally does not help SeNaTra-based models.

## Evaluation

Per-volume Dice, HD95 and ASD on one or more test sets:

```bash
python scripts/evaluate.py \
    --ckpt runs/senatra/version_0/checkpoints/<ckpt>.ckpt \
    --config configs/base.yaml [--config configs/experiments/<exp>.yaml] \
    --test_sets configs/eval/test_sets.yaml \
    --out_dir results/eval
```

Pass the same config chain used for training (only its preprocessing settings
are read). Test sets are listed in a YAML file:

```yaml
test_sets:
  - name: my_test_set
    path: /path/to/test.hdf5
    path_2: null          # optional second modality
    volume_depth: 256     # optional override
    label_filter: [1, 6]  # optional: classes to average HD95/ASD over
```

To link the best checkpoint of each run to `best.ckpt` (by `val_dice_epoch`), run
`scripts/link_best_ckpt.sh [runs/senatra]` and pass
`--ckpt runs/senatra/version_N/checkpoints/best.ckpt`.

Results are written to `results_per_class.csv` and `results_summary.csv` in
`--out_dir`. On SLURM: `sbatch scripts/eval_seg.sh <ckpt> [test_sets.yaml] [out_dir]`.
