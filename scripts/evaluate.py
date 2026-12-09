"""Evaluate a trained SeNaTraSegmentationModule checkpoint on one or more held-out
test sets: per-volume Dice/HD95/ASD (see
SeNaTraSegmentationModule._compute_volume_metrics).

Usage:
    python scripts/evaluate.py \
        --ckpt runs/best.ckpt \
        --config configs/base.yaml --config configs/experiments/<exp>.yaml \
        --test_sets configs/eval/test_sets.yaml \
        --out_dir results/eval
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml
from jsonargparse import ActionConfigFile, ArgumentParser as JsonArgumentParser

import lightning.pytorch as pl

from src.datamodules.datasets import BiomedDataModule
from src.tasks.segmentation import SeNaTraSegmentationModule

# Fields BiomedDataModule needs to reconstruct the same preprocessing used at
# training time; everything else (train/val paths, batch_size, ...) is irrelevant
# to a test-only run.
DATA_PREPROC_FIELDS = [
    "img_size", "input_mode", "data_key", "label_key", "volumetric",
    "volume_input_mode", "crop_size", "whole_size", "volume_depth",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="Path to a SeNaTraSegmentationModule .ckpt")
    p.add_argument("--config", action="append", required=True,
                   help="Training config file(s) used to produce --ckpt (repeatable, same layering as scripts/train.py)")
    p.add_argument("--test_sets", required=True, help="YAML with a top-level `test_sets:` list")
    p.add_argument("--out_dir", default="results/eval")
    p.add_argument("--timestamp", action="store_true",
                   help="Append a YYYYMMDD_HHMMSS subdir to --out_dir, so repeated runs don't overwrite each other")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--metrics", default="dice,hd95,asd")
    p.add_argument("--voxel_spacing", type=float, default=1.0)
    return p.parse_args()


def read_data_preproc_args(config_paths):
    """Resolve `data.init_args` from the same --config chain used for training,
    via jsonargparse so the merge semantics (later file wins) exactly match
    LightningCLI's — see configs/base.yaml's header for the override rules.
    """
    parser = JsonArgumentParser()
    parser.add_argument("--config", action=ActionConfigFile)
    parser.add_subclass_arguments(pl.LightningDataModule, "data", fail_untyped=False)
    parser.add_argument("--model", type=dict, default={})
    parser.add_argument("--trainer", type=dict, default={})
    parser.add_argument("--seed_everything", type=int, default=0)

    args = []
    for cfg in config_paths:
        args += ["--config", cfg]
    cfg = parser.parse_args(args)
    init_args = dict(cfg.data.init_args)
    return {k: v for k, v in init_args.items() if k in DATA_PREPROC_FIELDS}


def load_test_sets(path):
    with open(path) as f:
        spec = yaml.safe_load(f)
    return spec["test_sets"]


def evaluate_test_set(model, data_preproc, entry, metrics, voxel_spacing):
    dm = BiomedDataModule(
        train_path=entry["path"],  # unused by the 'test' branch of setup(); harmless
        test_path=entry["path"],
        test_path_2=entry.get("path_2"),
        test_2_name=entry.get("name_2", "t2"),
        volume_depth=entry.get("volume_depth", data_preproc.get("volume_depth", 256)),
        **{k: v for k, v in data_preproc.items() if k != "volume_depth"},
    )
    dm.setup("test")

    label_filter = entry.get("label_filter")
    results = {
        entry["name"]: model._compute_volume_metrics(
            dm.test_dataset, metrics=metrics, voxel_spacing=voxel_spacing, label_filter=label_filter,
        )
    }
    if dm.test_dataset_2 is not None:
        results[f"{entry['name']}_{entry.get('name_2', 't2')}"] = model._compute_volume_metrics(
            dm.test_dataset_2, metrics=metrics, voxel_spacing=voxel_spacing, label_filter=label_filter,
        )
    return results


def write_csvs(all_results, metrics, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "results_per_class.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_set", "class"] + list(metrics))
        for test_set, res in all_results.items():
            num_classes = len(next(iter(res["per_class"].values())))
            for c in range(num_classes):
                writer.writerow([test_set, c] + [res["per_class"][m][c] for m in metrics])

    with open(out_dir / "results_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_set"] + [f"mean_{m}" for m in metrics]
                         + [f"degenerate_{m}" for m in metrics] + ["num_volumes"])
        for test_set, res in all_results.items():
            writer.writerow(
                [test_set] + [res["mean"][m] for m in metrics]
                + [res["degenerate"][m] for m in metrics] + [res["num_volumes"]]
            )


def print_table(all_results, metrics):
    header = f"{'test_set':<24}" + "".join(f"{m:>12}" for m in metrics)
    print(header)
    print("-" * len(header))
    for test_set, res in all_results.items():
        print(f"{test_set:<24}" + "".join(f"{res['mean'][m]:>12.4f}" for m in metrics))


def main():
    args = parse_args()
    metrics = tuple(args.metrics.split(","))
    device = torch.device(args.device)

    model = SeNaTraSegmentationModule.load_from_checkpoint(args.ckpt, map_location=device)
    model.to(device).eval()

    data_preproc = read_data_preproc_args(args.config)
    test_sets = load_test_sets(args.test_sets)

    all_results = {}
    for entry in test_sets:
        all_results.update(evaluate_test_set(model, data_preproc, entry, metrics, args.voxel_spacing))

    out_dir = Path(args.out_dir)
    if args.timestamp:
        out_dir = out_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    write_csvs(all_results, metrics, out_dir)
    print(f"\nWrote results to {out_dir}\n")
    print_table(all_results, metrics)


if __name__ == "__main__":
    sys.exit(main())
