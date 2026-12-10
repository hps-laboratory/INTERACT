"""Train the models of an experiment (one model per fold):
    python -m model.train --experiment cn
"""
from __future__ import annotations

import argparse
import time

from model.config import Config
from model.datasets import EXPERIMENTS, data_dir, experiment_groups, load_subject_epochs, output_dir
from model.trainer import get_device, run_fold


def main() -> None:
    p = argparse.ArgumentParser(description="Train the models of an experiment (one model per fold).")
    p.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    p.add_argument("--groups", nargs="*")
    p.add_argument("--folds", nargs="*", type=int)
    p.add_argument("--data-root")
    p.add_argument("--out-root")
    p.add_argument("--epochs", type=int)
    p.add_argument("--device", help="cuda, cpu or mps (default: cuda if available, otherwise cpu)")
    p.add_argument("--skip-completed", action="store_true")
    args = p.parse_args()

    cfg = Config(use_positional_encoding=EXPERIMENTS[args.experiment]["positional_encoding"])
    if args.epochs:
        cfg.epochs = args.epochs
    device = get_device(args.device)
    print(f"device: {device}\nconfig: {cfg.to_dict()}")
    eeg = load_subject_epochs(data_dir(args.experiment, args.data_root), cfg.tmin_ms, cfg.tmax_ms, cfg.sfreq)

    for group, spec in experiment_groups(args.experiment, args.groups).items():
        out = output_dir(args.experiment, group, args.out_root)
        for k, fold in enumerate(spec["folds"], start=1):
            if (args.folds and k not in args.folds) or (args.skip_completed and (out / f"fold{k}.pth").exists()):
                continue
            print(f"=== {args.experiment} {group} fold {k}/{len(spec['folds'])}: train={fold['train']} test={spec['test']}")
            t0 = time.time()
            run_fold(cfg, fold["train"], fold["val"], eeg, device, out, fold_tag=f"fold{k}")
            print(f"[timing] {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
