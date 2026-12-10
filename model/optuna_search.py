"""Hyperparameter search with Optuna (Section II-F):
    python -m model.optuna_search
"""
from __future__ import annotations

import argparse
import dataclasses
import statistics
from pathlib import Path

import optuna

from model.config import Config
from model.datasets import OUT_ROOT, REPO_ROOT, load_split, load_subject_epochs
from model.trainer import get_device, run_fold


def main() -> None:
    p = argparse.ArgumentParser(description="Hyperparameter search with Optuna.")
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "TSC"))
    p.add_argument("--split", default="paper/optuna_tsc", help="split file in model/configs/splits with a group \"search\"")
    p.add_argument("--n-trials", type=int, default=30)
    p.add_argument("--search-folds", type=int, default=2)
    p.add_argument("--trial-epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--storage")
    p.add_argument("--study-name", default="interact_search")
    p.add_argument("--out-dir", default=str(OUT_ROOT / "optuna"))
    args = p.parse_args()

    device, base = get_device(), Config()
    eeg = load_subject_epochs(args.data_dir, base.tmin_ms, base.tmax_ms, base.sfreq)
    folds = load_split(args.split)["groups"]["search"]["folds"][: args.search_folds]

    def objective(trial: optuna.Trial) -> float:
        cfg = dataclasses.replace(
            base, epochs=args.trial_epochs, patience=args.patience, select_by_val_loss=True,
            lr=trial.suggest_float("lr", 1e-5, 1e-3, log=True),
            d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
            n_heads=trial.suggest_categorical("n_heads", [4, 8]),
            n1_depth=trial.suggest_int("n1_depth", 1, 4),
            n2_depth=trial.suggest_int("n2_depth", 1, 4),
            dff_mult=trial.suggest_int("dff_mult", 2, 6),
            drop_rate=trial.suggest_float("drop_rate", 0.0, 0.3),
        )
        losses = []
        for i, fold in enumerate(folds, start=1):
            history = run_fold(cfg, fold["train"], fold["val"], eeg, device,
                               Path(args.out_dir) / f"trial{trial.number}", fold_tag=f"fold{i}")
            losses += [h["val_loss"] for h in history if h["val_loss"] is not None][-1:]
        if not losses:
            raise optuna.TrialPruned()
        return statistics.mean(losses)

    if args.storage:
        Path(args.storage.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="minimize", storage=args.storage, study_name=args.study_name,
                                load_if_exists=args.storage is not None)
    study.optimize(objective, n_trials=args.n_trials)
    print(f"best value: {study.best_trial.value}\nbest params: {study.best_trial.params}")


if __name__ == "__main__":
    main()
