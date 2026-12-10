"""Iteration over the trained folds of an experiment."""
from __future__ import annotations

from model.datasets import data_dir, experiment_groups, load_subject_epochs, output_dir
from model.trainer import get_device, load_checkpoint


def iter_trained_folds(experiment: str, groups, subdir: str, suffix: str, data_root=None, out_root=None):
    device, eeg = get_device(), None
    for group, spec in experiment_groups(experiment, groups).items():
        out = output_dir(experiment, group, out_root)
        (out / subdir).mkdir(parents=True, exist_ok=True)
        for k in range(1, len(spec["folds"]) + 1):
            dst, ckpt = out / subdir / f"fold{k}{suffix}", out / f"fold{k}.pth"
            if dst.exists() or not ckpt.exists():
                continue
            cfg, model = load_checkpoint(ckpt, device)
            if eeg is None:
                eeg = load_subject_epochs(data_dir(experiment, data_root), cfg.tmin_ms, cfg.tmax_ms, cfg.sfreq)
            yield group, spec, k, cfg, model, eeg, dst
