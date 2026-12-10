"""Experiment registry (data folder, split file, model variant) and paths."""
from __future__ import annotations

import json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_ROOT.parent
SPLIT_DIR = PACKAGE_ROOT / "configs" / "splits"
DATA_ROOT = REPO_ROOT / "data"
OUT_ROOT = REPO_ROOT / "outputs"

# Demonstration with open data (OpenNeuro ds006036, healthy controls; see data/README.md).
EXPERIMENTS = {
    "cn": {"data": "CN", "split": "cn_age_groups", "positional_encoding": True},
    "cn_no_pe": {"data": "CN", "split": "cn_age_groups", "positional_encoding": False, "groups": ["A"]},
}
# Experiments of the paper. The clinical data (data/TSC, data/HC) are not publicly available.
PAPER_EXPERIMENTS = {
    "tsc": {"data": "TSC", "split": "paper/tsc_age_groups", "positional_encoding": True},
    "hc": {"data": "HC", "split": "paper/hc_age_groups", "positional_encoding": True},
    "tsc_no_pe": {"data": "TSC", "split": "paper/tsc_age_groups", "positional_encoding": False, "groups": ["A"]},
    "hc_no_pe": {"data": "HC", "split": "paper/hc_age_groups", "positional_encoding": False, "groups": ["A'"]},
    "tsc_subject_reduction": {"data": "TSC", "split": "paper/tsc_subject_reduction", "positional_encoding": True},
    "hc_random12_5fold": {"data": "HC", "split": "paper/hc_random12_5fold", "positional_encoding": True},
}
EXPERIMENTS.update(PAPER_EXPERIMENTS)


def load_split(name: str) -> dict:
    return json.loads((SPLIT_DIR / f"{name}.json").read_text(encoding="utf-8"))


def experiment_groups(experiment: str, groups: list[str] | None = None) -> dict[str, dict]:
    exp = EXPERIMENTS[experiment]
    all_groups = load_split(exp["split"])["groups"]
    return {g: all_groups[g] for g in groups or exp.get("groups") or all_groups}


def data_dir(experiment: str, data_root: str | Path | None = None) -> Path:
    return Path(data_root or DATA_ROOT) / EXPERIMENTS[experiment]["data"]


def output_dir(experiment: str, group: str, out_root: str | Path | None = None) -> Path:
    return Path(out_root or OUT_ROOT) / experiment / group.replace("'", "p")
