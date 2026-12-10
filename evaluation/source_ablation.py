"""Ablation of source channel (Section II-D5):
    python -m evaluation.source_ablation --experiment cn
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from scipy import stats
from statsmodels.stats.multitest import multipletests

from model.datasets import EXPERIMENTS, directed_pairs, matched_trial_indices
from model.INTERACT import CH_NAMES, N_BANDS, N_ELECTRODES, cyclic_electrode_masks, electrode_mask_to_channel_mask
from model.INTERACT.windowing import to_windows
from evaluation.utils.folds import iter_trained_folds

FDR_Q = 0.05


def _rows(e: int) -> list[int]:
    return [e + b * N_ELECTRODES for b in range(N_BANDS)]


def ablated_sources(source: torch.Tensor) -> torch.Tensor:
    batch = source.repeat(N_ELECTRODES + 1, 1, 1)
    for e in range(N_ELECTRODES):
        batch[e + 1, _rows(e)] = source[0, _rows(e)].mean(dim=-1, keepdim=True)
    return batch


def trial_deltas(model, source, target, masks) -> dict[tuple[int, int], float]:
    src = ablated_sources(source)
    tgt = target.expand_as(src)
    per_pattern: dict[tuple[int, int], list[float]] = {}
    for m in masks:
        recon, _ = model(tgt, src, target_channel_mask=electrode_mask_to_channel_mask(m).to(src.device))
        err = (to_windows(recon, model.window, model.stride) - to_windows(tgt, model.window, model.stride)) ** 2
        for t in m.nonzero(as_tuple=True)[0].tolist():
            mse = err[:, _rows(t)].mean(dim=(1, 2, 3))
            for s in range(N_ELECTRODES):
                per_pattern.setdefault((t, s), []).append((mse[s + 1] - mse[0]).item())
    return {key: float(np.mean(v)) for key, v in per_pattern.items()}


def test_pairs(deltas: dict[tuple[int, int], list[float]]) -> list[dict]:
    results = []
    for (t, s), diffs in sorted(deltas.items()):
        arr = np.array(diffs)
        sd = arr.std(ddof=1)
        results.append({"target": CH_NAMES[t], "source": CH_NAMES[s], "n_samples": len(arr),
                        "mean_delta": float(arr.mean()), "cohens_d": float(arr.mean() / sd) if sd > 0 else 0.0,
                        "p_value": float(stats.ttest_1samp(arr, 0.0, alternative="greater").pvalue) if sd > 0 else None})
    testable = [r for r in results if r["p_value"] is not None]
    rejected, p_fdr, _, _ = multipletests([r["p_value"] for r in testable], alpha=FDR_Q, method="fdr_bh")
    for r in results:
        r["p_fdr"], r["significant_fdr"] = None, False
    for r, rj, pf in zip(testable, rejected, p_fdr):
        r["p_fdr"], r["significant_fdr"] = float(pf), bool(rj)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Ablation of source channel.")
    p.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    p.add_argument("--groups", nargs="*")
    p.add_argument("--data-root")
    p.add_argument("--out-root")
    args = p.parse_args()
    for group, spec, k, cfg, model, eeg, dst in iter_trained_folds(
            args.experiment, args.groups, "ablation", ".json", args.data_root, args.out_root):
        t0 = time.time()
        device = next(model.parameters()).device
        masks = cyclic_electrode_masks(cfg.mask_n_electrodes)
        deltas: dict[tuple[int, int], list[float]] = {}
        with torch.no_grad():
            for s_id, t_id in directed_pairs(spec["test"]):
                s_idx, t_idx = matched_trial_indices(eeg[s_id]["cond"], eeg[t_id]["cond"])
                for si, ti in zip(s_idx, t_idx):
                    d = trial_deltas(model, eeg[s_id]["eeg"][si:si + 1].to(device),
                                     eeg[t_id]["eeg"][ti:ti + 1].to(device), masks)
                    for key, v in d.items():
                        deltas.setdefault(key, []).append(v)
        results = test_pairs(deltas)
        dst.write_text(json.dumps({"test_subjects": spec["test"], "fdr_q": FDR_Q, "results": results}, indent=1),
                       encoding="utf-8")
        print(f"{args.experiment} {group} fold{k}: {sum(r['significant_fdr'] for r in results)} significant pairs "
              f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
