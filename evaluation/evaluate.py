"""Attention weights and reconstruction errors on the test subjects (Section II-D):
    python -m evaluation.evaluate --experiment cn
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from model.datasets import EXPERIMENTS, directed_pairs, matched_trial_indices
from model.INTERACT import cyclic_electrode_masks, electrode_mask_to_channel_mask
from evaluation.utils.folds import iter_trained_folds


def pair_forward(model, eeg, source_id, target_id, masks, batch_size=32):
    device = next(model.parameters()).device
    s_idx, t_idx = matched_trial_indices(eeg[source_id]["cond"], eeg[target_id]["cond"])
    src_all, tgt_all = eeg[source_id]["eeg"][s_idx], eeg[target_id]["eeg"][t_idx]
    attn, sq, cnt = [], [], []
    for m in masks:
        ch = electrode_mask_to_channel_mask(m).to(device)
        acc, sq_sum, count = 0.0, 0.0, 0
        for i in range(0, len(s_idx), batch_size):
            src, tgt = src_all[i:i + batch_size].to(device), tgt_all[i:i + batch_size].to(device)
            recon, attn_w = model(tgt, src, target_channel_mask=ch)
            acc = acc + attn_w[-1].cpu().double().sum(dim=0)
            diff = recon[:, ch] - tgt[:, ch]
            sq_sum += diff.cpu().double().pow(2).sum().item()
            count += diff.numel()
        attn.append((acc / len(s_idx)).numpy())
        sq.append(sq_sum)
        cnt.append(count)
    return np.stack(attn), sq, cnt, len(s_idx)


def main() -> None:
    p = argparse.ArgumentParser(description="Attention weights and reconstruction errors on the test subjects.")
    p.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    p.add_argument("--groups", nargs="*")
    p.add_argument("--data-root")
    p.add_argument("--out-root")
    args = p.parse_args()
    for group, spec, k, cfg, model, eeg, dst in iter_trained_folds(
            args.experiment, args.groups, "eval", ".npz", args.data_root, args.out_root):
        t0 = time.time()
        subjects, masks = spec["test"], cyclic_electrode_masks(cfg.mask_n_electrodes)
        pairs = directed_pairs(subjects)
        with torch.no_grad():
            res = [pair_forward(model, eeg, s, t, masks) for s, t in pairs]
        attn = np.stack([np.mean([r[0] for r, pp in zip(res, pairs) if pp[1] == t], axis=0) for t in subjects])
        np.savez(dst, attn=attn.astype(np.float32), targets=np.array(subjects), pairs=np.array(pairs),
                 sq=np.array([r[1] for r in res]), cnt=np.array([r[2] for r in res]),
                 n_trials=np.array([r[3] for r in res]),
                 gates=np.array([v.item() for v in model.pos_embed.gates().values()]))
        print(f"{args.experiment} {group} fold{k}: {len(pairs)} pairs ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
