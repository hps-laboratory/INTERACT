"""Subject pairs and trial pairs with the same stimulus condition."""
from __future__ import annotations

import itertools

import torch


def directed_pairs(ids: list[str]) -> list[tuple[str, str]]:
    return [(s, t) for s, t in itertools.product(ids, ids) if s != t]


def _shared_conditions(source_cond: torch.Tensor, target_cond: torch.Tensor):
    for c in sorted(set(source_cond.tolist()) & set(target_cond.tolist())):
        yield (source_cond == c).nonzero(as_tuple=True)[0], (target_cond == c).nonzero(as_tuple=True)[0]


def condition_matched_epoch_pairs(source_cond: torch.Tensor, target_cond: torch.Tensor,
                                  generator: torch.Generator | None = None) -> list[tuple[int, int]]:
    pairs = []
    for s, t in _shared_conditions(source_cond, target_cond):
        if generator is None:
            pairs.append((s[0].item(), t[0].item()))
        else:
            s_idx = s[torch.randint(len(s), (1,), generator=generator)].item()
            t_idx = t[torch.randint(len(t), (1,), generator=generator)].item()
            pairs.append((s_idx, t_idx))
    return pairs


def matched_trial_indices(source_cond: torch.Tensor, target_cond: torch.Tensor) -> tuple[list[int], list[int]]:
    s_idx, t_idx = [], []
    for s, t in _shared_conditions(source_cond, target_cond):
        n = min(len(s), len(t))
        s_idx += s[:n].tolist()
        t_idx += t[:n].tolist()
    return s_idx, t_idx
