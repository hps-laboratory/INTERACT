"""Electrode masks: random (training), fixed (validation), and the 19 cyclic patterns of the evaluation."""
from __future__ import annotations

import torch

from .electrode_coords import N_BANDS, N_ELECTRODES


def electrode_mask_to_channel_mask(electrode_mask: torch.Tensor) -> torch.Tensor:
    return electrode_mask.repeat(N_BANDS)


def sample_electrode_mask(n_mask: int, generator: torch.Generator | None = None) -> torch.Tensor:
    mask = torch.zeros(N_ELECTRODES, dtype=torch.bool)
    mask[torch.randperm(N_ELECTRODES, generator=generator)[:n_mask]] = True
    return mask


def fixed_validation_mask(seed: int, n_mask: int) -> torch.Tensor:
    return sample_electrode_mask(n_mask, generator=torch.Generator().manual_seed(seed))


def cyclic_electrode_masks(n_mask: int = 8) -> list[torch.Tensor]:
    masks = []
    for p in range(N_ELECTRODES):
        m = torch.zeros(N_ELECTRODES, dtype=torch.bool)
        m[[(p + i) % N_ELECTRODES for i in range(n_mask)]] = True
        masks.append(m)
    return masks
