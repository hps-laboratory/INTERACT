"""Division of a trial into overlapping windows and Hann-weighted overlap-add."""
from __future__ import annotations

import torch


def num_windows(total_len: int, window: int, stride: int) -> int:
    assert total_len >= window and (total_len - window) % stride == 0
    return (total_len - window) // stride + 1


def to_windows(x: torch.Tensor, window: int, stride: int) -> torch.Tensor:
    return x.unfold(-1, window, stride)


def overlap_add(windows: torch.Tensor, stride: int, total_len: int) -> torch.Tensor:
    n, c, n_win, window = windows.shape
    hann = torch.hann_window(window, periodic=False, device=windows.device, dtype=windows.dtype)
    out = windows.new_zeros(n, c, total_len)
    weight = windows.new_zeros(total_len)
    for i in range(n_win):
        out[..., i * stride:i * stride + window] += windows[:, :, i] * hann
        weight[i * stride:i * stride + window] += hann
    return out / weight.clamp_min(1e-8)
