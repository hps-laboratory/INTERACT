"""Gated positional encoding of time windows, electrode positions, and frequency bands (Eq. 2)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .electrode_coords import N_BANDS, N_CHANNELS, N_ELECTRODES, compute_omega_max, get_electrode_coords


def time_positional_encoding(n_windows: int, d_model: int, base: float = 16.0) -> torch.Tensor:
    position = torch.arange(n_windows, dtype=torch.float32).unsqueeze(1)
    angles = position / torch.pow(base, torch.arange(0, d_model, 2, dtype=torch.float32) / d_model)
    pe = torch.zeros(n_windows, d_model)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe


def spatial_positional_encoding(coords, d_model: int, omega_0: float = 1.0) -> torch.Tensor:
    assert d_model % 4 == 0
    coords = torch.as_tensor(coords, dtype=torch.float32)
    omega_max = compute_omega_max(coords.numpy())
    phi = torch.arccos(torch.clamp(coords[:, 2], -1.0 + 1e-6, 1.0 - 1e-6))
    theta = torch.atan2(coords[:, 1], coords[:, 0])
    n_freq = d_model // 4
    omegas = omega_0 * (omega_max / omega_0) ** (torch.arange(n_freq, dtype=torch.float32) / (n_freq - 1))
    pe = torch.zeros(coords.shape[0], d_model)
    for f, omega in enumerate(omegas):
        pe[:, 4 * f:4 * f + 4] = torch.stack([torch.sin(theta * omega), torch.cos(theta * omega),
                                              torch.sin(phi * omega), torch.cos(phi * omega)], dim=1)
    return pe


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, n_windows: int, base_time: float = 16.0, use_positional_encoding: bool = True):
        super().__init__()
        self.use_positional_encoding = use_positional_encoding
        channels = torch.arange(N_CHANNELS)
        pe_space = spatial_positional_encoding(get_electrode_coords(), d_model)[channels % N_ELECTRODES]
        self.register_buffer("pe_time", time_positional_encoding(n_windows, d_model, base=base_time))
        self.register_buffer("pe_space", pe_space)
        self.register_buffer("band_idx", channels // N_ELECTRODES)
        # Created also without positional encoding to keep the random initialization of the other modules.
        self.band_embedding = nn.Embedding(N_BANDS, d_model)
        for name in ("g_time", "g_space", "g_band"):
            if use_positional_encoding:
                self.register_parameter(name, nn.Parameter(torch.zeros(1)))
            else:
                self.register_buffer(name, torch.zeros(1))

    def gates(self) -> dict[str, torch.Tensor]:
        return {"g_time": self.g_time.detach(), "g_space": self.g_space.detach(), "g_band": self.g_band.detach()}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_positional_encoding:
            return x
        return (x + self.g_time * self.pe_time[None, None] + self.g_space * self.pe_space[None, :, None]
                + self.g_band * self.band_embedding(self.band_idx)[None, :, None])
