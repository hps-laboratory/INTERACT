"""Hyperparameters of INTERACT and its training (defaults: values used in the paper, Section II-F)."""
from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class Config:
    tmin_ms: float = -300.0
    tmax_ms: float = 600.0
    sfreq: int = 500
    window_ms: float = 200.0
    stride_ms: float = 100.0
    d_model: int = 128
    n_heads: int = 4
    n1_depth: int = 1
    n2_depth: int = 4
    dff_mult: int = 4
    drop_rate: float = 0.03577512757000319
    base_time: float = 16.0
    use_positional_encoding: bool = True
    mask_n_electrodes: int = 8
    lr: float = 0.0009434783535824713
    batch_size: int = 16
    epochs: int = 150
    select_by_val_loss: bool = False
    eval_every: int = 5
    patience: int = 10
    seed: int = 0

    def samples(self, ms: float) -> int:
        return round(ms / 1000.0 * self.sfreq)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
