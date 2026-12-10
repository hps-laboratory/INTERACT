"""INTERACT: reconstruction of masked target channels from the source EEG via cross-attention (Fig. 1)."""
from __future__ import annotations

import torch
import torch.nn as nn

from . import windowing
from .layers import CrossAttnBlocks, SelfAttnBlocks
from .positional_encoding import PositionalEmbedding


class INTERACT(nn.Module):
    def __init__(self, epoch_len: int, window: int, stride: int, d_model: int = 128, n_heads: int = 4,
                 drop_rate: float = 0.036, dff_mult: int = 4, n1_depth: int = 1, n2_depth: int = 4,
                 base_time: float = 16.0, use_positional_encoding: bool = True):
        super().__init__()
        self.epoch_len, self.window, self.stride = epoch_len, window, stride
        n_windows = windowing.num_windows(epoch_len, window, stride)
        # The creation order below determines the random initialization (see docs/implementation.md).
        self.segment_embed = nn.Linear(window, d_model)
        self.pos_embed = PositionalEmbedding(d_model, n_windows, base_time, use_positional_encoding)
        self.source_blocks = SelfAttnBlocks(d_model, n_heads, drop_rate, dff_mult, n1_depth)
        self.target_blocks = SelfAttnBlocks(d_model, n_heads, drop_rate, dff_mult, n1_depth)
        self.cross_blocks = CrossAttnBlocks(d_model, n_heads, drop_rate, dff_mult, n2_depth)
        self.output_proj = nn.Linear(d_model, window)
        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.02)

    def forward(self, target: torch.Tensor, source: torch.Tensor, target_channel_mask: torch.Tensor | None = None):
        t_emb = self.segment_embed(windowing.to_windows(target, self.window, self.stride))
        s_emb = self.segment_embed(windowing.to_windows(source, self.window, self.stride))
        if target_channel_mask is not None:
            t_emb = t_emb.clone()
            t_emb[:, target_channel_mask] = self.mask_token
        recon, attn_w = self.cross_blocks(self.target_blocks(self.pos_embed(t_emb)),
                                          self.source_blocks(self.pos_embed(s_emb)))
        return windowing.overlap_add(self.output_proj(recon), self.stride, self.epoch_len), attn_w
