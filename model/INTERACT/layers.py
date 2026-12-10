"""Attention layers. Attention is computed among the 57 EEG signals within each time window."""
from __future__ import annotations

import torch
import torch.nn as nn


def _fold_windows(x: torch.Tensor) -> torch.Tensor:
    n, c, l, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(n * l, c, d)


def _unfold_windows(x: torch.Tensor, n: int) -> torch.Tensor:
    nl, c, d = x.shape
    return x.view(n, nl // n, c, d).permute(0, 2, 1, 3)


class Add_Norm(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, sublayer_out: torch.Tensor) -> torch.Tensor:
        return self.norm(x + sublayer_out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dff_mult: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dff_mult * d_model)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(dff_mult * d_model, d_model)
        self.add_norm = Add_Norm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_norm(x, self.fc2(self.activation(self.fc1(x))))


class ChannelAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, drop_rate: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.add_norm = Add_Norm(d_model)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = _fold_windows(x)
        attn_out, _ = self.attention(x_flat, x_flat, x_flat)
        return _unfold_windows(self.dropout(self.add_norm(x_flat, attn_out)), x.shape[0])


class SourceTargetChannelAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, drop_rate: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.add_norm = Add_Norm(d_model)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, c, l, _ = query.shape
        q_flat, kv_flat = _fold_windows(query), _fold_windows(context)
        attn_out, attn_w = self.attention(q_flat, kv_flat, kv_flat, need_weights=True)
        out = _unfold_windows(self.dropout(self.add_norm(q_flat, attn_out)), n)
        return out, attn_w.view(n, l, c, c)


class ChannelSelfAttnLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, drop_rate: float, dff_mult: int):
        super().__init__()
        self.channel_attn = ChannelAttention(d_model, n_heads, drop_rate)
        self.channel_ff = FeedForward(d_model, dff_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.channel_ff(self.channel_attn(x))


class SelfAttnBlocks(nn.Module):
    def __init__(self, d_model: int, n_heads: int, drop_rate: float, dff_mult: int, depth: int):
        super().__init__()
        self.layers = nn.ModuleList([ChannelSelfAttnLayer(d_model, n_heads, drop_rate, dff_mult) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class CrossAttnBlocks(nn.Module):
    def __init__(self, d_model: int, n_heads: int, drop_rate: float, dff_mult: int, depth: int):
        super().__init__()
        self.attn_layers = nn.ModuleList([SourceTargetChannelAttention(d_model, n_heads, drop_rate) for _ in range(depth)])
        self.ff_layers = nn.ModuleList([FeedForward(d_model, dff_mult) for _ in range(depth)])

    def forward(self, target: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attn_w = []
        for attn_layer, ff in zip(self.attn_layers, self.ff_layers):
            target, w = attn_layer(target, source)
            target = ff(target)
            attn_w.append(w)
        return target, attn_w
