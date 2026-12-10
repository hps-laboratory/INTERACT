"""Heatmaps and scalp connectivity diagrams."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from model.INTERACT import CH_NAMES, N_ELECTRODES
from model.INTERACT.electrode_coords import get_electrode_coords

BAND_SYMBOLS = ["θ", "α", "β"]


def electrode_layout_2d() -> np.ndarray:
    coords = get_electrode_coords()
    phi = np.arccos(np.clip(coords[:, 2], -1.0 + 1e-6, 1.0 - 1e-6))
    theta = np.arctan2(coords[:, 1], coords[:, 0])
    return np.stack([phi * np.cos(theta), phi * np.sin(theta)], axis=1)


def draw_heatmap(ax, w: np.ndarray, cmap: str, xlabel: str, ylabel: str, cbar_label: str, label_fs: float = 3.8):
    w = np.abs(w)
    shown = np.where(w == 0, -1.0, w)
    cm = plt.get_cmap(cmap).with_extremes(under="white")
    n = 3 * N_ELECTRODES
    edges = np.arange(n + 1) - 0.5
    im = ax.pcolormesh(edges, edges, shown, cmap=cm, vmin=0, vmax=w.max(), edgecolors="0.85", linewidth=0.2)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    for b in (1, 2):
        ax.axhline(b * N_ELECTRODES - 0.5, color="0.3", linewidth=0.7)
        ax.axvline(b * N_ELECTRODES - 0.5, color="0.3", linewidth=0.7)
    labels = [CH_NAMES[i % N_ELECTRODES] for i in range(n)]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=label_fs, rotation=90)
    ax.set_yticklabels(labels, fontsize=label_fs)
    ax.tick_params(length=1, width=0.3, pad=1)
    for b, name in enumerate(BAND_SYMBOLS):
        center = b * N_ELECTRODES + (N_ELECTRODES - 1) / 2
        ax.text(center, -4, name, ha="center", va="bottom", fontsize=9)
        ax.text(-5, center, name, ha="right", va="center", fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8, labelpad=26)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=6, width=0.3, length=1.5)
    cb.set_label(cbar_label, fontsize=7)


def draw_connectivity_diagram(ax, w: np.ndarray, node_size: float = 3, fontsize: float = 6.5,
                              linewidth: float = 0.7, arrow_scale: float = 6.0, shrink: float = 5.0,
                              directed: bool = True) -> None:
    style = "-|>" if directed else "-"
    w = np.abs(w)
    pos = electrode_layout_2d()
    head_r = float(np.linalg.norm(pos, axis=1).max()) * 1.15
    ax.add_patch(plt.Circle((0, 0), head_r, fill=False, color="black", linewidth=1.2, zorder=1))
    ax.plot([-head_r * 0.12, 0, head_r * 0.12], [head_r * 0.98, head_r * 1.15, head_r * 0.98], color="black",
            linewidth=1.2, zorder=1)
    ax.scatter(pos[:, 0], pos[:, 1], s=node_size, color="gray", zorder=3)
    for e in range(N_ELECTRODES):
        ax.annotate(CH_NAMES[e], pos[e], fontsize=fontsize, ha="center", va="center", zorder=4)
    for r, c in zip(*np.nonzero(w)):
        t_band, t_el = r // N_ELECTRODES, r % N_ELECTRODES
        s_band, s_el = c // N_ELECTRODES, c % N_ELECTRODES
        color = "tab:blue" if t_band == s_band else "lightskyblue"
        if t_el == s_el:
            p = pos[t_el]
            norm = np.linalg.norm(p)
            outward = p / norm if norm > 1e-6 else np.array([1.0, 0.0])
            ax.annotate("", xy=p, xytext=p + outward * head_r * (0.06 + 0.03 * abs(t_band - s_band)),
                        arrowprops=dict(arrowstyle=style, color=color, linewidth=linewidth, mutation_scale=arrow_scale,
                                        connectionstyle="arc3,rad=2.2"), zorder=2)
            continue
        ax.annotate("", xy=pos[s_el], xytext=pos[t_el],
                    arrowprops=dict(arrowstyle=style, color=color, linewidth=linewidth, mutation_scale=arrow_scale,
                                    shrinkA=shrink, shrinkB=shrink,
                                    connectionstyle=f"arc3,rad={0.1 + 0.08 * (t_band - s_band)}"), zorder=2)
    ax.set_xlim(-head_r * 1.3, head_r * 1.3)
    ax.set_ylim(-head_r * 1.2, head_r * 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
