"""Standardized attention matrix, extraction of the top z% elements, and connectivity concentration (Eq. 3)."""
from __future__ import annotations

from collections import Counter

import numpy as np

from model.INTERACT import CH_NAMES, N_BANDS, N_CHANNELS, N_ELECTRODES, cyclic_electrode_masks


def col_standardize(w: np.ndarray) -> np.ndarray:
    return (w - w.mean(axis=0, keepdims=True)) / (w.std(axis=0, keepdims=True) + 1e-8)


def keep_top_percent_abs(w: np.ndarray, percent: float) -> np.ndarray:
    flat = np.abs(w).ravel()
    k = max(int(round(flat.size * percent)), 1)
    return w * (np.abs(w) >= np.sort(flat)[::-1][k - 1])


def top_lower_triangle(w: np.ndarray, n: int = 32) -> np.ndarray:
    lower = np.tril(np.ones_like(w, dtype=bool), k=-1)
    keep = np.argsort(np.where(lower, w, -np.inf).ravel())[::-1][:n]
    out = np.zeros_like(w)
    out.flat[keep] = w.flat[keep]
    return out


def stitch(raw: np.ndarray, mask_n: int = 8) -> np.ndarray:
    out = np.zeros((raw.shape[1], N_CHANNELS, N_CHANNELS))
    for p, m in enumerate(cyclic_electrode_masks(mask_n)):
        w_std = np.stack([col_standardize(x) for x in raw[p]])
        for e in m.nonzero(as_tuple=True)[0].tolist():
            rows = [e + b * N_ELECTRODES for b in range(N_BANDS)]
            out[:, rows] += w_std[:, rows] / mask_n
    return out


def top_cells(matrix: np.ndarray, percent: float = 0.01) -> list[tuple[int, int]]:
    rows, cols = np.nonzero(keep_top_percent_abs(matrix, percent))
    return list(zip(rows.tolist(), cols.tolist()))


def concentration(cells: list[tuple[int, int]]) -> dict[str, float]:
    c = Counter(CH_NAMES[r % N_ELECTRODES] for r, _ in cells)
    return {e: 100 * c[e] / len(cells) for e in CH_NAMES}


def windows_concentration(stitched: np.ndarray, percent: float = 0.01) -> tuple[dict, list[dict]]:
    per_w = [top_cells(w, percent) for w in stitched]
    return concentration([x for cells in per_w for x in cells]), [concentration(c) for c in per_w]


def mean_dict(ds: list[dict[str, float]]) -> dict[str, float]:
    return {e: float(np.mean([d[e] for d in ds])) for e in CH_NAMES}


def ranked(pct: dict[str, float], k: int | None = None) -> list[tuple[str, float]]:
    out = sorted(((e, round(v, 1)) for e, v in pct.items() if v > 0), key=lambda x: -x[1])
    return out[:k] if k else out
