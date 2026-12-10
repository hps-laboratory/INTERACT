"""Channel names and order, and electrode coordinates of the 10-20 system on the unit sphere."""
from __future__ import annotations

import numpy as np

CH_NAMES = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']
BAND_NAMES = ['theta', 'alpha', 'beta']
MONTAGE_RENAME = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}

N_ELECTRODES = len(CH_NAMES)
N_BANDS = len(BAND_NAMES)
N_CHANNELS = N_BANDS * N_ELECTRODES
CHANNEL_LABELS = [f"{BAND_NAMES[c // N_ELECTRODES]}_{CH_NAMES[c % N_ELECTRODES]}" for c in range(N_CHANNELS)]


def get_electrode_coords() -> np.ndarray:
    import mne

    ch_pos = mne.channels.make_standard_montage('standard_1020').get_positions()['ch_pos']
    coords = np.array([ch_pos[MONTAGE_RENAME.get(name, name)] for name in CH_NAMES], dtype=np.float64)
    return coords / np.linalg.norm(coords, axis=1, keepdims=True)


def compute_omega_max(coords: np.ndarray) -> float:
    dots = np.clip(coords @ coords.T, -1.0, 1.0)
    np.fill_diagonal(dots, -1.0)
    return float(2.0 * np.pi / np.arccos(dots).min())
