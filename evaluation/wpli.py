"""Weighted phase lag index of each group (Section II-E):
    python -m evaluation.wpli --groups CN
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

from model.datasets import OUT_ROOT, REPO_ROOT, load_subject_epochs

PAD_MS = 100.0
SFREQ = 500


def wpli_from_analytic(x: np.ndarray) -> np.ndarray:
    n_ch = x.shape[1]
    out = np.zeros((n_ch, n_ch))
    for i in range(1, n_ch):
        im = (x[:, i:i + 1] * np.conj(x[:, :i])).imag
        den = np.abs(im).mean(axis=(0, 2))
        out[i, :i] = np.divide(np.abs(im.mean(axis=(0, 2))), den, out=np.zeros_like(den), where=den > 0)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="wPLI of each group.")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--groups", nargs="*", default=["CN"], help="folders in the data root (paper: TSC HC)")
    p.add_argument("--out-dir", default=str(OUT_ROOT / "wpli"))
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pad = round(PAD_MS / 1000 * SFREQ)
    for group in args.groups:
        eeg = load_subject_epochs(Path(args.data_root) / group, -300.0 - PAD_MS, 600.0 + PAD_MS, SFREQ)
        subjects = sorted(eeg)
        mats = [wpli_from_analytic(hilbert(eeg[s]["eeg"].numpy(), axis=-1)[:, :, pad:-pad]) for s in subjects]
        np.savez(out / f"{group}.npz", wpli=np.mean(mats, axis=0), subjects=np.array(subjects))
        print(f"wrote {out / group}.npz ({len(subjects)} subjects)")


if __name__ == "__main__":
    main()
