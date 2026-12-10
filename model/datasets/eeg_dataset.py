"""Loading of the preprocessed trials (data/<group>/*.pt; see data/README.md)."""
from __future__ import annotations

from pathlib import Path

import torch

FILE_TMIN_MS = -1000.0
SFREQ = 500


def load_subject_epochs(data_dir: str | Path, tmin_ms: float = -300.0, tmax_ms: float = 600.0,
                        sfreq: int = SFREQ) -> dict[str, dict[str, torch.Tensor]]:
    start = round((tmin_ms - FILE_TMIN_MS) / 1000 * sfreq)
    end = round((tmax_ms - FILE_TMIN_MS) / 1000 * sfreq)
    files = sorted(Path(data_dir).glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"no .pt files in {data_dir}")
    eeg, cond = {}, {}
    for path in files:
        sid = path.stem.split("_")[0]
        d = torch.load(path, weights_only=True)
        eeg.setdefault(sid, []).append(d["EEG"][:, :, start:end].float())
        cond.setdefault(sid, []).append(d["label"].argmax(dim=-1))
    out = {s: {"eeg": torch.cat(eeg[s]), "cond": torch.cat(cond[s])} for s in eeg}
    print(f"loaded {len(out)} subjects ({sum(len(v['eeg']) for v in out.values())} trials) from {data_dir}")
    return out
