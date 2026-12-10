# Data

The clinical EEG data used in the paper (12 patients with tuberous sclerosis complex and 47 healthy
controls) cannot be made publicly available. This repository therefore runs the same pipeline on an
open dataset recorded under similar conditions:

> **OpenNeuro ds006036** — *A complementary dataset of open-eyes EEG recordings in a
> photo-stimulation setting from: Alzheimer's disease, Frontotemporal dementia and Healthy subjects*
> (Ntetska et al.), version 1.1.0, license CC0.
> https://openneuro.org/datasets/ds006036 · doi:10.18112/openneuro.ds006036.v1.1.0 ·
> data descriptor: https://doi.org/10.3390/data10050064

Only the 29 healthy controls (`Group` = C in `participants.tsv`; 57–78 years, 67.9 ± 5.4 years,
18 male and 11 female) are used. Nothing in `data/` except this file is tracked by git; the data are
downloaded and preprocessed by the scripts (`./reproduce.sh` runs these steps and then the
training and evaluation; see the README of the repository):

```bash
python preprocessing/download_ds006036.py                 # -> data/raw/ds006036 (about 0.4 GB)
python preprocessing/preprocess.py --bids-root data/raw/ds006036 --out-dir data/CN
python preprocessing/make_splits.py                       # -> model/configs/splits/cn_age_groups.json (already in the repository)
```

```
data/
├── raw/ds006036/          BIDS dataset as downloaded (participants.tsv, sub-0XX/eeg/*.set, *.fdt, *_events.tsv)
└── CN/
    ├── sub-0XX.pt         preprocessed trials of one subject (29 subjects, 1,437 trials)
    └── qc.csv             number of trials, removed ICA components, and interpolated channels per subject
```

## Correspondence with the data of the paper

| | Paper (not public) | This repository (ds006036, healthy controls) |
|---|---|---|
| Subjects | 12 TSC (1–47 years), 47 HC (21–55 years) | 29 healthy controls (57–78 years) |
| EEG system | Nihon Kohden EEG-1200, 19 channels (10–20), 500 Hz | Nihon Kohden EEG-2100, the same 19 channels, 500 Hz |
| Reference | ipsilateral earlobe (midline: average of A1 and A2) | common average reference (see below) |
| Photic stimulation | 10-s trains at intervals of about 20 s; 11 (TSC) or 15 (HC) frequencies from 3 to 30 Hz; eyes closed | 10-s trains at intervals of about 20 s; 5, 10, 15, and 20 Hz in most subjects (3, 7, 25, and 30 Hz in a few); eyes open according to the dataset description |
| Trial | one per train, locked to the train onset | flash-locked, every 1 s within a train (10 per train; the first one is the train onset) |
| Trials per subject | HC 15, TSC 14–204 | 30–80 |

Differences from the preprocessing of the paper, all of which are due to the dataset:

- **Cropping.** The recordings also contain other parts of the clinical protocol (montage changes,
  calibration signals). Only the part from 5 s before the first flash to 5 s after the last flash is
  processed.
- **Reference.** The raw recordings of ds006036 contain a large signal common to all channels and
  no earlobe channels, so they are re-referenced to the average of the good channels instead of
  the earlobe reference of the paper.
- **Trials.** Each recording has only one train per stimulus frequency. To obtain enough trials,
  segments are locked to the hardware flash marks (`Photo/HV mark`) nearest to 0, 1, ..., 9 s
  after the first flash of each train. Consequently, the "prestimulus" part of a segment lies
  within the stimulation except for the first trial of each train.
  `--flash-interval 0` gives one trial per train as in the paper.
- **Artifacts.** Trials containing an artifact annotation (`eye movement`, `Swallowing`, `muscle`,
  `head movement`, `cough`, `speech`) are excluded, in place of the body-movement annotations of
  the paper.

The other steps are those of Section II-B of the paper: notch filters (50 and 60 Hz), ICA with Fp1
and Fp2 as surrogate EOG channels, interpolation of bad channels, standardization of each channel,
zero-phase Chebyshev type II band-pass filters (θ 4–8 Hz, α 8–13 Hz, β 13–30 Hz), segmentation from
−1 to 1 s, and baseline correction (−200 to 0 ms). The model uses −300 to 600 ms (450 time points);
wPLI uses −400 to 700 ms.

## File format

Each `.pt` file is a dictionary saved with `torch.save`:

| key | shape / type | description |
|---|---|---|
| `EEG` | float32 `[n_trials, 57, 1000]` | segments from −1 to 1 s around the flash, 500 Hz |
| `label` | int64 `[n_trials, n_conditions]` | one-hot stimulus condition |
| `label_freq_hz` | int64 `[n_conditions]` | stimulus frequency (Hz) of each label column (3, 5, 7, 10, 15, 20, 25, 30) |

The 57 signals are ordered band-major: index `c` is electrode `c % 19` in band `c // 19`
(0: θ, 1: α, 2: β). Electrode order:
`Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz`.

```python
import torch
d = torch.load("data/CN/sub-037.pt")
eeg = d["EEG"]                                     # [n_trials, 57, 1000]
freq = d["label_freq_hz"][d["label"].argmax(-1)]   # stimulus frequency of each trial
```

All files of one subject (`<subject>.pt` or `<subject>_<anything>.pt`) in a folder are concatenated
by `model/datasets/eeg_dataset.py`, so your own data can be used by writing files of this format to
`data/<GROUP>/` and adding a split file and an entry in `model/datasets/splits.py`.
