"""Preprocessing: BIDS recordings (EEGLAB .set + events.tsv) -> data/<group>/<subject>.pt.

Section II-B of the paper: (cropping to the photic-stimulation part ->) notch filters ->
(common average reference ->) ICA (Fp1/Fp2 as surrogate EOG) -> standardization of
each channel -> theta/alpha/beta band-pass filters -> segmentation around the photic stimuli ->
baseline correction -> exclusion of trials with artifact annotations.

The script is written for OpenNeuro ds006036 (see data/README.md); run it as a file:
    python preprocessing/preprocess.py --bids-root data/raw/ds006036 --out-dir data/CN --group C
"""
from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from scipy import signal
from sklearn import preprocessing

SRATE = 500
CH_NAMES = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']
MONTAGE_RENAME = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}

# Annotations of ds006036 (trial_type column of *_events.tsv).
STIMULUS_PATTERN = r'^PHOTO\s*(\d+(?:\.\d+)?)\s*Hz$'   # start of a stimulus train, e.g. "PHOTO 10Hz"
FLASH_MARK = 'Photo/HV mark'                           # hardware mark of each flash
ARTIFACT_PATTERN = 'eye movement|swallowing|muscle|head movement|cough|speech'

BANDS = {
    'theta': dict(fp=(4.0, 8.0), fs=(3.0, 9.0)),
    'alpha': dict(fp=(8.0, 13.0), fs=(7.0, 14.0)),
    'beta': dict(fp=(13.0, 30.0), fs=(12.0, 31.0)),
}
GPASS_DB, GSTOP_DB = 3, 60
LINE_NOISE_HZ = (50.0, 60.0)
EPOCH_TMIN, EPOCH_TMAX = -1.0, 1.0
BASELINE_WINDOW = (-0.2, 0.0)
MODEL_TMAX = 0.6          # end of the segment used by the model (s); must lie within the stimulus train
MAX_FLASH_GAP = 0.5       # flashes further apart than this belong to different trains (s)
STIMULATION_MARGIN = 5.0  # recording kept before the first and after the last flash (s)


def find_recordings(bids_root: Path, group: str | None) -> dict[str, dict[str, Path]]:
    """Subjects of one group (column "Group" of participants.tsv) that have both EEG and events."""
    participants = pd.read_csv(bids_root / 'participants.tsv', sep='\t')
    if group is not None:
        participants = participants[participants['Group'].astype(str).str.strip() == group]
    recordings = {}
    for sid in participants['participant_id'].astype(str).str.strip():
        eeg = sorted((bids_root / sid / 'eeg').glob('*_eeg.set'))
        events = sorted((bids_root / sid / 'eeg').glob('*_events.tsv'))
        if eeg and events:
            recordings[sid] = {'eeg': eeg[0], 'events': events[0]}
    return recordings


def stimulus_frequency(label: str) -> float | None:
    m = re.match(STIMULUS_PATTERN, str(label).strip(), flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def build_condition_list(recordings: dict[str, dict[str, Path]]) -> list[int]:
    """Stimulus frequencies (Hz) found in the recordings, in ascending order."""
    freqs: set[int] = set()
    for files in recordings.values():
        labels = pd.read_csv(files['events'], sep='\t')['trial_type']
        freqs.update(int(round(f)) for f in map(stimulus_frequency, labels) if f is not None)
    return sorted(freqs)


def load_recording(eeg_set: Path, events_tsv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        raw = mne.io.read_raw_eeglab(eeg_set, preload=True, verbose=False)
    if round(raw.info['sfreq']) != SRATE:
        raise ValueError(f'unexpected sampling frequency: {raw.info["sfreq"]}')
    missing = set(CH_NAMES) - set(raw.ch_names)
    if missing:
        raise ValueError(f'missing channels: {missing}')
    x = pd.DataFrame(raw.get_data(picks=CH_NAMES).T, columns=CH_NAMES)
    ev = pd.read_csv(events_tsv, sep='\t')
    anno = pd.DataFrame({'onset_sample': np.round(ev['onset'].to_numpy() * SRATE).astype(int),
                         'Annotations': ev['trial_type'].astype(str).str.strip()})
    return x, anno


def crop_to_stimulation(eeg: pd.DataFrame, anno: pd.DataFrame, margin_sec: float = STIMULATION_MARGIN
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the part of the recording with photic stimulation (first to last flash, plus a margin).

    The rest of a clinical recording (other activation procedures, montage changes, calibration
    signals) is not used and would otherwise disturb the bad-channel detection and the ICA.
    """
    flashes = anno.loc[anno['Annotations'] == FLASH_MARK, 'onset_sample']
    if flashes.empty:
        raise ValueError('no flash marks')
    margin = int(margin_sec * SRATE)
    start, end = max(int(flashes.min()) - margin, 0), min(int(flashes.max()) + margin, len(eeg))
    a = anno.assign(onset_sample=anno['onset_sample'] - start)
    a = a[(a['onset_sample'] >= 0) & (a['onset_sample'] < end - start)].reset_index(drop=True)
    return eeg.iloc[start:end].reset_index(drop=True), a


def clean_with_ica(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    names = list(df.columns)
    raw = mne.io.RawArray(df.to_numpy(copy=True).T, mne.create_info(names, SRATE, ch_types='eeg'), verbose=False)
    raw.rename_channels(MONTAGE_RENAME)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        raw.set_montage(mne.channels.make_standard_montage('standard_1020'), on_missing='warn')
    raw.notch_filter(freqs=list(LINE_NOISE_HZ), verbose=False)

    # Bad channels: flat, or SD deviating more than 6 MAD from the median over channels. The SD is
    # computed after subtracting the median over channels, which removes the signal of the
    # recording reference that is common to all channels.
    x = raw.get_data()
    stds = (x - np.median(x, axis=0, keepdims=True)).std(axis=1)
    med = np.median(stds)
    mad = np.median(np.abs(stds - med))
    bads = [ch for ch, s in zip(raw.ch_names, stds) if s < 1e-8 * med or (mad > 0 and abs(s - med) > 6 * mad)]
    raw.info['bads'] = bads
    # Common average reference (mean of the good channels); see data/README.md.
    raw.set_eeg_reference('average', projection=False, verbose=False)

    ica = mne.preprocessing.ICA(n_components=0.99, method='infomax', random_state=97, max_iter='auto')
    ica.fit(raw.copy().filter(l_freq=1.0, h_freq=None, verbose=False), verbose=False)
    eog_idx, _ = ica.find_bads_eog(raw, ch_name=['Fp1', 'Fp2'], verbose=False)
    ica.exclude = eog_idx
    clean = raw.copy()
    ica.apply(clean, verbose=False)
    if bads:
        clean.interpolate_bads(reset_bads=True, verbose=False)
    clean.rename_channels({v: k for k, v in MONTAGE_RENAME.items()})
    inv = {v: k for k, v in MONTAGE_RENAME.items()}
    return (pd.DataFrame(clean.get_data().T, columns=names),
            {'n_excluded_ica': len(eog_idx), 'bad_channels': ','.join(inv.get(b, b) for b in bads)})


def bandpass_bands(x: np.ndarray) -> np.ndarray:
    """[time, 19] -> [time, 57] (band-major: theta, alpha, beta), zero-phase Chebyshev type II."""
    out = []
    for edge in BANDS.values():
        fn = SRATE / 2
        order, wn = signal.cheb2ord(np.asarray(edge['fp']) / fn, np.asarray(edge['fs']) / fn, GPASS_DB, GSTOP_DB)
        sos = signal.cheby2(order, GSTOP_DB, wn, 'bandpass', output='sos')
        out.append(signal.sosfiltfilt(sos, x.T, axis=1))
    return np.vstack(out).T


def trial_onsets(anno: pd.DataFrame, flash_interval: float) -> list[tuple[int, int]]:
    """(onset sample, stimulus frequency) of each trial.

    A stimulus train starts at a "PHOTO <f>Hz" annotation; the trials are locked to the hardware
    flash marks. flash_interval = 0: one trial per train, locked to its first flash (as in the
    paper). flash_interval > 0: additional trials locked to the flashes nearest to every
    flash_interval seconds after the first flash, as long as the segment used by the model ends
    within the train.
    """
    flashes = np.sort(anno.loc[anno['Annotations'] == FLASH_MARK, 'onset_sample'].to_numpy())
    onsets = []
    for start, label in zip(anno['onset_sample'], anno['Annotations']):
        freq = stimulus_frequency(label)
        if freq is None:
            continue
        train = flashes[flashes >= start - 0.1 * SRATE]
        if len(train) == 0 or train[0] - start > 0.5 * SRATE:
            continue
        gaps = np.nonzero(np.diff(train) > MAX_FLASH_GAP * SRATE)[0]
        train = train[:gaps[0] + 1] if len(gaps) else train
        first, last = train[0], train[-1]
        onsets.append((int(first), int(round(freq))))
        k = 1
        while flash_interval > 0 and first + (k * flash_interval + MODEL_TMAX) * SRATE <= last:
            onsets.append((int(train[np.abs(train - (first + k * flash_interval * SRATE)).argmin()]), int(round(freq))))
            k += 1
    return onsets


def epoch_locked(x57: np.ndarray, anno: pd.DataFrame, flash_interval: float) -> tuple[np.ndarray, list[int]]:
    t0, t1 = int(round(EPOCH_TMIN * SRATE)), int(round(EPOCH_TMAX * SRATE))
    b0, b1 = int(round(BASELINE_WINDOW[0] * SRATE)), int(round(BASELINE_WINDOW[1] * SRATE))
    artifact = anno.loc[anno['Annotations'].str.contains(ARTIFACT_PATTERN, case=False, na=False),
                        'onset_sample'].to_numpy()
    epochs, freqs = [], []
    for onset, freq in trial_onsets(anno, flash_interval):
        s, e = onset + t0, onset + t1
        if s < 0 or e > x57.shape[0] or np.any((artifact >= s) & (artifact < e)):
            continue
        ep = x57[s:e].copy()
        ep -= ep[onset + b0 - s:onset + b1 - s].mean(axis=0, keepdims=True)
        epochs.append(ep)
        freqs.append(freq)
    if not epochs:
        return np.empty((0, t1 - t0, x57.shape[1]), dtype=np.float32), freqs
    return np.stack(epochs).astype(np.float32), freqs


def main() -> None:
    p = argparse.ArgumentParser(description='Preprocessing: BIDS recordings -> .pt trial files.')
    p.add_argument('--bids-root', required=True, help='e.g. data/raw/ds006036')
    p.add_argument('--out-dir', required=True, help='e.g. data/CN')
    p.add_argument('--group', default='C', help='value of the "Group" column of participants.tsv '
                   '(ds006036: C = healthy controls, A = Alzheimer\'s disease, F = frontotemporal dementia); '
                   '"all" for all subjects')
    p.add_argument('--flash-interval', type=float, default=1.0,
                   help='interval (s) of the flash-locked trials within a stimulus train; 0 = one trial per train')
    args = p.parse_args()
    bids_root, out_dir = Path(args.bids_root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recordings = find_recordings(bids_root, None if args.group == 'all' else args.group)
    if not recordings:
        raise SystemExit(f'no recordings of group {args.group} in {bids_root}')
    conditions = build_condition_list(recordings)
    print(f'{len(recordings)} recordings, stimulus frequencies (Hz): {conditions}')
    qc = []
    for sid, files in recordings.items():
        try:
            eeg, anno = crop_to_stimulation(*load_recording(files['eeg'], files['events']))
            clean, info = clean_with_ica(eeg)
            x57 = bandpass_bands(preprocessing.StandardScaler().fit_transform(clean))
            epochs, freqs = epoch_locked(x57, anno, args.flash_interval)
        except Exception as exc:
            print(f'{sid}: failed: {exc}')
            qc.append({'subject': sid, 'n_trials': 0, 'error': str(exc)})
            continue
        if len(epochs):
            onehot = np.eye(len(conditions), dtype='int64')[[conditions.index(f) for f in freqs]]
            torch.save({'EEG': torch.tensor(epochs.transpose(0, 2, 1)), 'label': torch.tensor(onehot),
                        'label_freq_hz': torch.tensor(conditions, dtype=torch.long)}, out_dir / f'{sid}.pt')
        per_freq = ' '.join(f'{f}Hz:{freqs.count(f)}' for f in sorted(set(freqs)))
        print(f'{sid}: {len(epochs)} trials ({per_freq}); ICA components removed: {info["n_excluded_ica"]}; '
              f'bad channels: {info["bad_channels"] or "-"}', flush=True)
        qc.append({'subject': sid, 'n_trials': len(epochs), 'trials_per_frequency': per_freq, **info})
    pd.DataFrame(qc).to_csv(out_dir / 'qc.csv', index=False)
    print(f'{sum(q["n_trials"] for q in qc)} trials in total; wrote {out_dir}')


if __name__ == '__main__':
    main()
