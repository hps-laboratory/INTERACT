# INTERACT

Code for the paper

> S. Esaki, K. Fujiwara, J. Matsumoto, R. Hashimoto, I. Kushima, S. Miyata, and N. Ozaki,
> "Development of Intersubject Connectivity Extraction via Cross-Attention Transformers and Its
> Application to Tuberous Sclerosis Complex," submitted.

**INTERACT** (intersubject connectivity extraction via cross-attention Transformers) reconstructs
masked channels of a *target* subject's EEG from the EEG of another (*source*) subject through
cross-attention. The cross-attention weights of the trained model, standardized and thresholded,
are used as *attention-derived intersubject connectivity*.

The clinical EEG data of the paper (patients with tuberous sclerosis complex and healthy controls)
cannot be made publicly available. This repository contains the complete code of the paper and
runs it, without changes to the model, training, or evaluation, on an open dataset recorded under
similar conditions: the healthy controls of
[OpenNeuro ds006036](https://openneuro.org/datasets/ds006036) (19-channel EEG during photic
stimulation, CC0). See [`data/README.md`](data/README.md) for the dataset and for the differences
from the data of the paper.

## Setup

Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Demonstration with open data

The data are not included in this repository: neither the clinical data of the paper nor the open
data used here. [`reproduce.sh`](reproduce.sh) downloads OpenNeuro ds006036 and runs the whole
demonstration with the configuration used for [`results/`](results/):

```bash
./reproduce.sh --parallel          # with a CUDA GPU or Apple silicon
./reproduce.sh                     # one job at a time (e.g. CPU only)
```

| Step | What is done | Output |
|---|---|---|
| 1. download | Healthy controls (Group C, 29 subjects, about 0.4 GB) of ds006036 v1.1.0 from the OpenNeuro S3 bucket; files with the correct size are not downloaded again | `data/raw/ds006036/` |
| 2. preprocess | Cropping to the photic stimulation, notch filters, average reference, ICA, standardization, θ/α/β band-pass filters, flash-locked trials (−1 to 1 s, one every 1 s of each 10-s train) | `data/CN/sub-*.pt`, `data/CN/qc.csv` |
| 3. splits | Age groups A (youngest 12) and B (oldest 12), three test subjects each, nine LOSO folds; the file in the repository is used | `model/configs/splits/cn_age_groups.json` |
| 4. train | `cn` (age groups A and B, 18 models) and `cn_no_pe` (age group A, 9 models), 150 epochs, hyperparameters of the paper | `outputs/<experiment>/<group>/fold<k>.pth` |
| 5. evaluate | Attention weights and reconstruction errors on the test subjects (19 cyclic mask patterns) | `outputs/<experiment>/<group>/eval/` |
| 6. ablation | Ablation of source channel (`cn`) | `outputs/cn/<group>/ablation/` |
| 7. wpli | wPLI of all 29 subjects | `outputs/wpli/CN.npz` |
| 8. summary | Summary and Fig. 2 | `outputs/results.json`, `outputs/figures/` |

Options (`./reproduce.sh --help`):

| Option | Meaning |
|---|---|
| `--device cuda\|mps\|cpu\|auto` | Device for training (default `auto`: CUDA, then Apple GPU, then CPU). Evaluation runs on CUDA if selected and otherwise on the CPU, as for `results/` (on the Apple GPU the reconstruction errors differ by about 2%) |
| `--parallel` | Runs the three training jobs (`cn` A, `cn` B, `cn_no_pe` A), and then the evaluation and ablation jobs, at the same time |
| `--from STEP` | Starts from a step (`download`, `preprocess`, `splits`, `train`, `evaluate`, `ablation`, `wpli`, `summary`) |
| `--data-root DIR`, `--out-root DIR` | Data folder (default `data`) and output folder (default `outputs`) |
| `--epochs N`, `--folds "K ..."` | Shorter runs for testing only, e.g. `--epochs 1 --folds 1` |

The environment variable `PYTHON` selects the Python interpreter (default `python`), e.g.
`PYTHON=.venv/bin/python ./reproduce.sh --parallel`. The logs of each job are written to
`outputs/logs/`. If the script is interrupted, running it again continues where it stopped:
downloaded files, the preprocessed data, trained models, and evaluated folds are skipped (delete
`data/CN/` to preprocess again).

Run time on an Apple M4 (10 cores): download a few minutes, preprocessing about 10 min, training
about 9 min per model on the GPU (`--device mps`; about 25 min on the CPU), evaluation about 1 min
and ablation of source channel about 10 min per model (on the CPU). With `--parallel` on the GPU, 
the whole demonstration takes about 3–4 hours.

The design follows that for the healthy controls in the paper (Section II-D2): the subjects are
divided into age groups (A: the youngest 12 subjects, 57–66 years; B: the oldest 12 subjects,
70–78 years), three randomly selected subjects of each age group are the test subjects, and nine
models are trained with the other nine subjects in a leave-one-subject-out manner. The
hyperparameters are those of the paper (`model/config.py`). The random seeds are fixed, but the
results differ slightly between devices and library versions (for `results/`, folds 1–6 were
trained on the Apple GPU and folds 7–9 on the CPU of an Apple M4).

The steps can also be run one by one (from the repository root):

```bash
python preprocessing/download_ds006036.py
python preprocessing/preprocess.py --bids-root data/raw/ds006036 --out-dir data/CN
python preprocessing/make_splits.py            # only if the split file is missing
python -m model.train --experiment cn
python -m model.train --experiment cn_no_pe
python -m evaluation.evaluate --experiment cn
python -m evaluation.evaluate --experiment cn_no_pe
python -m evaluation.source_ablation --experiment cn
python -m evaluation.wpli --groups CN
python -m evaluation.summarize
python -m evaluation.make_figures --experiments cn
```

### Results

The results of one run of the demonstration are in [`results/`](results/) (`results.json`,
`fig2a_attention.png`, `fig2b_wpli.png`). They are compared below with those for the healthy
controls (HC) in the paper. Because the data, the reference, the number of trials, and the ages of
the subjects differ (see [`data/README.md`](data/README.md)), only the trends, not the values, are
expected to agree.

| | Paper (HC, 47 subjects) | Demonstration (ds006036, 29 subjects) |
|---|---|---|
| RE (×10⁻³), age group A / B | 7.03 ± 0.36 (A') | 12.11 ± 0.57 / 13.62 ± 0.24 |
| RE without positional encoding (group A) | ×3.01, increased in 9/9 folds | ×1.12 (13.59 ± 0.05), increased in 9/9 folds |
| \|g_time\| / \|g_space\| / \|g_band\| | 0.011 / 0.38 / 0.14 | 0.003 / 0.10 / 0.036 |
| Largest *C_c* in each age group (*z* = 1%) | O1 or O2 in all groups; T5 in the top three | O1 in both groups; top three O1, O2, T5 (A) and O1, T5, O2 (B) |
| *C_Cz+Fz* in each age group | 8.9–11.0% (uniform: 10.5%) | 8.1% (A), 4.3% (B) |
| *C_Cz+Fz* in *Entire* | 6.3% | 12.5% (Fz 4 of the 32 elements, 3 of them negative) |
| Ablation of source channel: significant pairs | 0.2–1.6% of 3,249 | 25.2% (A), 27.5% (B) of 3,249 |
| wPLI top 32 pairs | all α–α; O1 10, O2 9, P4 6, T6 6 pairs | all α–α; O1 8, O2 8, P3 7, Pz 7, P4 6 pairs |

Agreement with the paper:

- RE increased without positional encoding in all nine folds, and the gate coefficients were in the
  order space > band > time, with the time gate almost zero. The effect of positional encoding and
  the gate coefficients were smaller than in the paper.
- The attention-derived connectivity was concentrated on the occipital channels (O1 and O2) with T5
  among the top three, and not on Cz and Fz in the age groups, as in HC of the paper.
- The top 32 wPLI pairs were all between the α bands and included posterior channels.

Differences from the paper:

- In *Entire*, four of the 32 elements had Fz as the target (three of them negative), so that
  *C_Cz+Fz* (12.5%) was larger than in HC of the paper (6.3%), although close to the uniform value.
- Far more channel pairs were significant in the ablation of source channel. Each subject pair has
  about 240–260 trial pairs here (trials locked to every 1 s of the 10-s flash trains) against
  about 15 trials per subject in HC of the paper, and the effect sizes of the significant pairs were
  small (median Cohen's *d* 0.23–0.25). As noted in the paper, the numbers of significant pairs
  depend on the number of trials and are descriptive only.

## Repository structure

```
├── reproduce.sh                Demonstration with open data, from download to figures
├── LICENSE                     MIT License
├── requirements.txt
├── data/                       Data (downloaded and generated; see data/README.md)
├── preprocessing/
│   ├── download_ds006036.py    Download of OpenNeuro ds006036
│   ├── preprocess.py           BIDS recordings -> data/<group>/<subject>.pt
│   └── make_splits.py          Age groups, test subjects, and LOSO folds of the demonstration
├── model/                      Model and training
│   ├── config.py               Hyperparameters (defaults = values used in the paper)
│   ├── trainer.py              Model construction, checkpoint loading, training loop of one fold
│   ├── train.py                Training of all folds of an experiment
│   ├── optuna_search.py        Hyperparameter search
│   ├── INTERACT/               The INTERACT network
│   │   ├── interact.py             INTERACT model
│   │   ├── layers.py               Self-attention, cross-attention, feed-forward, residual + LayerNorm
│   │   ├── positional_encoding.py  Gated time / spatial / band encodings
│   │   ├── windowing.py            Window division and Hann overlap-add
│   │   ├── electrode_coords.py     Channel names and order, 10-20 electrode coordinates
│   │   └── masking.py              Electrode masks (training, validation, 19 cyclic evaluation patterns)
│   ├── datasets/
│   │   ├── eeg_dataset.py          Loading of data/<group>/*.pt, cropping to -300 to 600 ms
│   │   ├── pairing.py              Subject pairs and stimulus-condition-matched trial pairs
│   │   └── splits.py               Experiment registry and paths
│   └── configs/splits/
│       ├── cn_age_groups.json      Demonstration (ds006036)
│       └── paper/                  Splits of the paper (clinical data, random subject IDs)
├── evaluation/
│   ├── evaluate.py             Attention weights and reconstruction errors on the test subjects
│   ├── source_ablation.py      Ablation of source channel
│   ├── wpli.py                 wPLI of each group
│   ├── summarize.py            Summary of all evaluated experiments -> outputs/results.json
│   ├── make_figures.py         Fig. 2 (attention-derived connectivity and wPLI)
│   └── utils/                  Fold iteration, connectivity concentration, plotting
├── results/                    Results of the demonstration (results.json, figures)
└── docs/implementation.md      Implementation notes and the experiments of the paper
```

Outputs are written to `outputs/` (not tracked):

```
outputs/<experiment>/<group>/fold<k>.pth            model (final epoch)
outputs/<experiment>/<group>/fold<k>_history.json   training loss and gate coefficients per epoch
outputs/<experiment>/<group>/eval/fold<k>.npz       evaluation.evaluate
outputs/<experiment>/<group>/ablation/fold<k>.json  evaluation.source_ablation
outputs/wpli/<group>.npz
outputs/results.json
outputs/figures/fig2a_attention.{png,eps}, fig2b_wpli.{png,eps}
```

## Using the model

```python
import torch
from model.config import Config
from model.trainer import build_model
from model.INTERACT import cyclic_electrode_masks, electrode_mask_to_channel_mask

model = build_model(Config())                       # hyperparameters of the paper
target = torch.randn(4, 57, 450)                    # [trials, 3 bands x 19 channels, time points]
source = torch.randn(4, 57, 450)
mask = electrode_mask_to_channel_mask(cyclic_electrode_masks(8)[0])   # 8 of the 19 electrodes
recon, attn = model(target, source, target_channel_mask=mask)
# recon: [4, 57, 450]; attn[-1]: [4, 8 windows, 57 target signals, 57 source signals]
```

## Experiments of the paper

The experiments of the paper (`tsc`, `hc`, `tsc_no_pe`, `hc_no_pe`, `tsc_subject_reduction`,
`hc_random12_5fold`, and the hyperparameter search) are registered in the code together with
their splits, but they require the clinical data. The commands and the implementation details are
described in [`docs/implementation.md`](docs/implementation.md).

## Citation

If you use this code, please cite the paper above (bibliographic details will be added after
publication) and, for the data, OpenNeuro ds006036 (doi:10.18112/openneuro.ds006036.v1.1.0) and its
data descriptor (https://doi.org/10.3390/data10050064).

## License

The code is released under the [MIT License](LICENSE). The data of OpenNeuro ds006036 are
distributed under CC0 by their authors and are not included in this repository.
