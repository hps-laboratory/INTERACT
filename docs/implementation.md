# Implementation notes

Section, equation, figure, and table numbers refer to the paper.

## 1. Data representation

Each trial: 57 EEG signals = 3 bands × 19 channels, ordered band-major. Signal `c` is electrode
`c % 19` in band `c // 19` (0 θ, 1 α, 2 β). Electrode order:
`Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz`.
The files hold −1 to 1 s (1000 points, 500 Hz); the model uses −300 to 600 ms (450 points).
`cond` in `model/datasets/eeg_dataset.py` is the label column index; it identifies the stimulus
frequency within a group and is used to pair trials. See `data/README.md` for the file format.

## 2. Model (`model/INTERACT/`)

`forward(target, source, target_channel_mask)` → (reconstructed target `[N, 57, 450]`, list of
cross-attention weights `[N, 8, 57, 57]` per layer)

1. Each signal is divided into 8 windows of 200 ms (100 points) with a 100-ms stride and embedded
   linearly (d = 128).
2. Target only: the embeddings of the masked signals are replaced with a learnable mask token. This
   is done before the positional encoding, so the masked signals keep their position/band
   information.
3. Positional encoding (Eq. 2): `e = W x + g_time p_time + g_space p_space + g_band p_band`.
   `p_time`: sinusoids of the window index (base 16). `p_space`: sin/cos of the azimuthal and polar
   angles of the electrode (MNE `standard_1020`, unit sphere) at d/4 frequencies spaced
   geometrically from 1 to 2π / (minimum inter-electrode angle). `p_band`: learned embedding.
   The gates are learnable scalars initialized to 0. The same embedding and encodings are used for
   the target and the source.
4. L1 = 1 self-attention layer for each subject (separate weights), L2 = 4 cross-attention layers
   (Q = target, K = V = source; the source features are the same in every layer). Attention is
   computed among the 57 signals within each window. Each sublayer: residual + LayerNorm.
5. Output projection to 100 points per window and Hann-weighted overlap-add.

The last cross-attention layer, averaged over heads, is used as A_cross (Eq. 1).

Model without positional encoding (`*_no_pe`): nothing is added in step 3 and the gates are fixed
to 0.

## 3. Training (`model/trainer.py`)

Every epoch: all ordered pairs of the training subjects; for each pair and each shared stimulus
condition, one trial of each subject is drawn at random; all trial pairs are shuffled and divided
into mini-batches of 16 (the last incomplete batch is dropped). For each mini-batch, 8 of the 19
target electrodes (all three bands, 24 signals) are masked; the loss is the MSE of the masked
signals. Adam, lr = 9.43e-4, 150 epochs. The final-epoch model is saved; the validation subject is
not used (LOSO). `select_by_val_loss=True` (only in `model/optuna_search.py`) evaluates the
validation loss every 5 epochs with one fixed mask, keeps the best model, and stops after 5
evaluations without improvement.

Hyperparameters are the defaults of `model/config.py` (the values used in the paper).

Reproducibility: `torch.manual_seed(seed)` before the model is built, and one
`torch.Generator(seed)` for all random draws during training (trial pairs → shuffling → masks). The
order of the subjects in `model/configs/splits/*.json`, the order in which the modules are created
in `model/INTERACT/interact.py`, and the order of the random draws must not be changed; with them,
the code gives the same weights as the original runs on the same GPU/library versions. For the same
reason the band embedding is also created in the model without positional encoding, although it is
not used. Results differ slightly between devices (CUDA, CPU, MPS).

## 4. Evaluation (`evaluation/evaluate.py`, `evaluation/summarize.py`)

- All ordered pairs of the test subjects. Trial pairs: for each shared stimulus frequency, the k-th
  trials of the two subjects in recording order (up to the smaller number of trials).
- 19 mask patterns: pattern p masks electrodes p, p+1, ..., p+7 (mod 19, electrode order above);
  every electrode is masked in 8 patterns.
- RE: for each pattern, the squared errors of the masked signals over all trial pairs are summed and
  divided by the number of elements; RE is the mean over the 19 patterns.
- `eval/fold<k>.npz`: `attn` `[n_target, 19, 8, 57, 57]` (last layer, heads and trial pairs
  averaged; for each target subject the subject pairs are averaged with equal weight), `targets`,
  `pairs`, `sq` and `cnt` `[n_pairs, 19]` (sum of squared errors, number of elements), `n_trials`,
  `gates`.
- Standardized matrix Ã (`evaluation/utils/connectivity.stitch`): each 57×57 matrix is standardized
  for each column (source signal); the three rows of each channel are averaged over the 8 patterns
  in which the channel was masked.
- Elements with the top z% absolute values (z = 1% → 32 elements) are extracted. C_c = percentage
  of the extracted elements whose target signal belongs to channel c (Eq. 3).
  *Age group* / *Time window*: extracted in each window of each model, pooled over the windows, and
  averaged over the models of the age group. *Entire*: Ã of the attention averaged over all models
  of the experiment, averaged over the windows. *Patient* (`subjects` in `results.json`): as *Age
  group*, with one test subject as the target.
- Positional-encoding ablation: ratio of the mean RE without/with positional encoding over the
  folds of the same age group, and the number of folds in which RE increased.
- Group comparison (paper experiments `tsc` and `hc` only): C_Cz + C_Fz of each test subject,
  two-sided exact Mann–Whitney U test.

## 5. Ablation of source channel (`evaluation/source_ablation.py`)

For each trial pair and mask pattern, the three signals of one source channel are replaced with
their temporal means (19 ablated inputs + the original in one batch). The increase in MSE of each
masked target channel is averaged over the 8 patterns in which it is masked (one value per trial
pair), tested with a one-sided one-sample t-test (H1: increase > 0) for each of the 19 × 19 channel
pairs, and corrected by the Benjamini–Hochberg method (q = 0.05) within each model. The MSE here is
computed on the windowed signals (overlapping points counted twice), as in the reported analysis.

## 6. wPLI (`evaluation/wpli.py`)

Hilbert transform of −400 to 700 ms, then −300 to 600 ms is kept. For each subject,
`wPLI_ij = |E[Im(X_i X_j*)]| / E[|Im(X_i X_j*)|]` over trials and time points (lower triangle), then
averaged over the subjects of the group. Fig. 2(b) shows the top 32 pairs.

## 7. Hyperparameter search (`model/optuna_search.py`)

Paper: 9 TSC patients (all except the test subjects of the search split), subject-wise 4-fold CV;
each trial trains the first 2 folds for 15 epochs and returns the mean of the last validation
losses. Search space: lr 1e-5 to 1e-3 (log), d_model {32, 64, 128}, n_heads {4, 8}, L1 and L2 1–4,
feed-forward multiplier 2–6, dropout 0–0.3. 30 trials. The sampler is not seeded. The search was not
repeated for the open data; the hyperparameters of the paper are used as they are.

## 8. Experiments of the paper

The experiments of the paper are registered in `model/datasets/splits.py` (`PAPER_EXPERIMENTS`) with
their splits in `model/configs/splits/paper/` (random subject IDs). They require the clinical data
in `data/TSC` and `data/HC`, which are not publicly available.

| Experiment | Split | Paper |
|---|---|---|
| `tsc`, `hc` | `tsc_age_groups`, `hc_age_groups`: age groups A–D / A'–D', 3 test subjects, 9 LOSO folds each (36 models per group) | Table I, Figs. 2–4, Table II |
| `tsc_no_pe`, `hc_no_pe` | age group A / A' without positional encoding | Table I |
| `tsc_subject_reduction` | TSC with 6 or 3 training subjects, 3 subsets each (108 models) | Supplementary S1 |
| `hc_random12_5fold` | HC, 12 random test subjects, 5-fold CV over 35 subjects | Supplementary S1 |
| `model.optuna_search` | `optuna_tsc` | Section II-F |

```bash
for exp in tsc hc tsc_no_pe hc_no_pe tsc_subject_reduction hc_random12_5fold; do
  python -m model.train --experiment $exp
  python -m evaluation.evaluate --experiment $exp
done
python -m evaluation.source_ablation --experiment tsc
python -m evaluation.source_ablation --experiment hc
python -m evaluation.wpli --groups TSC HC
python -m evaluation.summarize
python -m evaluation.make_figures --experiments tsc hc
```

The prime of the HC group names is written as `p` in folder names (A' → `Ap`).
The preprocessing of the paper started from CSV exports of the clinical EEG system instead of BIDS
files; the processing steps were the same as in `preprocessing/preprocess.py` except for the points
listed in `data/README.md`.
