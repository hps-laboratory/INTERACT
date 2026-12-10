#!/usr/bin/env bash
# Reproduction of the demonstration with OpenNeuro ds006036 (healthy controls, Group C):
#   download -> preprocessing -> splits -> training (27 models) -> evaluation -> ablation of
#   source channel -> wPLI -> summary (results.json) and figures.
# The configuration is the one used for results/ (see README.md, "Demonstration with open data").
# The data are downloaded to data/ and are not part of the repository.
#
# Usage: ./reproduce.sh [options]      (run ./reproduce.sh --help for the options)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
DEVICE=auto
PARALLEL=0
FROM=download
EPOCHS=""
FOLDS=""
DATA_ROOT=data
OUT_ROOT=outputs
STEPS=(download preprocess splits train evaluate ablation wpli summary)

usage() {
  cat <<'EOF'
Usage: ./reproduce.sh [options]

  --device DEV      cuda, mps, cpu, or auto (default: cuda if available, else mps, else cpu) for
                    training; evaluation runs on CUDA if selected, otherwise on the CPU
  --parallel        run the three training jobs (cn A, cn B, cn_no_pe A) and the five evaluation
                    jobs at the same time (recommended with a GPU or Apple silicon)
  --from STEP       start from STEP: download, preprocess, splits, train, evaluate, ablation,
                    wpli, or summary (default: download)
  --data-root DIR   data folder (default: data); raw data in DIR/raw/ds006036, preprocessed in DIR/CN
  --out-root DIR    output folder (default: outputs)
  --epochs N        number of epochs (default: 150, as in the paper; for quick tests only)
  --folds "K ..."   train only these LOSO folds (default: all nine; for quick tests only)
  -h, --help        show this help

Environment: PYTHON (default: python).
Completed steps are skipped when the script is run again: downloaded files with the correct size,
the preprocessed data (DIR/CN/qc.csv), the split file, trained models, and evaluated folds.
Logs are written to OUT_ROOT/logs/.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE=$2; shift 2 ;;
    --parallel) PARALLEL=1; shift ;;
    --from) FROM=$2; shift 2 ;;
    --data-root) DATA_ROOT=$2; shift 2 ;;
    --out-root) OUT_ROOT=$2; shift 2 ;;
    --epochs) EPOCHS=$2; shift 2 ;;
    --folds) FOLDS=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

# Index of the first step to run.
START=-1
for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" = "$FROM" ] && START=$i; done
[ "$START" -ge 0 ] || { echo "unknown step: $FROM" >&2; exit 1; }
run_step() {  # run_step NAME -> true if NAME is not before --from
  local i; for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" = "$1" ] && [ "$i" -ge "$START" ] && return 0; done
  return 1
}

if [ "$DEVICE" = auto ]; then
  DEVICE=$("$PYTHON" -c 'import torch; print("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")')
fi
# Training uses DEVICE. Evaluation (model/trainer.py: get_device reads INTERACT_DEVICE) uses CUDA if
# selected and otherwise the CPU, as for results/: on the Apple GPU the reconstruction errors differ
# by about 2% from those on the CPU.
if [ "$DEVICE" = cuda ]; then EVAL_DEVICE=cuda; else EVAL_DEVICE=cpu; fi
export INTERACT_DEVICE=$EVAL_DEVICE
export PYTHONWARNINGS=ignore

RAW=$DATA_ROOT/raw/ds006036
LOGS=$OUT_ROOT/logs
mkdir -p "$LOGS"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# run_jobs "NAME:COMMAND"... : runs each COMMAND with its output in OUT_ROOT/logs/NAME.log, one after
# another, or all at the same time with --parallel.
run_jobs() {
  local pids=() job name status=0
  for job in "$@"; do
    name=${job%%:*}; job=${job#*:}
    log "  $name (log: $LOGS/$name.log)"
    if [ "$PARALLEL" = 1 ]; then
      bash -c "$job" > "$LOGS/$name.log" 2>&1 &
      pids+=($!)
    else
      bash -c "$job" > "$LOGS/$name.log" 2>&1 || { echo "failed: $name (see $LOGS/$name.log)" >&2; exit 1; }
    fi
  done
  if [ "$PARALLEL" = 1 ]; then
    for job in "${pids[@]}"; do wait "$job" || status=1; done
    [ "$status" = 0 ] || { echo "a job failed; see $LOGS/" >&2; exit 1; }
  fi
}

log "device: $DEVICE (evaluation: $EVAL_DEVICE), parallel: $PARALLEL, data: $DATA_ROOT, outputs: $OUT_ROOT"

if run_step download; then
  log "1/8 download of ds006036 (Group C, about 0.4 GB)"
  "$PYTHON" preprocessing/download_ds006036.py --out-dir "$RAW" --group C
fi

if run_step preprocess; then
  if [ -f "$DATA_ROOT/CN/qc.csv" ]; then
    log "2/8 preprocessing: $DATA_ROOT/CN/qc.csv exists, skipped (delete $DATA_ROOT/CN to run it again)"
  else
    log "2/8 preprocessing (ICA etc.; about 10 min)"
    "$PYTHON" preprocessing/preprocess.py --bids-root "$RAW" --out-dir "$DATA_ROOT/CN" --group C \
      > "$LOGS/preprocess.log" 2>&1 || { echo "failed: preprocessing (see $LOGS/preprocess.log)" >&2; exit 1; }
  fi
fi

if run_step splits; then
  if [ -f model/configs/splits/cn_age_groups.json ]; then
    log "3/8 splits: model/configs/splits/cn_age_groups.json of the repository is used"
  else
    log "3/8 splits"
    "$PYTHON" preprocessing/make_splits.py --bids-root "$RAW" --data-dir "$DATA_ROOT/CN"
  fi
fi

common="--data-root '$DATA_ROOT' --out-root '$OUT_ROOT'"
train_opts="$common --device $DEVICE --skip-completed${EPOCHS:+ --epochs $EPOCHS}${FOLDS:+ --folds $FOLDS}"

if run_step train; then
  log "4/8 training: cn (age groups A and B) and cn_no_pe (age group A), 9 models each"
  run_jobs \
    "train_cn_A:$PYTHON -m model.train --experiment cn --groups A $train_opts" \
    "train_cn_B:$PYTHON -m model.train --experiment cn --groups B $train_opts" \
    "train_cn_no_pe_A:$PYTHON -m model.train --experiment cn_no_pe --groups A $train_opts"
fi

if run_step evaluate; then
  log "5/8 evaluation (attention weights and reconstruction errors)"
  [ "$PARALLEL" = 1 ] && log "  6/8 ablation of source channel runs at the same time"
  job_list=("eval_cn_A:$PYTHON -m evaluation.evaluate --experiment cn --groups A $common"
        "eval_cn_B:$PYTHON -m evaluation.evaluate --experiment cn --groups B $common"
        "eval_cn_no_pe_A:$PYTHON -m evaluation.evaluate --experiment cn_no_pe --groups A $common")
  if [ "$PARALLEL" = 1 ]; then
    job_list+=("ablation_cn_A:$PYTHON -m evaluation.source_ablation --experiment cn --groups A $common"
           "ablation_cn_B:$PYTHON -m evaluation.source_ablation --experiment cn --groups B $common")
  fi
  run_jobs "${job_list[@]}"
  [ "$PARALLEL" = 1 ] && ABLATION_DONE=1
fi

if run_step ablation && [ "${ABLATION_DONE:-0}" = 0 ]; then
  log "6/8 ablation of source channel (about 10 min per model; folds already done are skipped)"
  run_jobs \
    "ablation_cn_A:$PYTHON -m evaluation.source_ablation --experiment cn --groups A $common" \
    "ablation_cn_B:$PYTHON -m evaluation.source_ablation --experiment cn --groups B $common"
fi

if run_step wpli; then
  log "7/8 wPLI"
  "$PYTHON" -m evaluation.wpli --data-root "$DATA_ROOT" --groups CN --out-dir "$OUT_ROOT/wpli" \
    > "$LOGS/wpli.log" 2>&1 || { echo "failed: wPLI (see $LOGS/wpli.log)" >&2; exit 1; }
fi

if run_step summary; then
  log "8/8 summary and figures"
  "$PYTHON" -m evaluation.summarize --out-root "$OUT_ROOT"
  "$PYTHON" -m evaluation.make_figures --experiments cn --out-root "$OUT_ROOT"${FOLDS:+ --allow-partial}
  log "done: $OUT_ROOT/results.json, $OUT_ROOT/figures/ (compare with results/)"
fi
