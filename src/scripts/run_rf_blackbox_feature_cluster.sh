#!/usr/bin/env bash
# CICIoMT2024 — Random Forest versus native feature-space black-box attacks.
set -euo pipefail

# ------------------------- EDIT YOUR EXPERIMENT -------------------------
SEEDS=(11 55 120 340 473 635 721 888 923 980)
ATTACKS=(
  benign_centroid_drift
  a2pm
  nids_constrained_pointwise
  nids_gan
  tdtce
  transformer_gan             # Custom version
)

GPU="cuda:0"                 # GPU for JMILA and transfer generators.
RF_JOBS=8                    # CPU threads for Random Forest fitting.

# First run: 1. Set a finished phase to 0; do not overwrite checkpoints.
TRAIN_TARGETS=1
TRAIN_SURROGATES=1
FIT_GENERATORS=1
EVALUATE_ATTACKS=1
MAKE_COMPARISON_REPORT=1      # Optional read-only, descriptive cross-attack report.
# ----------------------------------------------------------------------

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNS_ROOT="${RUNS_ROOT:-$ROOT_DIR/runs}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-$RUNS_ROOT/first_session/experiment}"
REPORT_DIR="$EXPERIMENT_DIR/reports"
COLLECTION="${CICIOMT2024_ROOT:-/data/dataset}"
EVIDENCE="${CICIOMT2024_FEATURE_EVIDENCE_ROOT:-$COLLECTION/feature_evidence_ciciomt2024}"
SOURCE="$ROOT_DIR/src"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python3" ]]; then
    PYTHON="$ROOT_DIR/.venv/bin/python3"
  else
    PYTHON=python3
  fi
fi

export CICIOMT2024_ROOT="$COLLECTION"
export CICIOMT2024_FEATURE_EVIDENCE_ROOT="$EVIDENCE"

if (( ${#SEEDS[@]} == 0 )); then echo 'Please select at least one seed.' >&2; exit 1; fi
if [[ ! -f "$SOURCE/main.py" ]]; then echo "Framework not found: $SOURCE/main.py" >&2; exit 1; fi
if ! command -v "$PYTHON" >/dev/null 2>&1; then echo "Python not found: $PYTHON" >&2; exit 1; fi
if [[ ! -f "$COLLECTION/manifests/DATASET_MANIFEST.json" ]]; then
  echo "Registered collection not found: $COLLECTION" >&2; exit 1
fi
if [[ ! -f "$EVIDENCE/feature_evidence.json" ]]; then
  echo "Complete feature evidence not found: $EVIDENCE/feature_evidence.json" >&2
  echo 'Finish the local PCAP-derived export and copy it to the cluster first.' >&2
  exit 1
fi


SEED_LIST="$(IFS=,; echo "${SEEDS[*]}")"
SEED_OPTION="seeds=[$SEED_LIST]"
COMMON=(
  dataset=ciciomt2024 budget=research detector=none
  "experiment_dir=$EXPERIMENT_DIR" "parallel_workers=1"
  'evaluation.max_samples=null' progress=auto
  "$SEED_OPTION"
)

mkdir -p "$RUNS_ROOT"
echo "[*] Repository : $ROOT_DIR"
echo "[*] Collection : $COLLECTION"
echo "[*] Evidence   : $EVIDENCE"
echo "[*] Experiment : $EXPERIMENT_DIR"
echo "[*] All seeds  : $SEED_LIST"

if (( TRAIN_TARGETS )); then
  echo '=================================================================='
  echo "[*] Training RF targets | seeds=$SEED_LIST"
  "$PYTHON" -B -u "$SOURCE/main.py" action=train_nids model=random_forest \
    model/training=sklearn "model.params.n_jobs=$RF_JOBS" gpu=cpu 'gpu_partitions=[cpu]' \
    "${COMMON[@]}"
fi

if (( TRAIN_SURROGATES )); then
  echo '=================================================================='
  echo "[*] Training independent JMILA surrogates | seeds=$SEED_LIST"
  "$PYTHON" -B -u "$SOURCE/main.py" action=train_nids model=jmila_surrogate \
    model/training=default "gpu=$GPU" "gpu_partitions=[$GPU]" \
    "${COMMON[@]}"
fi

for ATTACK in "${ATTACKS[@]}"; do
  echo '=================================================================='
  echo "[*] Attack=$ATTACK | RF target | seeds=$SEED_LIST"

  if [[ "$ATTACK" == benign_centroid_drift ]]; then
    ACCESS=(evaluation.attack_access=model_independent surrogate_model.enabled=false)
    DEVICE=cpu
  else
    ACCESS=(evaluation.attack_access=transfer)
    DEVICE="$GPU"
  fi

  # Pointwise is generation-only; all other listed methods fit once per seed.
  if (( FIT_GENERATORS )) && [[ "$ATTACK" != nids_constrained_pointwise ]]; then
    echo "[+] Fitting $ATTACK for all seeds in ONE execution"
    "$PYTHON" -B -u "$SOURCE/main.py" action=train_attack \
      model=random_forest "attack=$ATTACK" "gpu=$DEVICE" \
      "gpu_partitions=[$DEVICE]" "${ACCESS[@]}" "${COMMON[@]}"
  fi

  if (( EVALUATE_ATTACKS )); then
    echo "[+] Evaluating $ATTACK for all seeds in ONE execution"
    "$PYTHON" -B -u "$SOURCE/main.py" action=evaluate_attack \
      model=random_forest "attack=$ATTACK" "gpu=$DEVICE" \
      "gpu_partitions=[$DEVICE]" "${ACCESS[@]}" "${COMMON[@]}"
  fi
done

# Each evaluate_attack execution already has summary.json, seed_metrics.csv,
# and a mean/std aggregate report. This read-only report compares completed
# research arms descriptively; native attack budgets need not be equivalent.
if (( MAKE_COMPARISON_REPORT )) && (( EVALUATE_ATTACKS )); then
  mkdir -p "$REPORT_DIR"
  echo '[*] Preparing registered descriptive comparison (no reruns)'
  if PYTHONPATH="$SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
      "$PYTHON" -B "$SOURCE/scripts/native_recipe_report.py" \
      --experiment-dir "$EXPERIMENT_DIR" --discover --mode attack \
      --reference benign_centroid_drift \
      --seeds "${SEEDS[@]}" --out "$REPORT_DIR/native_comparison.json"; then
    echo "[+] Descriptive comparison saved to: $REPORT_DIR"
  else
    echo '[!] Comparison report not produced: inspect the reporter error.' >&2
    echo '    All completed registered evaluations remain untouched.' >&2
  fi
fi

echo "[+] Finished: $EXPERIMENT_DIR"
echo '    Each action/attack has one execution containing every selected seed.'
