#!/usr/bin/env bash
#SBATCH --job-name=fd_fusion_v3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=fd_fusion_%j.out
#SBATCH --error=fd_fusion_%j.err

# Generic Slurm batch script for the Facilitated-Dissociation RFD4-Proteina Pipeline (v3).
# Edit the 4 path variables below (or override them via `sbatch --export=ALL,...`).
#
# Example (Pipeline v3 Empirical Dockability Funnel + AF2 + Stage-5 AF2 Model 1 IG THE Stress Test):
#   sbatch --export=ALL,RFD4_REPO=/path/to/RFD4-Proteina,BT_PDB=/path/to/binder_target.pdb,SYS_NAME=my_binder,DOCK_MODE=funnel,RUN_STRAIN=1 \
#     slurm/run_pipeline.sbatch

set -euo pipefail

PIPE_DIR="${PIPE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RFD4_REPO="${RFD4_REPO:?Set RFD4_REPO=/path/to/RFD4-Proteina}"
BT_PDB="${BT_PDB:?Set BT_PDB=/path/to/binder_target.pdb}"
SYS_NAME="${SYS_NAME:-dropin_binder}"
OUT_DIR="${OUT_DIR:-./runs/${SYS_NAME}_${SLURM_JOB_ID:-local}}"

# Pipeline v3 flags:
DOCK_MODE="${DOCK_MODE:-wide}"             # 'wide' (12 docks x 1 rep, ~12 min), 'funnel' (12-dock probe -> top-3 deep, ~25 min), or 'top3'
N_DOCKS="${N_DOCKS:-12}"
DOCK_ROTATIONS="${DOCK_ROTATIONS:-8000}"
DOCK_WORKERS="${DOCK_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
LENGTHS="${LENGTHS:-40-60 60-80}"
RUN_AF2="${RUN_AF2:-1}"                    # 1 to run AF2 validation after Stage 2 (and Stage 1.5 in funnel mode)
AF2_TOP_N="${AF2_TOP_N:-24}"
RUN_STRAIN="${RUN_STRAIN:-${RUN_AF3:-0}}"  # 1 to run Stage-5 Strained Ternary (TH/HE/THE) stress test on top hits
STRAIN_ENGINE="${STRAIN_ENGINE:-af2_m1_ig}" # 'af2_m1_ig' (default: AF2 model_1_ptm + initial_guess) or 'af3'
STRAIN_TOP_N="${STRAIN_TOP_N:-${AF3_TOP_N:-5}}"
USE_BINDER_TPL="${USE_BINDER_TPL:-0}"      # Set 1 for natural nanobodies/antibodies that unfold in single-seq AF2
APPTAINER_SIF="${APPTAINER_SIF:-}"         # Optional Python 3.12 container image (leave empty for bare venv)

EXTRA_FLAGS=()
if [[ "$RUN_AF2" == "1" ]]; then
  EXTRA_FLAGS+=(--run-af2 --af2-top-n "$AF2_TOP_N")
fi
if [[ "$RUN_STRAIN" == "1" ]]; then
  EXTRA_FLAGS+=(--run-strain --strain-engine "$STRAIN_ENGINE" --strain-top-n "$STRAIN_TOP_N")
fi
if [[ "$USE_BINDER_TPL" == "1" ]]; then
  EXTRA_FLAGS+=(--use-binder-template)
fi

export DATA_PATH="${DATA_PATH:-$RFD4_REPO/data_path}"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton-cache-${SLURM_JOB_ID:-0}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/inductor-cache-${SLURM_JOB_ID:-0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

run_cmd() {
  # shellcheck disable=SC2086
  "$RFD4_REPO/.venv/bin/python" "$PIPE_DIR/run_pipeline.py" \
    --rfd4-repo "$RFD4_REPO" \
    --binder-target "$BT_PDB" \
    --name "$SYS_NAME" \
    --out-dir "$OUT_DIR" \
    --dock-mode "$DOCK_MODE" \
    --n-docks "$N_DOCKS" \
    --dock-rotations "$DOCK_ROTATIONS" \
    --dock-workers "$DOCK_WORKERS" \
    --lengths $LENGTHS \
    "${EXTRA_FLAGS[@]}"
}

if [[ -n "$APPTAINER_SIF" ]]; then
  apptainer exec --nv \
    --bind "$RFD4_REPO:$RFD4_REPO" \
    --bind "$PIPE_DIR:$PIPE_DIR" \
    --bind "$(dirname "$(realpath "$BT_PDB")"):$(dirname "$(realpath "$BT_PDB")")" \
    "$APPTAINER_SIF" bash -c "
      set -euo pipefail
      source '$RFD4_REPO/.venv/bin/activate'
      export DATA_PATH='$DATA_PATH'
      export TRITON_CACHE_DIR='$TRITON_CACHE_DIR'
      export TORCHINDUCTOR_CACHE_DIR='$TORCHINDUCTOR_CACHE_DIR'
      export OMP_NUM_THREADS='$OMP_NUM_THREADS'
      python '$PIPE_DIR/run_pipeline.py' \
        --rfd4-repo '$RFD4_REPO' \
        --binder-target '$BT_PDB' \
        --name '$SYS_NAME' \
        --out-dir '$OUT_DIR' \
        --dock-mode '$DOCK_MODE' \
        --n-docks '$N_DOCKS' \
        --dock-rotations '$DOCK_ROTATIONS' \
        --dock-workers '$DOCK_WORKERS' \
        --lengths $LENGTHS \
        ${EXTRA_FLAGS[*]}
    "
else
  source "$RFD4_REPO/.venv/bin/activate"
  run_cmd
fi
