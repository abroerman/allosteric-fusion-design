#!/usr/bin/env bash
#SBATCH --job-name=fd_pipe_v5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=fd_pipe_v5_%j.out
#SBATCH --error=fd_pipe_v5_%j.err

# Generic Slurm batch script for the Allosteric Fusion RFD4-Proteina Design Pipeline (v5).
# Supports BOTH:
#   - DESIGN_MODE=fusion (v4 default: fuse Switch onto a pre-existing Binder+Target complex)
#   - DESIGN_MODE=denovo_binder (v5: generate a new de novo binder directly off Switch's C-terminus)
#
# Example 1 (v4 Fusion Funnel + AF2 + Stage-5 AF2 Model 1 IG THE Stress Test):
#   sbatch --export=ALL,RFD4_REPO=/path/to/RFD4-Proteina,BT_PDB=/path/to/binder_target.pdb,SYS_NAME=my_binder,DOCK_MODE=funnel,RUN_STRAIN=1 \
#     slurm/run_pipeline.sbatch
#
# Example 2 (v5 Direct De Novo Switch-Fused Biosensor + Two-Stage Partial Diffusion + AF3 + AF2):
#   sbatch --export=ALL,DESIGN_MODE=denovo_binder,RFD4_REPO=/path/to/RFD4-Proteina,TARGET_CIF=/path/to/target.cif,SYS_NAME=my_biosensor,HOTSPOTS="C:18,C:19,C:22,C:47,C:82",PD_HOTSPOTS="C:18,C:19,C:22",RUN_PD=1,RUN_AF2=1 \
#     slurm/run_pipeline.sbatch

set -euo pipefail

PIPE_DIR="${PIPE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RFD4_REPO="${RFD4_REPO:?Set RFD4_REPO=/path/to/RFD4-Proteina}"
DESIGN_MODE="${DESIGN_MODE:-fusion}"       # 'fusion' (v4) or 'denovo_binder' (v5)
SYS_NAME="${SYS_NAME:-dropin_design}"
OUT_DIR="${OUT_DIR:-./runs/${SYS_NAME}_${SLURM_JOB_ID:-local}}"

# Common flags
DOCK_MODE="${DOCK_MODE:-wide}"             # 'wide', 'funnel', or 'top3'
N_DOCKS="${N_DOCKS:-12}"
DOCK_ROTATIONS="${DOCK_ROTATIONS:-8000}"
DOCK_WORKERS="${DOCK_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
RUN_AF2="${RUN_AF2:-1}"
AF2_TOP_N="${AF2_TOP_N:-24}"
APPTAINER_SIF="${APPTAINER_SIF:-}"

# Mode-specific flags
BT_PDB="${BT_PDB:-}"
LENGTHS="${LENGTHS:-40-60 60-80}"
RUN_STRAIN="${RUN_STRAIN:-${RUN_AF3:-0}}"
STRAIN_ENGINE="${STRAIN_ENGINE:-af2_m1_ig}"
STRAIN_TOP_N="${STRAIN_TOP_N:-${AF3_TOP_N:-5}}"
USE_BINDER_TPL="${USE_BINDER_TPL:-0}"

# v5 denovo_binder flags
TARGET_CIF="${TARGET_CIF:-}"
SEED_BINDERS="${SEED_BINDERS:-}"
TARGET_KEEP="${TARGET_KEEP:-}"
TARGET_FREE_RES="${TARGET_FREE_RES:-}"
TARGET_CLASH_SPEC="${TARGET_CLASH_SPEC:-}"
HOTSPOTS="${HOTSPOTS:-}"
HB_ACCEPTORS="${HB_ACCEPTORS:-}"
TARGET_BURIED="${TARGET_BURIED:-}"
BINDER_LENGTHS="${BINDER_LENGTHS:-105-130}"
RUN_PD="${RUN_PD:-0}"
PD_HOTSPOTS="${PD_HOTSPOTS:-}"
COUNTERSCREEN_STATES="${COUNTERSCREEN_STATES:-}"
INCLUDE_APO="${INCLUDE_APO:-0}"

ARGS=(
  --design-mode "$DESIGN_MODE"
  --rfd4-repo "$RFD4_REPO"
  --name "$SYS_NAME"
  --out-dir "$OUT_DIR"
  --dock-mode "$DOCK_MODE"
  --n-docks "$N_DOCKS"
  --dock-rotations "$DOCK_ROTATIONS"
  --dock-workers "$DOCK_WORKERS"
)

BIND_INPUTS=()
if [[ "$DESIGN_MODE" == "fusion" ]]; then
  : "${BT_PDB:?Set BT_PDB=/path/to/binder_target.pdb for DESIGN_MODE=fusion}"
  ARGS+=(--binder-target "$BT_PDB" --lengths $LENGTHS)
  BIND_INPUTS+=("$(dirname "$(realpath "$BT_PDB")")")
  [[ "$RUN_STRAIN" == "1" ]] && ARGS+=(--run-strain --strain-engine "$STRAIN_ENGINE" --strain-top-n "$STRAIN_TOP_N")
  [[ "$USE_BINDER_TPL" == "1" ]] && ARGS+=(--use-binder-template)
else
  : "${TARGET_CIF:?Set TARGET_CIF=/path/to/target.cif for DESIGN_MODE=denovo_binder}"
  ARGS+=(--target "$TARGET_CIF" --binder-lengths $BINDER_LENGTHS)
  BIND_INPUTS+=("$(dirname "$(realpath "$TARGET_CIF")")")
  [[ -n "$SEED_BINDERS" ]] && ARGS+=(--seed-binders $SEED_BINDERS)
  [[ -n "$TARGET_KEEP" ]] && ARGS+=(--target-keep "$TARGET_KEEP")
  [[ -n "$TARGET_FREE_RES" ]] && ARGS+=(--target-free-res "$TARGET_FREE_RES")
  [[ -n "$TARGET_CLASH_SPEC" ]] && ARGS+=(--target-clash-spec "$TARGET_CLASH_SPEC")
  [[ -n "$HOTSPOTS" ]] && ARGS+=(--hotspots "$HOTSPOTS")
  [[ -n "$HB_ACCEPTORS" ]] && ARGS+=(--hb-acceptors "$HB_ACCEPTORS")
  [[ -n "$TARGET_BURIED" ]] && ARGS+=(--target-buried "$TARGET_BURIED")
  [[ "$RUN_PD" == "1" ]] && ARGS+=(--run-partial-diffusion)
  [[ -n "$PD_HOTSPOTS" ]] && ARGS+=(--pd-hotspots "$PD_HOTSPOTS")
  [[ -n "$COUNTERSCREEN_STATES" ]] && ARGS+=(--counterscreen-states $COUNTERSCREEN_STATES)
  [[ "$INCLUDE_APO" == "1" ]] && ARGS+=(--include-apo)
fi

[[ "$RUN_AF2" == "1" ]] && ARGS+=(--run-af2 --af2-top-n "$AF2_TOP_N")

LOCAL_TMP="${L_SCRATCH_JOB:-${TMPDIR:-/tmp}}"
export DATA_PATH="${DATA_PATH:-$RFD4_REPO/data_path}"
export TRITON_CACHE_DIR="${LOCAL_TMP}/triton-cache-${SLURM_JOB_ID:-0}"
export TORCHINDUCTOR_CACHE_DIR="${LOCAL_TMP}/inductor-cache-${SLURM_JOB_ID:-0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [[ -n "$APPTAINER_SIF" ]]; then
  BIND_ARGS=(--bind "$RFD4_REPO:$RFD4_REPO" --bind "$PIPE_DIR:$PIPE_DIR")
  for bdir in "${BIND_INPUTS[@]}"; do
    BIND_ARGS+=(--bind "$bdir:$bdir")
  done
  apptainer exec --nv "${BIND_ARGS[@]}" "$APPTAINER_SIF" bash -c "
    set -euo pipefail
    source '$RFD4_REPO/.venv/bin/activate'
    export DATA_PATH='$DATA_PATH'
    export TRITON_CACHE_DIR='$TRITON_CACHE_DIR'
    export TORCHINDUCTOR_CACHE_DIR='$TORCHINDUCTOR_CACHE_DIR'
    export OMP_NUM_THREADS='$OMP_NUM_THREADS'
    python '$PIPE_DIR/run_pipeline.py' $(printf '%q ' "${ARGS[@]}")
  "
else
  source "$RFD4_REPO/.venv/bin/activate"
  "$RFD4_REPO/.venv/bin/python" "$PIPE_DIR/run_pipeline.py" "${ARGS[@]}"
fi
