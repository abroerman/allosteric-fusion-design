#!/usr/bin/env bash
# Example: de novo binder (LHD101) — pure single-sequence AF2 validation (no template needed).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RFD4_REPO="${RFD4_REPO:?Set RFD4_REPO=/path/to/RFD4-Proteina}"

"$RFD4_REPO/.venv/bin/python" "$SCRIPT_DIR/run_pipeline.py" \
  --rfd4-repo "$RFD4_REPO" \
  --binder-target "${1:?Pass path to LHD101An1_R92V_V118Q_TH_1.pdb}" \
  --name as1_lhd101 \
  --out-dir ./runs/example_lhd101 \
  --n-docks 3 \
  --lengths 40-60 60-80 \
  --num-replicates 4 \
  --run-af2 \
  --af2-top-n 24
