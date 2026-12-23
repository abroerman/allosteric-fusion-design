#!/usr/bin/env bash
# Example: natural camelid nanobody binder (LaM2 bound to mCherry).
# Passes --use-binder-template so database-free AF2 templates ONLY the natural nanobody fold
# while keeping Switch + Fusion 100% untemplated for an unbiased rigidity test.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RFD4_REPO="${RFD4_REPO:?Set RFD4_REPO=/path/to/RFD4-Proteina}"

"$RFD4_REPO/.venv/bin/python" "$SCRIPT_DIR/run_pipeline.py" \
  --rfd4-repo "$RFD4_REPO" \
  --binder-target "${1:?Pass path to mCherry_LaM2.pdb}" \
  --name as1_mcherry_lam2 \
  --out-dir ./runs/example_mcherry_lam2 \
  --n-docks 3 \
  --lengths 40-60 60-80 \
  --num-replicates 4 \
  --run-af2 \
  --af2-top-n 24 \
  --use-binder-template
