#!/usr/bin/env bash
# Example (Pipeline v5): Direct de novo allosteric switch: new target-specific binder extending from AS0.
#
# Demonstrates the full v5 two-stage hotspot strategy:
#   - Stage 1: Dock AS0 around target + hotspots (or optional --seed-binders) with State-Y clash
#              strictly against structured target C:16-151.
#   - Stage 1.5/2: De novo C-terminal binder generation (105-130 aa, 0 Cys, C:1-15 FREE, C_RAS=BURIED)
#              using broad anchor hotspots (`hotAll`: C:38,C:41,C:81,C:84,C:85) + gentle early-only
#              SE(3) manifold guidance.
#   - Stage 2.5: Decoupled partial diffusion (`pt=(0.62, 0.22)`), tightening hotspots to focus on one
#              target region without constitutive over-packing.
#   - Stage 3/3B/4: Target-only-templated AF3 refolding + multi-state counter-screening + untemplated
#              AF2 monomer rigidity + State-Y clash overlay mmCIF export.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RFD4_REPO="${RFD4_REPO:?Set RFD4_REPO=/path/to/RFD4-Proteina}"

TARGET="${1:?Pass path to target.cif}"
AS0_X="${2:?Pass path to AS0_switch_X.pdb}"
AS0_Y="${3:?Pass path to AS0_switch_Y.pdb}"

"$RFD4_REPO/.venv/bin/python" "$SCRIPT_DIR/run_pipeline.py" \
  --design-mode denovo_binder \
  --rfd4-repo "$RFD4_REPO" \
  --name as0_newbinder \
  --out-dir ./runs/example_v5_as0_newbinder \
  --target "$TARGET" \
  --target-keep "A:81-126,C:1-151" \
  --target-free-res "C:1-15" \
  --target-clash-spec "C:16-151" \
  --switch-x "$AS0_X" \
  --switch-y "$AS0_Y" \
  --hotspots "C:38,C:41,C:81,C:84,C:85" \
  --hb-acceptors "C:81,C:84" \
  --target-buried "C:81,C:84" \
  --switch-face-rasa-mode light5_ca \
  --binder-lengths 105-130 \
  --dock-mode funnel --n-docks 12 --funnel-promote 6 --funnel-probe-reps 2 --funnel-reps 16 \
  --run-partial-diffusion --pd-hotspots "C:81,C:84,C:85" --pd-top-n 6 --pd-replicates 16 \
  --include-apo \
  --run-af2 --af2-top-n 24
