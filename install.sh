#!/usr/bin/env bash
# Installer for the Facilitated-Dissociation RFD4-Proteina Fusion Pipeline (v4).
#
# Usage:
#   ./install.sh /path/to/RFD4-Proteina [--skip-test]
#
# What it does:
#   1. Verifies the target directory is a valid RFD4-Proteina clone.
#   2. Copies custom differentiable guidance metrics (`state_y_clash_guidance.py`, `se3_dock_refiner.py`)
#      and v1/v2 guidance Hydra configs into RFD4-Proteina.
#   3. Idempotently wires the opt-in `pre_simulation`/`post_step` hooks into `guidance_model.py` and
#      `product_space_flow_matcher.py` (needed for v2 SE(3) rigid-body dock+fusion co-refinement;
#      100% backward-compatible no-op for all standard metrics).
#   4. Verifies Python dependencies (biotite, scipy, numpy, torch, rfproteina) inside RFD4-Proteina's venv.
#   5. Runs the monomer-host + SE(3) moving_crd inference-mode unit tests.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RFD4_REPO="${1:-${RFD4_REPO:-}}"
SKIP_TEST="${2:-}"

if [[ -z "$RFD4_REPO" ]]; then
  echo "Usage: $0 /path/to/RFD4-Proteina [--skip-test]"
  echo "   or: RFD4_REPO=/path/to/RFD4-Proteina $0"
  exit 1
fi

RFD4_REPO="$(cd "$RFD4_REPO" && pwd)"

if [[ ! -d "$RFD4_REPO/src/rfproteina" || ! -d "$RFD4_REPO/configs/guidance" ]]; then
  echo "[ERROR] '$RFD4_REPO' does not look like an RFD4-Proteina repository (missing src/rfproteina or configs/guidance)."
  exit 1
fi

echo "=== Installing Facilitated-Dissociation RFD4-Proteina v4 (BB+CB + fp32 SE(3)) overlay into: $RFD4_REPO ==="

mkdir -p "$RFD4_REPO/src/rfproteina/metrics/custom_metrics"
cp -v "$SCRIPT_DIR/rfd4_overlay/src/rfproteina/metrics/custom_metrics/__init__.py" \
      "$RFD4_REPO/src/rfproteina/metrics/custom_metrics/__init__.py"
cp -v "$SCRIPT_DIR/rfd4_overlay/src/rfproteina/metrics/custom_metrics/state_y_clash_guidance.py" \
      "$RFD4_REPO/src/rfproteina/metrics/custom_metrics/state_y_clash_guidance.py"
cp -v "$SCRIPT_DIR/rfd4_overlay/src/rfproteina/metrics/custom_metrics/se3_dock_refiner.py" \
      "$RFD4_REPO/src/rfproteina/metrics/custom_metrics/se3_dock_refiner.py"

for cfg in \
  state_y_clash_fusion_monomer.yaml \
  state_y_clash_fusion_only.yaml \
  state_y_clash_v2_broad_fixed.yaml \
  state_y_clash_v2_moving_crd.yaml \
  state_y_clash_v4_bbcb.yaml; do
  cp -v "$SCRIPT_DIR/rfd4_overlay/configs/guidance/$cfg" \
        "$RFD4_REPO/configs/guidance/$cfg"
done

# Locate Python inside RFD4-Proteina venv or active environment
if [[ -x "$RFD4_REPO/.venv/bin/python" ]]; then
  PY_BIN="$RFD4_REPO/.venv/bin/python"
else
  PY_BIN="$(command -v python3 || command -v python)"
fi
echo "Using Python: $PY_BIN"

echo "=== Wiring opt-in SE(3) pre_simulation / post_step hooks (idempotent) ==="
"$PY_BIN" "$SCRIPT_DIR/rfd4_overlay/patch_rfd4_se3_hooks.py" "$RFD4_REPO"

"$PY_BIN" -c "
import torch, numpy, scipy, biotite
import rfproteina.metrics.custom_metrics.state_y_clash_guidance as m1
import rfproteina.metrics.custom_metrics.se3_dock_refiner as m2
from rfproteina.guidance.guidance_model import GuidanceModel
assert hasattr(GuidanceModel, 'pre_simulation') and hasattr(GuidanceModel, 'post_step')
print('[OK] Imported torch, numpy, scipy, biotite, StateYClashGuidanceMetric, SE3DockRefiningGuidanceMetric, and SE(3) hooks.')
"

if [[ "$SKIP_TEST" != "--skip-test" ]]; then
  echo "=== Running monomer-host + SE(3) moving_crd unit tests ==="
  RFD4_REPO="$RFD4_REPO" "$PY_BIN" "$SCRIPT_DIR/tests/test_guidance_unit.py"
fi

echo ""
echo "=== Pipeline v4 installation complete! ==="
echo "Export RFD4_REPO='$RFD4_REPO' (or pass --rfd4-repo) and run:"
echo "  $PY_BIN $SCRIPT_DIR/run_pipeline.py --binder-target /path/to/binder_target.pdb --name my_binder --out-dir ./out --dock-mode wide --run-af2"
echo "  # Or for maximum yield (Stage-1.5 empirical dockability funnel + Stage-5 AF2 Model 1 IG THE stress test):"
echo "  $PY_BIN $SCRIPT_DIR/run_pipeline.py --binder-target /path/to/binder_target.pdb --name my_binder --out-dir ./out --dock-mode funnel --run-af2 --run-strain"
