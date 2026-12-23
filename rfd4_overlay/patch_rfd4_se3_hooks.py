#!/usr/bin/env python3
"""Idempotent installer for opt-in pre_simulation / post_step guidance hooks in RFD4-Proteina.

Required for Pipeline v2 SE(3) rigid-body dock+fusion co-refinement (SE3DockRefiningGuidanceMetric).
Completely backward-compatible (no-op for all standard metrics that do not define pre_simulation/post_step).
"""
from __future__ import annotations

import sys
from pathlib import Path


GM_METHODS = '''
    def pre_simulation(self, x: dict[str, Tensor], batch: dict[str, Any], ts: dict[str, Tensor]) -> dict[str, Tensor]:
        """Optional hook called once before the flow-matching step loop."""
        for metric in self.metric_manager.metrics.values():
            hook = getattr(metric, "pre_simulation", None)
            if hook is not None:
                x = hook(x=x, batch=batch, ts=ts)
        return x

    def post_step(
        self,
        x: dict[str, Tensor],
        x_1_pred: dict[str, Tensor],
        batch: dict[str, Any],
        t: dict[str, Tensor],
        ts: dict[str, Tensor],
        step: int,
        nsteps: int,
    ) -> dict[str, Tensor]:
        """Optional hook called after each simulation + guidance step."""
        for metric in self.metric_manager.metrics.values():
            hook = getattr(metric, "post_step", None)
            if hook is not None:
                x = hook(x=x, x_1_pred=x_1_pred, batch=batch, t=t, ts=ts, step=step, nsteps=nsteps)
        return x
'''

FM_PRE_ANCHOR = "            # Keep only tokens that carry each modality.\n            x = self.apply_flow_emit_masks(x, batch)\n"
FM_PRE_INSERT = (
    "            if guidance_model is not None and hasattr(guidance_model, \"pre_simulation\"):\n"
    "                x = guidance_model.pre_simulation(x=x, batch=batch, ts=ts)\n"
    "                x = self.apply_flow_emit_masks(x, batch)\n"
)

FM_POST_ANCHOR = "                    for data_mode, d in delta.items():\n                        x[data_mode] = x[data_mode] + d.to(x[data_mode].dtype)\n"
FM_POST_INSERT = (
    "                    if hasattr(guidance_model, \"post_step\"):\n"
    "                        x = guidance_model.post_step(\n"
    "                            x=x,\n"
    "                            x_1_pred=x_1_pred,\n"
    "                            batch=batch,\n"
    "                            t=t,\n"
    "                            ts=ts,\n"
    "                            step=step,\n"
    "                            nsteps=nsteps,\n"
    "                        )\n"
)


def patch_repo(repo: Path) -> None:
    gm_path = repo / "src/rfproteina/guidance/guidance_model.py"
    fm_path = repo / "src/rfproteina/flow_matching/product_space_flow_matcher.py"
    for p in (gm_path, fm_path):
        if not p.exists():
            raise FileNotFoundError(f"Expected RFD4 file not found: {p}")

    # 1. Patch guidance_model.py
    gm_src = gm_path.read_text()
    if "def post_step(" not in gm_src:
        gm_src = gm_src.rstrip() + "\n" + GM_METHODS
        gm_path.write_text(gm_src)
        print(f"[PATCH] Added opt-in pre_simulation/post_step hooks to {gm_path}")
    else:
        print(f"[OK] {gm_path} already has pre_simulation/post_step hooks.")

    # 2. Patch product_space_flow_matcher.py
    fm_src = fm_path.read_text()
    changed = False
    if 'hasattr(guidance_model, "pre_simulation")' not in fm_src:
        if FM_PRE_ANCHOR not in fm_src:
            raise RuntimeError(f"Could not locate pre_simulation anchor in {fm_path}")
        fm_src = fm_src.replace(FM_PRE_ANCHOR, FM_PRE_ANCHOR + "\n" + FM_PRE_INSERT, 1)
        changed = True
    if 'hasattr(guidance_model, "post_step")' not in fm_src:
        if FM_POST_ANCHOR not in fm_src:
            raise RuntimeError(f"Could not locate post_step anchor in {fm_path}")
        fm_src = fm_src.replace(FM_POST_ANCHOR, FM_POST_ANCHOR + FM_POST_INSERT, 1)
        changed = True
    if changed:
        fm_path.write_text(fm_src)
        print(f"[PATCH] Wired opt-in pre_simulation/post_step calls into {fm_path}")
    else:
        print(f"[OK] {fm_path} already has pre_simulation/post_step calls.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: patch_rfd4_se3_hooks.py /path/to/RFD4-Proteina", file=sys.stderr)
        sys.exit(1)
    patch_repo(Path(sys.argv[1]).resolve())
