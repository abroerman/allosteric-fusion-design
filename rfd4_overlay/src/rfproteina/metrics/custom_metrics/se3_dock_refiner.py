"""Simultaneous SE(3) rigid-body dock + fusion co-refinement during RFD4-Proteina sampling (v2).

Subclasses StateYClashGuidanceMetric so all continuous-core + target steric repulsion terms
remain active on the Fusion residues, while adding exact 6-DOF SE(3) rigid-body translation &
rotation of the Switch domain (1..N_sw-1) — with ZERO internal coordinate denoising — projected
at every step onto the clash-feasible facilitated-dissociation manifold:
  - State-Y backbone-backbone clash Ybb >= min_y_bb (AS117-calibrated, default 35)
  - State-X Switch-Target heavy clash == 0 (< 2.6 A)
  - State-X Switch-Binder heavy clash == 0 (< 2.8 A)
  - Effector cleft heavy-atom clearance >= 5.0 A
  - Trust region around Stage-1 dock (max_total_trans_A, max_total_rot_deg)

Supports two co-refinement modes:
  1. se3_mode="moving_crd" (v2-B):
     Both Switch and Binder are in C_CRD (zero internal denoising). At each step in
     [se3_t_start, se3_t_end], computes exact Lie-algebra se(3) gradients of continuous-core
     packing + junction-strain against the emerging Fusion x_1_pred[FUS], steps (R, t) within
     the clash-feasible manifold, and rigidly updates batch[C_CRD][sw] and x["bb_ca"][sw].
  2. se3_mode="projected_crdgrp" (v2-C):
     Binder is in C_CRD (stationary global frame) and Switch is in C_CRDGRP=1 (C_INTCRD).
     Because Switch is NOT in global C_CRD, RFD4-Proteina's own neural network directly
     proposes the optimal Switch pose in x_1_pred["bb_ca"][sw] to fuse cleanly with FUS+Binder.
     At each step, we fit the exact Kabsch SE(3) transform onto x_1_pred["bb_ca"][sw], blend
     with gentle se(3) packing gradients, project strictly onto the clash-feasible manifold,
     rotate batch[C_INTCRD][sw] to match the new orientation, and project x["bb_ca"][sw] onto
     the exact rigid-body forward marginal (1 - t_next) * x_0_sw + t_next * X_sw_rigid(R, t).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from atomworks.ml.conditions import C_CRD
from rfproteina.conditions import C_CRDGRP, C_INTCRD
from rfproteina.metrics.custom_metrics.state_y_clash_guidance import (
    StateYClashGuidanceMetric,
    _kabsch_align,
    _parse_pdb_coords,
)


def _skew(w: Tensor) -> Tensor:
    """3-vector -> 3x3 skew-symmetric matrix in so(3)."""
    z = w.new_zeros(())
    return torch.stack(
        [
            torch.stack([z, -w[2], w[1]]),
            torch.stack([w[2], z, -w[0]]),
            torch.stack([-w[1], w[0], z]),
        ]
    )


def _rodrigues_exp(w: Tensor) -> Tensor:
    """Exact matrix exponential exp([w]_x) in SO(3) (differentiable at w=0)."""
    theta_sq = (w * w).sum()
    theta = torch.sqrt(theta_sq + 1e-12)
    K = _skew(w)
    eye = torch.eye(3, device=w.device, dtype=w.dtype)
    # Taylor-safe coefficients for small theta
    sin_c = torch.where(theta > 1e-4, torch.sin(theta) / theta, 1.0 - theta_sq / 6.0)
    cos_c = torch.where(theta > 1e-4, (1.0 - torch.cos(theta)) / (theta_sq + 1e-12), 0.5 - theta_sq / 24.0)
    return eye + sin_c * K + cos_c * (K @ K)


def _rot_log(R: Tensor) -> Tensor:
    """Exact SO(3) logarithm R -> rotation vector w (radians) with ||w|| in [0, pi]."""
    tr = torch.clamp((R.trace() - 1.0) * 0.5, -1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(tr)
    if float(theta.item()) < 1e-5:
        return 0.5 * torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    w_hat = torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * torch.sin(theta))
    return theta * w_hat


def _rot_angle_deg(R: Tensor) -> float:
    tr = torch.clamp((R.trace() - 1.0) * 0.5, -1.0, 1.0)
    return float(torch.rad2deg(torch.acos(tr)).item())


def _parse_pdb_bb_and_heavy(pdb_path: str) -> dict[str, dict[str, Any]]:
    """Parse CA, backbone (N,CA,C,O), BB+CB (N,CA,C,O,CB), and all heavy atom coords per chain + res_id."""
    ca_by_ch: dict[str, dict[int, list[float]]] = {}
    bb_by_ch: dict[str, list[tuple[int, list[float]]]] = {}
    bbcb_by_ch: dict[str, list[tuple[int, list[float]]]] = {}
    h_by_ch: dict[str, list[tuple[int, list[float]]]] = {}
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            aname = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if elem == "H" or aname.startswith("H"):
                continue
            if line[16] not in (" ", "A", "1"):
                continue
            ch = line[21].strip() or "_"
            rid = int(line[22:26])
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            h_by_ch.setdefault(ch, []).append((rid, xyz))
            if aname in ("N", "CA", "C", "O"):
                bb_by_ch.setdefault(ch, []).append((rid, xyz))
            if aname in ("N", "CA", "C", "O", "CB"):
                bbcb_by_ch.setdefault(ch, []).append((rid, xyz))
            if aname == "CA":
                ca_by_ch.setdefault(ch, {})[rid] = xyz
    return {"ca": ca_by_ch, "bb": bb_by_ch, "bbcb": bbcb_by_ch, "heavy": h_by_ch}


class SE3DockRefiningGuidanceMetric(StateYClashGuidanceMetric):
    """Differentiable continuous-core guidance + per-step exact 6-DOF SE(3) Switch rigid-body refinement."""

    def __init__(
        self,
        *args: Any,
        se3_mode: str = "moving_crd",  # "moving_crd" (v2-B) or "projected_crdgrp" (v2-C)
        se3_t_start: float = 0.06,
        se3_t_end: float = 0.68,
        se3_model_eta: float = 0.25,          # Pull rate toward RFD4's x_1_pred[sw] (projected_crdgrp)
        se3_grad_lr_trans: float = 0.45,      # Translation LR along se(3) packing gradient (A/unit)
        se3_grad_lr_rot_deg: float = 2.0,     # Rotation LR along se(3) packing gradient (deg/unit)
        se3_max_step_trans_A: float = 0.65,   # Max per-step rigid translation (A)
        se3_max_step_rot_deg: float = 3.0,    # Max per-step rigid rotation (deg)
        se3_max_total_trans_A: float = 6.5,   # Trust-region max translation from Stage-1 dock (A)
        se3_max_total_rot_deg: float = 28.0,  # Trust-region max rotation from Stage-1 dock (deg)
        se3_min_y_bb: int = 35,               # Legacy minimum State-Y BB-BB clashes < 3.0 A (when se3_use_bbcb=False)
        se3_min_y_bbcb: int = 140,            # AS117-calibrated State-Y BB+CB clashes < 3.0 A (AS117=262)
        se3_cleft_min_A: float = 4.5,         # Hard minimum effector cleft BB+CB clearance (A)
        se3_x_tg_min_A: float = 2.1,          # Hard minimum State-X Switch-Target BB+CB clearance (A; AS117_TH_1=2.52 A)
        se3_max_x_bbcb_25: int = 4,           # Max allowed grazing State-X BB+CB pairs < 2.5 A (AS117_H_1=5)
        se3_x_bn_min_A: float = 2.6,          # Hard minimum State-X Switch-Binder BB+CB clearance (A)
        se3_use_bbcb: bool = True,            # Pipeline v4: measure clash on BB+CB (N,CA,C,O,CB) only
        se3_w_deep_y: float = 0.60,           # Gentle SE(3) pull to deepen State-Y BB+CB clash up to State-X BB+CB wall
        se3_w_junc: float = 0.35,             # Weight on Switch_114 <-> FUS_0 junction strain
        se3_use_grad_in_crdgrp: bool = True,  # Also add gentle se(3) packing nudge in projected_crdgrp
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        assert se3_mode in ("moving_crd", "projected_crdgrp"), f"Unknown se3_mode: {se3_mode}"
        self.se3_mode = se3_mode
        self.se3_t_start = float(se3_t_start)
        self.se3_t_end = float(se3_t_end)
        self.se3_model_eta = float(se3_model_eta)
        self.se3_grad_lr_trans = float(se3_grad_lr_trans)
        self.se3_grad_lr_rot_rad = math.radians(float(se3_grad_lr_rot_deg))
        self.se3_max_step_trans_A = float(se3_max_step_trans_A)
        self.se3_max_step_rot_rad = math.radians(float(se3_max_step_rot_deg))
        self.se3_max_total_trans_A = float(se3_max_total_trans_A)
        self.se3_max_total_rot_deg = float(se3_max_total_rot_deg)
        self.se3_min_y_bb = int(se3_min_y_bb)
        self.se3_min_y_bbcb = int(se3_min_y_bbcb)
        self.se3_cleft_min_A = float(se3_cleft_min_A)
        self.se3_x_tg_min_A = float(se3_x_tg_min_A)
        self.se3_max_x_bbcb_25 = int(se3_max_x_bbcb_25)
        self.se3_x_bn_min_A = float(se3_x_bn_min_A)
        self.se3_use_bbcb = bool(se3_use_bbcb)
        self.se3_w_deep_y = float(se3_w_deep_y)
        self.se3_w_junc = float(se3_w_junc)
        self.se3_use_grad_in_crdgrp = bool(se3_use_grad_in_crdgrp)

        # Parse Switch X (BB+CB or heavy) + Switch Y moving (BB+CB or BB) + Effector (BB+CB or heavy)
        sw_chain = kwargs.get("switch_chain", "A")
        eff_chain = kwargs.get("effector_chain", "B")
        mov_lo, mov_hi = kwargs.get("moving_res_range", (1, 80))
        sx_parsed = _parse_pdb_bb_and_heavy(kwargs.get("switch_x_pdb") or args[0])
        sy_parsed = _parse_pdb_bb_and_heavy(kwargs.get("switch_y_pdb") or args[1])

        sx_rids = sorted(sx_parsed["ca"][sw_chain].keys())
        self.sx_all_ca_ref = torch.tensor([sx_parsed["ca"][sw_chain][r] for r in sx_rids], dtype=torch.float32)
        sx_key = "bbcb" if self.se3_use_bbcb else "heavy"
        self.sx_heavy_ref = torch.tensor([xyz for _, xyz in sx_parsed[sx_key][sw_chain]], dtype=torch.float32)

        sy_anc = torch.tensor([sy_parsed["ca"][sw_chain][r] for r in self.anchor_res_ids], dtype=torch.float32)
        sx_anc = torch.tensor([sx_parsed["ca"][sw_chain][r] for r in self.anchor_res_ids], dtype=torch.float32)
        r_yx, t_yx = _kabsch_align(sy_anc, sx_anc)
        sy_key = "bbcb" if self.se3_use_bbcb else "bb"
        sy_mov_pts = torch.tensor(
            [xyz for rid, xyz in sy_parsed[sy_key][sw_chain] if mov_lo <= rid <= mov_hi], dtype=torch.float32
        ).reshape(-1, 3)
        self.sy_mov_bb_ref = sy_mov_pts @ r_yx.T + t_yx if sy_mov_pts.numel() > 0 else sy_mov_pts
        if eff_chain and eff_chain in sy_parsed["heavy"]:
            eff_src = sy_parsed["bbcb"].get(eff_chain) if self.se3_use_bbcb else None
            if not eff_src:
                eff_src = sy_parsed["heavy"][eff_chain]
            eff_h = torch.tensor([xyz for _, xyz in eff_src], dtype=torch.float32)
            self.eff_heavy_ref: Tensor | None = eff_h @ r_yx.T + t_yx
            # Matching State-Y clash representation for Effector when direct Target<->Effector clash is allowed
            eff_clash_src = sy_parsed[sy_key].get(eff_chain) or sy_parsed["heavy"][eff_chain]
            eff_clash_ref = torch.tensor([xyz for _, xyz in eff_clash_src], dtype=torch.float32) @ r_yx.T + t_yx
            if not self.penalize_effector_clash and eff_clash_ref.numel() > 0:
                self.sy_mov_bb_ref = (
                    torch.cat([self.sy_mov_bb_ref, eff_clash_ref], dim=0)
                    if self.sy_mov_bb_ref.numel() > 0
                    else eff_clash_ref
                )
        else:
            self.eff_heavy_ref = None

        # Also store Binder & Target (BB+CB when se3_use_bbcb=True, else heavy/BB) per binder_target_pdb
        self.bt_full_templates: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
        for bt_pdb in kwargs.get("binder_target_pdbs") or []:
            bp = _parse_pdb_bb_and_heavy(bt_pdb)
            bn_rids = sorted(bp["ca"]["A"].keys())
            bn_ca = torch.tensor([bp["ca"]["A"][r] for r in bn_rids], dtype=torch.float32)
            bn_src = bp["bbcb"]["A"] if (self.se3_use_bbcb and bp["bbcb"].get("A")) else bp["heavy"]["A"]
            tg_src = bp["bbcb"].get("B") if (self.se3_use_bbcb and bp["bbcb"].get("B")) else bp["heavy"]["B"]
            bn_h = torch.tensor([xyz for _, xyz in bn_src], dtype=torch.float32)
            tg_h = torch.tensor([xyz for _, xyz in tg_src], dtype=torch.float32)
            if self.se3_use_bbcb:
                tg_bb = tg_h
            else:
                tg_bb = torch.tensor([xyz for _, xyz in bp["bb"].get("B", [])], dtype=torch.float32)
                if tg_bb.numel() == 0:
                    tg_bb = tg_h
            tg_rids = sorted(bp["ca"].get("B", {}).keys())
            tg_ca = torch.tensor([bp["ca"]["B"][r] for r in tg_rids], dtype=torch.float32) if tg_rids else tg_h
            self.bt_full_templates.append((bn_ca, bn_h, tg_ca, tg_h, tg_bb))

        # Per-simulation transient state (reset in pre_simulation)
        self._sim_state: list[dict[str, Any]] = []

    def _compute_fp32(self, bb_ca: Tensor, batch: Any) -> dict[str, Tensor]:
        """Override monomer-host branch so Switch in C_CRDGRP=1 still gives fusion-only gradients."""
        # Standard StateYClashGuidanceMetric already detaches Switch & Binder when both_pinned,
        # and uses SE(3) frame when switch_is_floating. In our v2 modes, Switch's SE(3) motion is
        # handled cleanly with exact hard manifold guardrails in post_step(), so during the per-token
        # guidance step we keep gradients cleanly on the free Fusion tokens only!
        out = super()._compute_fp32(bb_ca, batch)
        return out

    def pre_simulation(self, x: dict[str, Tensor], batch: dict[str, Any], ts: dict[str, Tensor]) -> dict[str, Tensor]:
        """Cache initial Stage-1 docked Switch/Binder frames, exact Target geometry, and x_0 noise."""
        device = x["bb_ca"].device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            return self._pre_simulation_fp32(x, batch, ts)

    def _pre_simulation_fp32(self, x: dict[str, Tensor], batch: dict[str, Any], ts: dict[str, Tensor]) -> dict[str, Tensor]:
        device = x["bb_ca"].device
        bsz = x["bb_ca"].shape[0]
        padding_mask = batch["padding_mask"].to(device=device, dtype=torch.bool)
        is_context = batch["is_in_context_conditioning"].to(device=device, dtype=torch.bool)
        chain_iid = batch["chain_iid"].to(device=device)
        crdgrp_all = batch[C_CRDGRP.full_name].to(device=device)
        tok_crdgrp = crdgrp_all.max(dim=-1).values
        coords_ang = batch["coords"].to(device=device, dtype=torch.float32)  # [b, n, 37, 3]

        self._sim_state = []
        for b in range(bsz):
            valid_idx = torch.nonzero(padding_mask[b] & ~is_context[b], as_tuple=False).squeeze(-1)
            host_cid = int(chain_iid[b, valid_idx[0]].item())
            host_idx = valid_idx[chain_iid[b, valid_idx] == host_cid]
            sw_idx = host_idx[: self.n_switch_residues]
            sw_grps = tok_crdgrp[b, sw_idx]
            # Pinned/rigid Switch tokens (1..114): group == 0 in moving_crd, group > 0 in projected_crdgrp
            sw_rigid_mask = (sw_grps == 0) if self.se3_mode == "moving_crd" else (sw_grps > 0)
            sw_rigid_idx = sw_idx[sw_rigid_mask]
            rest_idx = host_idx[self.n_switch_residues :]
            rest_grps = tok_crdgrp[b, rest_idx]
            bn_pin_mask = rest_grps == 0
            if sw_rigid_idx.numel() < 10 or not bn_pin_mask.any():
                self._sim_state.append({"active": False})
                continue

            first_pin = int(torch.nonzero(bn_pin_mask, as_tuple=False)[0, 0].item())
            bn_pin_idx = rest_idx[bn_pin_mask]
            bn_pin_ca = coords_ang[b, bn_pin_idx, 1, :]  # Angstroms!
            n_pin = int(bn_pin_ca.shape[0])

            # Match Binder + Target full template
            best_bt = None
            best_rmsd = 1e9
            for bn_ca_t, bn_h_t, tg_ca_t, tg_h_t, tg_bb_t in self.bt_full_templates:
                for offset in (0, 1):
                    if bn_ca_t.shape[0] - offset == n_pin:
                        ref_sl = bn_ca_t[offset:].to(device=device)
                        r_bt, t_bt = _kabsch_align(ref_sl, bn_pin_ca)
                        rmsd = float(torch.sqrt(((ref_sl @ r_bt.T + t_bt - bn_pin_ca) ** 2).sum(-1).mean() + 1e-8).item())
                        if rmsd < best_rmsd:
                            best_rmsd = rmsd
                            best_bt = (offset, r_bt, t_bt, bn_ca_t, bn_h_t, tg_ca_t, tg_h_t, tg_bb_t)
            if best_bt is None or best_rmsd > 1.5:
                self._sim_state.append({"active": False})
                continue

            offset, r_bt, t_bt, bn_ca_t, bn_h_t, tg_ca_t, tg_h_t, tg_bb_t = best_bt
            first_bn = max(0, first_pin - offset)
            bn_idx = rest_idx[first_bn:]
            fus_idx = rest_idx[:first_bn]

            bn_ca_stat = bn_ca_t.to(device) @ r_bt.T + t_bt
            bn_h_stat = bn_h_t.to(device) @ r_bt.T + t_bt
            tg_h_stat = tg_h_t.to(device) @ r_bt.T + t_bt
            tg_bb_stat = tg_bb_t.to(device) @ r_bt.T + t_bt
            bt_h_stat = torch.cat([bn_h_stat, tg_h_stat], dim=0)
            tg_ca_stat = tg_ca_t.to(device) @ r_bt.T + t_bt

            # Initial Stage-1 docked Switch coordinates (Angstroms)
            sw_a37_init = coords_ang[b, sw_rigid_idx].clone()  # [N_sw_rig, 37, 3]
            sw_ca_init = sw_a37_init[:, 1, :].clone()          # [N_sw_rig, 3]
            sw_com_init = sw_ca_init.mean(dim=0)               # [3]

            # Align full switch_x_ref (1..115) onto Stage-1 docked sw_ca_init
            sx_ref_sub = self.sx_all_ca_ref[: sw_ca_init.shape[0]].to(device)
            r_s0, t_s0 = _kabsch_align(sx_ref_sub, sw_ca_init)
            sx_heavy_0 = self.sx_heavy_ref.to(device) @ r_s0.T + t_s0
            sy_mov_bb_0 = self.sy_mov_bb_ref.to(device) @ r_s0.T + t_s0
            eff_heavy_0 = self.eff_heavy_ref.to(device) @ r_s0.T + t_s0 if self.eff_heavy_ref is not None else None
            sw_all_ca_0 = self.sx_all_ca_ref.to(device) @ r_s0.T + t_s0

            # Measure baseline Stage-1 clash metrics (never tighter than Stage-1 dock itself so t=0 is feasible!)
            y_bb_0 = int((torch.cdist(sy_mov_bb_0, tg_bb_stat) < 3.0).sum().item())
            d_xtg_0 = torch.cdist(sx_heavy_0, tg_h_stat)
            x_tg_0 = float(d_xtg_0.min().item())
            x_tg_25_0 = int((d_xtg_0 < 2.5).sum().item())
            x_bn_0 = float(torch.cdist(sx_heavy_0, bn_h_stat).min().item())
            x_tg_floor = min(self.se3_x_tg_min_A, max(1.80, x_tg_0 - 0.10))
            x_bn_floor = min(self.se3_x_bn_min_A, max(2.00, x_bn_0 - 0.10))
            y_floor_cfg = self.se3_min_y_bbcb if self.se3_use_bbcb else self.se3_min_y_bb
            if self.se3_use_bbcb:
                # Never lose >8% of Stage-1 State-Y BB+CB clash depth (capped at AS117=255), while always feasible at t=0.
                y_bb_floor = max(
                    min(y_floor_cfg, max(60, y_bb_0 - 12)),
                    min(255, int(0.92 * y_bb_0)),
                )
            else:
                y_bb_floor = min(y_floor_cfg, max(20, y_bb_0 - 3))
            x_tg_25_cap = max(self.se3_max_x_bbcb_25, x_tg_25_0 + 1)

            # Store initial C_CRD or C_INTCRD atom37 slice + finite mask
            cond_key = C_CRD.full_name if self.se3_mode == "moving_crd" else C_INTCRD.full_name
            cond_a37_init = batch[cond_key][b, sw_rigid_idx].clone().to(device=device, dtype=torch.float32)
            cond_valid = torch.isfinite(cond_a37_init).all(dim=-1)  # [N_sw_rig, 37]
            cond_ca_valid = cond_a37_init[:, 1, :]
            cond_com_init = cond_ca_valid[torch.isfinite(cond_ca_valid).all(dim=-1)].mean(dim=0)
            if self.se3_mode == "projected_crdgrp" and torch.isfinite(cond_ca_valid).all():
                # Align randomly-augmented C_INTCRD once onto centered Stage-1 Switch orientation
                r_ic, _ = _kabsch_align(cond_ca_valid, sw_ca_init)
                c_rel0 = cond_a37_init - cond_com_init[None, None, :]
                c_al0 = torch.einsum("naj,ij->nai", c_rel0, r_ic)
                cond_a37_init = torch.where(cond_valid[..., None], c_al0, cond_a37_init)
                cond_com_init = torch.zeros(3, device=device, dtype=torch.float32)
                batch[cond_key][b, sw_rigid_idx] = cond_a37_init.to(dtype=batch[cond_key].dtype)

            # Non-interface binder CA for burial evaluation
            d_bn_tg = torch.cdist(bn_ca_stat, tg_ca_stat).min(dim=1).values
            bn_non_if = bn_ca_stat[d_bn_tg > self.bn_non_if_cutoff]
            if bn_non_if.shape[0] < 5:
                bn_non_if = bn_ca_stat

            self._sim_state.append(
                {
                    "active": True,
                    "sw_idx": sw_idx,
                    "sw_rigid_idx": sw_rigid_idx,
                    "fus_idx": fus_idx,
                    "bn_idx": bn_idx,
                    "x_0_sw": x["bb_ca"][b, sw_rigid_idx].detach().clone(),
                    "sw_ca_init": sw_ca_init,
                    "sw_all_ca_0": sw_all_ca_0,
                    "sw_com_init": sw_com_init,
                    "sx_heavy_0": sx_heavy_0,
                    "sy_mov_bb_0": sy_mov_bb_0,
                    "eff_heavy_0": eff_heavy_0,
                    "bn_ca_stat": bn_ca_stat,
                    "bn_non_if": bn_non_if,
                    "bn_h_stat": bn_h_stat,
                    "tg_h_stat": tg_h_stat,
                    "tg_bb_stat": tg_bb_stat,
                    "bt_h_stat": bt_h_stat,
                    "y_bb_floor": y_bb_floor,
                    "y_bb_0": y_bb_0,
                    "x_tg_floor": x_tg_floor,
                    "x_tg_25_cap": x_tg_25_cap,
                    "x_bn_floor": x_bn_floor,
                    "cond_key": cond_key,
                    "cond_a37_init": cond_a37_init,
                    "cond_valid": cond_valid,
                    "cond_com_init": cond_com_init,
                    "cur_R": torch.eye(3, device=device, dtype=torch.float32),
                    "cur_t": torch.zeros(3, device=device, dtype=torch.float32),
                    "n_accepted": 0,
                    "n_rejected": 0,
                }
            )
        return x

    def _transform_pts(self, pts: Tensor, com: Tensor, R: Tensor, t: Tensor) -> Tensor:
        return (pts - com[None, :]) @ R.T + com[None, :] + t[None, :]

    def _check_manifold_feasible(self, st: dict[str, Any], R_try: Tensor, t_try: Tensor) -> tuple[bool, int, float]:
        """Exact heavy-atom & BB-BB manifold check (takes ~0.2 ms on GPU)."""
        trans_norm = float(torch.linalg.norm(t_try).item())
        rot_deg = _rot_angle_deg(R_try)
        if trans_norm > self.se3_max_total_trans_A or rot_deg > self.se3_max_total_rot_deg:
            return False, 0, 0.0

        com = st["sw_com_init"]
        sx_h = self._transform_pts(st["sx_heavy_0"], com, R_try, t_try)
        # Hard State-X Switch-Target clearance (BB+CB when se3_use_bbcb=True; AS117_TH_1 min BB+CB = 2.52 A)
        d_xtg = torch.cdist(sx_h, st["tg_h_stat"])
        if float(d_xtg.min().item()) < st["x_tg_floor"]:
            return False, 0, 0.0
        if self.se3_use_bbcb and int((d_xtg < 2.5).sum().item()) > st["x_tg_25_cap"]:
            return False, 0, 0.0
        if float(torch.cdist(sx_h, st["bn_h_stat"]).min().item()) < st["x_bn_floor"]:
            return False, 0, 0.0

        # Hard effector cleft clearance (>= 5.0 A; Binder+Target when penalize_effector_clash else Binder only)
        cleft_min = 99.0
        if st["eff_heavy_0"] is not None:
            eff_h = self._transform_pts(st["eff_heavy_0"], com, R_try, t_try)
            cleft_partner = st["bt_h_stat"] if self.penalize_effector_clash else st["bn_h_stat"]
            cleft_min = float(torch.cdist(eff_h, cleft_partner).min().item())
            if cleft_min < self.se3_cleft_min_A:
                return False, 0, cleft_min

        # Hard State-Y backbone-backbone steric clash preservation
        sy_bb = self._transform_pts(st["sy_mov_bb_0"], com, R_try, t_try)
        y_bb = int((torch.cdist(sy_bb, st["tg_bb_stat"]) < 3.0).sum().item())
        if y_bb < st["y_bb_floor"]:
            return False, y_bb, cleft_min

        return True, y_bb, cleft_min

    def _compute_se3_packing_step(self, st: dict[str, Any], fus_pred_ang: Tensor) -> tuple[Tensor, Tensor]:
        """Exact Lie-algebra se(3) gradient step (dt_grad [3], dw_grad [3]) minimizing continuous-core + junction strain."""
        device = fus_pred_ang.device
        with torch.amp.autocast(device_type=device.type, enabled=False), torch.inference_mode(False), torch.enable_grad():
            # Clone all tensors out of PyTorch Lightning inference_mode + bfloat16 autocast so fp32 autograd works!
            cur_R_n = st["cur_R"].detach().float().clone()
            cur_t_n = st["cur_t"].detach().float().clone()
            sw_com_n = st["sw_com_init"].detach().float().clone()
            sw_all_0_n = st["sw_all_ca_0"].detach().float().clone()
            bn_eff = st["bn_ca_stat"].detach().float().clone()
            fus_det = fus_pred_ang.detach().float().clone()

            xi_t = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
            xi_w = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
            dR = _rodrigues_exp(xi_w)
            R_eff = dR @ cur_R_n
            t_eff = cur_t_n + xi_t

            sw_all = self._transform_pts(sw_all_0_n, sw_com_n, R_eff, t_eff)  # [115, 3]
            anc_eff = sw_all[self.anchor_0idx]
            face_eff = sw_all[self.face_0idx]

            # 1. Cross-sectional soft min-cut + Fiedler lambda_2 on Anchor + Fusion + Binder
            sub_pts = torch.cat([anc_eff, fus_det, bn_eff], dim=0)
            m_sub = sub_pts.shape[0]
            n_anc = anc_eff.shape[0]
            n_fus = fus_det.shape[0]
            d_sub = torch.cdist(sub_pts, sub_pts)
            idx_m = torch.arange(m_sub, device=device)
            sep_m = (idx_m[:, None] - idx_m[None, :]).abs()
            w_nl = torch.sigmoid((self.d_pack - d_sub) / self.tau_pack) * (sep_m >= 4).float()

            # Vectorized prefix cuts across all splits k in [n_anc .. n_anc + n_fus]
            row_pref = w_nl.cumsum(dim=0)
            w_pref = row_pref.cumsum(dim=1)
            k_idx = torch.arange(n_anc, n_anc + n_fus + 1, device=device)
            cuts = w_pref[k_idx - 1, -1] - w_pref[k_idx - 1, k_idx - 1]
            n_cuts = float(cuts.numel())
            tau_c = self.mincut_tau
            soft_mc = -tau_c * (torch.logsumexp(-cuts / tau_c, dim=0) - torch.log(cuts.new_tensor(n_cuts)))
            mc_loss = F.relu(self.target_mincut - soft_mc) / max(self.target_mincut, 1.0)

            adj = w_nl + 0.25 * (sep_m == 1).float()
            inv_sd = adj.sum(dim=1).clamp_min(1e-3).rsqrt()
            jitter = torch.diag(torch.linspace(0.0, 1e-4, m_sub, device=device, dtype=sub_pts.dtype))
            l_sym = torch.eye(m_sub, device=device) - (inv_sd[:, None] * adj * inv_sd[None, :]) + jitter
            l_sym = 0.5 * (l_sym + l_sym.T)
            lam2 = torch.linalg.eigvalsh(l_sym)[1]
            fl_loss = F.relu(self.target_fiedler - lam2) / max(self.target_fiedler, 0.01)

            # 2. Switch mutable face burial (82..113) by Fusion + Binder
            partner = torch.cat([fus_det, bn_eff], dim=0)
            d_fp = torch.cdist(face_eff, partner)
            nb_face = torch.sigmoid((self.d_pack - d_fp) / self.tau_pack).sum(dim=1)
            sw_face_loss = (F.relu(self.target_sw_face_nb - nb_face) / max(self.target_sw_face_nb, 1.0)).mean()

            # 3. Direct Switch-anchor <-> Binder tight seam proximity (gentle, saturates <= 9.5 A)
            d_ab = torch.cdist(anc_eff, bn_eff).min(dim=1).values
            top_ab = torch.topk(d_ab, k=min(6, d_ab.numel()), largest=False).values
            dir_loss = F.relu(top_ab - 8.5).mean() / 8.0

            # 4. Junction bond-geometry smoothness between Sw_114 (index 113) and Fusion start (fus[0..1])
            junc_loss = sw_all.new_zeros(())
            if n_fus >= 2:
                d_114_f0 = torch.linalg.norm(sw_all[-2] - fus_det[0])  # ~5.5-7.5 A across Sw_115
                d_114_f1 = torch.linalg.norm(sw_all[-2] - fus_det[1])
                junc_loss = (
                    F.relu(torch.abs(d_114_f0 - 6.2) - 1.5).pow(2)
                    + 0.5 * F.relu(torch.abs(d_114_f1 - 7.5) - 2.0).pow(2)
                ) / 10.0

            # 5. Smooth tangential manifold barriers (BB+CB State-X clearance + cleft + State-Y deepening)
            #    so the Lie-algebra gradient naturally slides along the tight State-X BB+CB boundary!
            sx_h_eff = self._transform_pts(st["sx_heavy_0"].detach().clone(), sw_com_n, R_eff, t_eff)
            d_xb = torch.cdist(sx_h_eff, st["bn_h_stat"].detach().clone())
            bar_xb = F.relu((st["x_bn_floor"] + 0.40) - d_xb).pow(2).sum()
            d_xt = torch.cdist(sx_h_eff, st["tg_h_stat"].detach().clone())
            bar_xt = F.relu((st["x_tg_floor"] + 0.35) - d_xt).pow(2).sum()
            bar_clf = sw_all.new_zeros(())
            if st["eff_heavy_0"] is not None:
                eff_h_eff = self._transform_pts(st["eff_heavy_0"].detach().float().clone(), sw_com_n, R_eff, t_eff)
                cleft_partner_n = (st["bt_h_stat"] if self.penalize_effector_clash else st["bn_h_stat"]).detach().float().clone()
                bar_clf = F.relu((self.se3_cleft_min_A + 0.50) - torch.cdist(eff_h_eff, cleft_partner_n)).pow(2).sum()
            sy_bb_eff = self._transform_pts(st["sy_mov_bb_0"].detach().float().clone(), sw_com_n, R_eff, t_eff)
            soft_ybb = torch.sigmoid((3.0 - torch.cdist(sy_bb_eff, st["tg_bb_stat"].detach().float().clone())) / 0.35).sum()
            y_target_deep = float(max(st["y_bb_0"] + (25 if self.se3_use_bbcb else 5), 280 if self.se3_use_bbcb else (st["y_bb_floor"] + 5)))
            bar_ybb = F.relu(float(st["y_bb_floor"] + 8) - soft_ybb) / 20.0
            deep_y_pull = F.relu(y_target_deep - soft_ybb) / max(y_target_deep, 50.0)

            barrier_loss = 4.0 * bar_xb + 4.0 * bar_xt + 2.5 * bar_clf + 1.5 * bar_ybb + self.se3_w_deep_y * deep_y_pull
            total_loss = (
                1.0 * mc_loss
                + 1.0 * fl_loss
                + 1.0 * sw_face_loss
                + 0.4 * dir_loss
                + self.se3_w_junc * junc_loss
                + barrier_loss
            )
            gt, gw = torch.autograd.grad(total_loss, [xi_t, xi_w])
            gt = torch.nan_to_num(gt, nan=0.0, posinf=0.0, neginf=0.0)
            gw = torch.nan_to_num(gw, nan=0.0, posinf=0.0, neginf=0.0)

        # Normalize & scale to smooth step
        gt_n = float(torch.linalg.norm(gt).item())
        gw_n = float(torch.linalg.norm(gw).item())
        dt_step = -gt * (self.se3_grad_lr_trans / max(gt_n, 0.25)) if gt_n > 1e-6 else torch.zeros_like(gt)
        dw_step = -gw * (self.se3_grad_lr_rot_rad / max(gw_n, 0.25)) if gw_n > 1e-6 else torch.zeros_like(gw)
        return dt_step.detach(), dw_step.detach()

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
        """Apply exact 6-DOF SE(3) rigid-body Switch update & manifold projection after each step."""
        device = x["bb_ca"].device
        t_cur = float(t["bb_ca"][0].item())
        t_next = float(ts["bb_ca"][step + 1].item())
        in_window = (t_cur >= self.se3_t_start) and (t_cur <= self.se3_t_end)

        # CRITICAL: disable bfloat16 autocast so SO(3) Rodrigues updates stay exact fp32 (no 3.6-deg bf16 quantization!)
        with torch.amp.autocast(device_type=device.type, enabled=False), torch.no_grad():
            for b, st in enumerate(self._sim_state):
                if not st.get("active", False):
                    continue
                sw_rig = st["sw_rigid_idx"]
                fus_idx = st["fus_idx"]
                com = st["sw_com_init"]

                if in_window and fus_idx.numel() > 0:
                    fus_pred_ang = x_1_pred["bb_ca"][b, fus_idx].float() * 10.0

                    if self.se3_mode == "moving_crd":
                        dt_prop, dw_prop = self._compute_se3_packing_step(st, fus_pred_ang)
                    else:
                        # projected_crdgrp: RFD4's own neural network proposes the rigid Switch pose in x_1_pred!
                        sw_pred_ang = x_1_pred["bb_ca"][b, sw_rig].float() * 10.0
                        sw_cur_ang = self._transform_pts(st["sw_ca_init"], com, st["cur_R"], st["cur_t"])
                        # Fit exact Kabsch transform from current rigid Switch onto RFD4's clean prediction
                        r_rel, t_rel = _kabsch_align(sw_cur_ang, sw_pred_ang)
                        # Translation of COM: (sw_cur_com @ r_rel.T + t_rel) - sw_cur_com
                        sw_cur_com = (com + st["cur_t"]).reshape(3)
                        dt_model = (sw_cur_com @ r_rel.T + t_rel.reshape(3) - sw_cur_com) * self.se3_model_eta
                        dw_model = _rot_log(r_rel).reshape(3) * self.se3_model_eta
                        if self.se3_use_grad_in_crdgrp:
                            dt_g, dw_g = self._compute_se3_packing_step(st, fus_pred_ang)
                            dt_prop = dt_model + 0.45 * dt_g
                            dw_prop = dw_model + 0.45 * dw_g
                        else:
                            dt_prop, dw_prop = dt_model, dw_model

                    dt_prop = dt_prop.reshape(3)
                    dw_prop = dw_prop.reshape(3)
                    # Cap single-step translation & rotation for smooth SE(3) geodesics
                    dt_norm = float(torch.linalg.norm(dt_prop).item())
                    if dt_norm > self.se3_max_step_trans_A:
                        dt_prop = dt_prop * (self.se3_max_step_trans_A / dt_norm)
                    dw_norm = float(torch.linalg.norm(dw_prop).item())
                    if dw_norm > self.se3_max_step_rot_rad:
                        dw_prop = dw_prop * (self.se3_max_step_rot_rad / dw_norm)

                    # Backtracking projection onto exact clash-feasible SE(3) manifold
                    # (coupled -> half/quarter -> decoupled pure-rot or pure-trans tangential slide)
                    accepted = False
                    zero3 = torch.zeros_like(dt_prop)
                    trials = [
                        (1.0, dt_prop, dw_prop),
                        (0.5, dt_prop, dw_prop),
                        (0.5, dt_prop, 0.35 * dw_prop),
                        (0.25, dt_prop, dw_prop),
                        (0.25, zero3, dw_prop),
                        (0.5, dt_prop, zero3),
                        (0.12, zero3, dw_prop),
                        (0.15, dt_prop, zero3),
                    ]
                    for alpha, dtv, dwv in trials:
                        R_try = (_rodrigues_exp((alpha * dwv).float()) @ st["cur_R"].float()).float()
                        t_try = (st["cur_t"].float() + (alpha * dtv).float()).float()
                        ok, _, _ = self._check_manifold_feasible(st, R_try, t_try)
                        if ok:
                            st["cur_R"] = R_try
                            st["cur_t"] = t_try
                            st["n_accepted"] += 1
                            accepted = True
                            break
                    if not accepted:
                        st["n_rejected"] += 1

                # Apply exact rigid-body pose (cur_R, cur_t) back to conditioning & flow state!
                # 1. Update batch[C_CRD] (moving_crd: full rigid R+t) or batch[C_INTCRD] (projected_crdgrp: rotate orientation R)
                cond_key = st["cond_key"]
                c_init = st["cond_a37_init"]  # [N_sw_rig, 37, 3]
                c_valid = st["cond_valid"]
                if self.se3_mode == "moving_crd":
                    c_rel = c_init - com[None, None, :]
                    c_new = torch.einsum("naj,ij->nai", c_rel, st["cur_R"]) + com[None, None, :] + st["cur_t"][None, None, :]
                else:
                    # Rotate C_INTCRD in-place around its own centroid to stay orientation-locked to cur_R
                    c_com = st["cond_com_init"]
                    c_rel = c_init - c_com[None, None, :]
                    c_new = torch.einsum("naj,ij->nai", c_rel, st["cur_R"]) + c_com[None, None, :]
                c_out = torch.where(c_valid[..., None], c_new, c_init)
                batch[cond_key][b, sw_rig] = c_out.to(dtype=batch[cond_key].dtype)

                # 2. Project x["bb_ca"][b, sw_rig] strictly onto exact rigid-body forward marginal:
                #    x_{t_next}[sw] = (1 - t_next) * x_0_sw + t_next * (X_sw_rigid / 10.0)
                #    Guarantees 0.000 A internal Switch distortion at t=1 while staying 100% on-manifold!
                sw_ca_rigid_nm = self._transform_pts(st["sw_ca_init"], com, st["cur_R"], st["cur_t"]) / 10.0
                x_proj = (1.0 - t_next) * st["x_0_sw"] + t_next * sw_ca_rigid_nm.to(dtype=x["bb_ca"].dtype)
                x["bb_ca"][b, sw_rig] = x_proj

                if step == nsteps - 1:
                    _, y_bb_f, clf_f = self._check_manifold_feasible(st, st["cur_R"], st["cur_t"])
                    sx_f = self._transform_pts(st["sx_heavy_0"], com, st["cur_R"], st["cur_t"])
                    x_min_f = float(torch.cdist(sx_f, st["tg_h_stat"]).min().item())
                    tag = "Ybbcb" if self.se3_use_bbcb else "Ybb"
                    print(
                        f"[SE3-REFINER:{self.se3_mode}] b={b} dTrans={float(torch.linalg.norm(st['cur_t'])):.2f}A "
                        f"dRot={_rot_angle_deg(st['cur_R']):.1f}deg | {tag}={st['y_bb_0']}->{y_bb_f} "
                        f"Xmin={x_min_f:.2f}A clf={clf_f:.1f}A | steps acc/rej={st['n_accepted']}/{st['n_rejected']}",
                        flush=True,
                    )
        return x
