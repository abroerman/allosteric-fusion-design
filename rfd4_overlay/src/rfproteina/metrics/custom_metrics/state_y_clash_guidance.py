"""Differentiable metric guidance for facilitated-dissociation switch-binder fusions.

Supports BOTH coordinate-frame modes automatically (detected from C_CRDGRP):
  - Mode A (recommended in v3): (Binder + Target) pinned in global C_CRD (group 0),
    Switch (1..114) floating as rigid internal-coordinate group C_CRDGRP = 1.
  - Mode B (legacy v1/v2): Switch in C_CRDGRP = 1 (or 0), (Binder + Target) floating
    as C_CRDGRP = 2.

Key v3 upgrades:
  1. Exact 6-DOF SE(3) rigid-body gradient projection (coherent translation + infinitesimal
     rotation via the exact inertia tensor) onto whichever rigid domain is floating.
  2. Cross-sectional min-cut & normalized-cut conductance across every sequence split k
     in {Anchor(81..115) + Fusion + Binder}, directly eliminating two-lobed barbell hinges.
  3. Global 3D algebraic connectivity (Fiedler eigenvalue lambda_2 of the normalized
     contact-graph Laplacian) enforcing single-domain continuity with zero SS assumption.
  4. Gentle, non-restrictive direct Switch-face <-> Binder proximity and top-k bridging-core
     terms, plus symmetric binder-side burial so fusions cannot pack one-sidedly.

Coordinate convention:
    ``state["bb_ca"]`` in RFD4-Proteina is in **nanometers** (1 nm = 10 A). This metric
    converts ``bb_ca`` to Angstroms internally (``ca_ang = bb_ca.float() * 10.0``) under
    ``torch.amp.autocast(..., enabled=False)`` so SVD, eigvalsh, and distances run in fp32.

Sign convention:
    RFD4-Proteina guidance *maximizes* the weighted objective. All outputs are non-negative
    *losses* (costs), so configure them with **negative** schedule weights ``w``.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from rfproteina.conditions import C_CRDGRP
from rfproteina.metrics.metric import Metric


def _parse_pdb_coords(
    pdb_path: str | Path,
    bbcb_only: bool = False,
) -> tuple[dict[tuple[str, int], list[float]], dict[str, list[list[float]]]]:
    """Lightweight PDB parser returning CA coords per (chain, res_id) and heavy (or BB+CB) coords per chain."""
    ca_map: dict[tuple[str, int], list[float]] = {}
    heavy_by_chain: dict[str, list[list[float]]] = {}
    bbcb_by_chain: dict[str, list[list[float]]] = {}
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            atom_name = line[12:16].strip()
            element = line[76:78].strip() if len(line) >= 78 else ""
            if element == "H" or atom_name.startswith("H"):
                continue
            altloc = line[16]
            if altloc not in (" ", "A", "1"):
                continue
            chain = line[21].strip() or "_"
            res_id = int(line[22:26])
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            heavy_by_chain.setdefault(chain, []).append(xyz)
            if atom_name in ("N", "CA", "C", "O", "CB"):
                bbcb_by_chain.setdefault(chain, []).append(xyz)
            if atom_name == "CA":
                ca_map[(chain, res_id)] = xyz
    if bbcb_only:
        out_by_chain = {ch: (bbcb_by_chain.get(ch) or pts) for ch, pts in heavy_by_chain.items()}
        return ca_map, out_by_chain
    return ca_map, heavy_by_chain


def _kabsch_align(ref: Tensor, pred: Tensor) -> tuple[Tensor, Tensor]:
    """Compute rigid transform (R, t) mapping ref [A, 3] onto pred [A, 3] in strict fp32."""
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        ref = ref.float()
        pred = pred.float()
        ref_c = ref.mean(dim=0, keepdim=True)
        pred_c = pred.mean(dim=0, keepdim=True)
        p = ref - ref_c
        q = pred - pred_c
        h = p.T @ q
        u, _, vh = torch.linalg.svd(h)
        v = vh.T
        det = torch.linalg.det(v @ u.T)
        d = torch.ones(3, device=pred.device, dtype=pred.dtype)
        if det < 0:
            d[2] = -1.0
        r = v @ torch.diag(d) @ u.T
        t = pred_c - ref_c @ r.T
        return r, t


def _attach_se3_frame(
    mobile_pred: Tensor,
    query_pts_det: Tensor,
    rot_scale: float = 0.5,
    rigid_gain: float = 10.0,
) -> Tensor:
    """Attach exact 6-DOF rigid-body SE(3) gradients from ``query_pts_det`` onto ``mobile_pred``.

    Forward value equals ``query_pts_det`` identically. Backward maps net force and net torque
    on ``query_pts_det`` through the exact mass & inertia tensor of ``mobile_pred`` so every
    residue in the rigid domain receives a pure rigid-body translation + rotation update with
    zero internal deformation and zero SVD backward instability.
    """
    m0 = mobile_pred.detach()  # [N_m, 3]
    n_m = float(max(m0.shape[0], 1))
    c = m0.mean(dim=0)  # [3]
    dm = mobile_pred - m0  # [N_m, 3], zero forward

    # Rigid translation (summed so per-atom grad equals F_net without 1/N_m dilution)
    d_t = dm.mean(dim=0) * rigid_gain  # [3]

    # Exact linearized SO(3) angular displacement via rigid inertia tensor I = sum(|r|^2 E - r r^T)
    r_m = m0 - c.unsqueeze(0)  # [N_m, 3]
    r_sq = (r_m * r_m).sum(dim=-1).sum()  # scalar
    eye3 = torch.eye(3, device=m0.device, dtype=m0.dtype)
    inertia = r_sq * eye3 - (r_m.T @ r_m) + (1e-1 * n_m) * eye3  # [3, 3] SPD
    ang_mom = torch.linalg.cross(r_m, dm, dim=-1).sum(dim=0)  # [3]
    # Multiply by n_m so rotational atom displacement is O(1) * F_net matching d_t
    d_omega = torch.linalg.solve(inertia, ang_mom) * (rot_scale * rigid_gain)  # [3]

    r_q = query_pts_det - c.unsqueeze(0)  # [M, 3]
    rot_disp = torch.linalg.cross(d_omega.unsqueeze(0).expand_as(r_q), r_q, dim=-1)
    return query_pts_det + d_t.unsqueeze(0) + rot_disp


class StateYClashGuidanceMetric(Metric):
    """Differentiable State-Y clash, cleft-clearance, and continuous-core fusion guidance."""

    differentiable = True

    def __init__(
        self,
        switch_x_pdb: str,
        switch_y_pdb: str,
        switch_chain: str = "A",
        effector_chain: str | None = "B",
        anchor_res_ids: list[int] | None = None,
        moving_res_range: tuple[int, int] = (1, 80),
        clash_res_ids: list[int] | None = None,
        min_dist_from_x_ang: float = 4.0,
        mutable_face_res_ids: list[int] | None = None,
        n_switch_residues: int = 115,
        # State-Y clash & cleft parameters
        d_clash: float = 6.0,
        tau_clash: float = 1.5,
        overlap_min: float = 10.0,
        overlap_max: float = 25.0,
        attract_k: int = 5,
        attract_tau: float = 2.0,
        attract_cutoff: float = 3.0,
        d_cleft: float = 5.5,
        d_fusion_face: float = 8.5,
        couple_binder_com: bool = True,
        se3_rot_scale: float = 0.5,
        se3_rigid_gain: float = 10.0,
        # Legacy v1/v2 rigid-fusion parameters
        d_pack: float = 10.0,
        tau_pack: float = 1.5,
        target_sw_face_nb: float = 8.0,
        target_fus_nb: float = 11.0,
        min_fus_nb: float = 7.0,
        target_dual_contacts: float = 60.0,
        max_junction_rg: float = 17.5,
        max_face_binder_dist: float = 24.0,
        # v3 continuous-core parameters (calibrated against AS117)
        target_mincut: float = 155.0,
        target_normcut: float = 0.14,
        mincut_tau: float = 12.0,
        target_fiedler: float = 0.14,
        d_bridge: float = 12.0,
        bridge_top_k: int = 8,
        target_bridge_topk: float = 60.0,
        direct_sw_bn_max_dist: float = 11.0,
        direct_sw_bn_min_dist: float = 5.5,
        direct_sw_bn_k: int = 5,
        bn_non_if_cutoff: float = 6.5,
        bn_patch_top_k: int = 8,
        target_bn_patch_nb: float = 7.5,
        # v4 monomer-host target steric exclusion parameters (BB+CB by default so distal sidechains can relax)
        binder_target_pdbs: list[str] | None = None,
        d_target_clear: float = 4.6,
        use_target_bbcb: bool = True,
        penalize_effector_clash: bool = True,
    ):
        super().__init__()
        if anchor_res_ids is None:
            anchor_res_ids = list(range(81, 116))
        if mutable_face_res_ids is None:
            mutable_face_res_ids = [82, 86, 89, 93, 101, 102, 105, 106, 109, 112, 113]

        self.anchor_res_ids = [int(r) for r in anchor_res_ids]
        self.mutable_face_res_ids = [int(r) for r in mutable_face_res_ids]
        self.n_switch_residues = int(n_switch_residues)
        self.d_clash = float(d_clash)
        self.tau_clash = float(tau_clash)
        self.overlap_min = float(overlap_min)
        self.overlap_max = float(overlap_max)
        self.attract_k = int(attract_k)
        self.attract_tau = float(attract_tau)
        self.attract_cutoff = float(attract_cutoff)
        self.d_cleft = float(d_cleft)
        self.d_fusion_face = float(d_fusion_face)
        self.couple_binder_com = bool(couple_binder_com)
        self.se3_rot_scale = float(se3_rot_scale)
        self.se3_rigid_gain = float(se3_rigid_gain)

        self.d_pack = float(d_pack)
        self.tau_pack = float(tau_pack)
        self.target_sw_face_nb = float(target_sw_face_nb)
        self.target_fus_nb = float(target_fus_nb)
        self.min_fus_nb = float(min_fus_nb)
        self.target_dual_contacts = float(target_dual_contacts)
        self.max_junction_rg = float(max_junction_rg)
        self.max_face_binder_dist = float(max_face_binder_dist)

        self.target_mincut = float(target_mincut)
        self.target_normcut = float(target_normcut)
        self.mincut_tau = float(mincut_tau)
        self.target_fiedler = float(target_fiedler)
        self.d_bridge = float(d_bridge)
        self.bridge_top_k = int(bridge_top_k)
        self.target_bridge_topk = float(target_bridge_topk)
        self.direct_sw_bn_max_dist = float(direct_sw_bn_max_dist)
        self.direct_sw_bn_min_dist = float(direct_sw_bn_min_dist)
        self.direct_sw_bn_k = int(direct_sw_bn_k)
        self.bn_non_if_cutoff = float(bn_non_if_cutoff)
        self.bn_patch_top_k = int(bn_patch_top_k)
        self.target_bn_patch_nb = float(target_bn_patch_nb)

        x_ca, x_heavy_by_chain = _parse_pdb_coords(switch_x_pdb)
        y_ca, _ = _parse_pdb_coords(switch_y_pdb)

        x_switch_res_sorted = sorted(r for (c, r) in x_ca if c == switch_chain)
        if len(x_switch_res_sorted) != self.n_switch_residues:
            raise ValueError(
                f"Expected {self.n_switch_residues} residues in switch_x chain {switch_chain}, "
                f"found {len(x_switch_res_sorted)}."
            )
        res_to_0idx = {r: idx for idx, r in enumerate(x_switch_res_sorted)}
        self.anchor_0idx = [res_to_0idx[r] for r in self.anchor_res_ids]
        self.face_0idx = [res_to_0idx[r] for r in self.mutable_face_res_ids if r in res_to_0idx]

        self.penalize_effector_clash = bool(penalize_effector_clash)
        anchor_x = torch.tensor([x_ca[(switch_chain, r)] for r in self.anchor_res_ids], dtype=torch.float32)
        anchor_y = torch.tensor([y_ca[(switch_chain, r)] for r in self.anchor_res_ids], dtype=torch.float32)
        r_yx, t_yx = _kabsch_align(anchor_y, anchor_x)

        x_all_heavy = [xyz for pts in x_heavy_by_chain.values() for xyz in pts]
        if clash_res_ids is not None:
            selected_y_res = [int(r) for r in clash_res_ids]
            y_pts = torch.tensor([y_ca[(switch_chain, r)] for r in selected_y_res], dtype=torch.float32)
            y_pts_in_x = y_pts @ r_yx.T + t_yx
        else:
            lo, hi = int(moving_res_range[0]), int(moving_res_range[1])
            cand_res = sorted(r for (c, r) in y_ca if c == switch_chain and lo <= r <= hi)
            if cand_res:
                cand_pts = torch.tensor([y_ca[(switch_chain, r)] for r in cand_res], dtype=torch.float32)
                cand_pts_in_x = cand_pts @ r_yx.T + t_yx
                x_heavy_t = torch.tensor(x_all_heavy, dtype=torch.float32)
                min_dists = torch.cdist(cand_pts_in_x, x_heavy_t).min(dim=1).values
                keep = min_dists > float(min_dist_from_x_ang)
            else:
                cand_pts_in_x = torch.empty((0, 3), dtype=torch.float32)
                keep = torch.zeros((0,), dtype=torch.bool)
            if keep.any():
                y_pts_in_x = cand_pts_in_x[keep]
                selected_y_res = [r for r, k in zip(cand_res, keep.tolist()) if k]
            elif not self.penalize_effector_clash and effector_chain is not None:
                y_pts_in_x = cand_pts_in_x.new_empty((0, 3))
                selected_y_res = []
            else:
                raise ValueError(
                    f"No State Y moving residues found with CA > {min_dist_from_x_ang} A from State X."
                )

        self.selected_clash_res_ids = selected_y_res
        self.anchor_ref_ca: Tensor = anchor_x
        self.state_y_clash_ca: Tensor = y_pts_in_x

        self.cleft_excl_ca: Tensor | None = None
        if effector_chain is not None:
            eff_res = sorted(r for (c, r) in y_ca if c == effector_chain)
            if eff_res:
                eff_pts = torch.tensor([y_ca[(effector_chain, r)] for r in eff_res], dtype=torch.float32)
                self.cleft_excl_ca = eff_pts @ r_yx.T + t_yx
        if not self.penalize_effector_clash and self.cleft_excl_ca is not None and self.cleft_excl_ca.numel() > 0:
            self.state_y_clash_ca = (
                torch.cat([self.state_y_clash_ca, self.cleft_excl_ca], dim=0)
                if self.state_y_clash_ca.numel() > 0
                else self.cleft_excl_ca
            )
        if self.state_y_clash_ca.numel() == 0:
            raise ValueError("No State-Y clash coordinates found (neither moving switch residues nor effector).")

        self.d_target_clear = float(d_target_clear)
        self.use_target_bbcb = bool(use_target_bbcb)
        self.bt_templates: list[tuple[Tensor, Tensor, Tensor]] = []
        if binder_target_pdbs:
            for bt_pdb in binder_target_pdbs:
                bt_ca, bt_rep = _parse_pdb_coords(bt_pdb, bbcb_only=self.use_target_bbcb)
                bn_res = sorted(r for (c, r) in bt_ca if c == "A")
                tg_res = sorted(r for (c, r) in bt_ca if c == "B")
                tg_h_pts = bt_rep.get("B", [])
                if bn_res and tg_res and tg_h_pts:
                    bn_ca_t = torch.tensor([bt_ca[("A", r)] for r in bn_res], dtype=torch.float32)
                    tg_ca_t = torch.tensor([bt_ca[("B", r)] for r in tg_res], dtype=torch.float32)
                    tg_heavy_t = torch.tensor(tg_h_pts, dtype=torch.float32)
                    self.bt_templates.append((bn_ca_t, tg_ca_t, tg_heavy_t))

    @cached_property
    def kwargs_to_compute_args(self) -> dict[str, tuple[str, ...]]:
        return {
            "bb_ca": ("state", "bb_ca"),
            "batch": ("extra_info", "batch"),
        }

    def compute(
        self,
        bb_ca: Float[Tensor, "b n 3"],
        batch: Any,
    ) -> dict[str, Tensor]:
        device = bb_ca.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            return self._compute_fp32(bb_ca, batch)

    def _compute_fp32(self, bb_ca: Float[Tensor, "b n 3"], batch: Any) -> dict[str, Tensor]:
        device = bb_ca.device
        ca_ang = bb_ca.float() * 10.0  # nm -> Angstrom

        padding_mask = batch["padding_mask"].to(device=device, dtype=torch.bool)
        is_context = batch["is_in_context_conditioning"].to(device=device, dtype=torch.bool)
        chain_iid = batch["chain_iid"].to(device=device)
        crdgrp_all = batch[C_CRDGRP.full_name].to(device=device)
        tok_crdgrp = crdgrp_all.max(dim=-1).values

        anchor_ref = self.anchor_ref_ca.to(device=device)
        y_clash_ref = self.state_y_clash_ca.to(device=device)
        cleft_ref = self.cleft_excl_ca.to(device=device) if self.cleft_excl_ca is not None else None

        anchor_0idx_t = torch.tensor(self.anchor_0idx, device=device, dtype=torch.long)
        face_0idx_t = torch.tensor(self.face_0idx, device=device, dtype=torch.long)

        zero = (ca_ang * 0.0).sum()
        total_attract = zero
        total_overlap = zero
        total_cleft = zero
        total_fusion_attach = zero
        total_sw_face_burial = zero
        total_fusion_burial = zero
        total_dual_interface = zero
        total_junction_compact = zero
        # v3 terms
        total_direct_sw_bn = zero
        total_mincut = zero
        total_fiedler = zero
        total_bridge_core = zero
        total_bn_patch_burial = zero
        total_target_repel = zero

        bsz = ca_ang.shape[0]
        for b in range(bsz):
            valid_idx = torch.nonzero(padding_mask[b] & ~is_context[b], as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                continue

            valid_cids = chain_iid[b, valid_idx]
            seen: list[int] = []
            for cid in valid_cids.tolist():
                if cid not in seen:
                    seen.append(cid)
            if len(seen) < 1:
                continue

            monomer_host_mode = len(seen) == 1
            host_cid = seen[0]
            host_idx = valid_idx[valid_cids == host_cid]
            if host_idx.numel() < self.n_switch_residues:
                continue

            switch_idx = host_idx[: self.n_switch_residues]
            anchor_idx = switch_idx[anchor_0idx_t]
            face_idx = switch_idx[face_0idx_t]
            rest_host_idx = host_idx[self.n_switch_residues :]
            target_heavy_eff: Tensor | None = None
            target_eff_override: Tensor | None = None

            if monomer_host_mode:
                rest_grps = tok_crdgrp[b, rest_host_idx]
                pinned_mask = rest_grps == 0
                if not pinned_mask.any():
                    continue
                first_pinned = int(torch.nonzero(pinned_mask, as_tuple=False)[0, 0].item())
                bn_pinned_idx = rest_host_idx[pinned_mask]
                bn_pinned_det = ca_ang[b, bn_pinned_idx].detach()
                n_pin = int(bn_pinned_det.shape[0])

                best_match = None
                best_rmsd = 1e9
                for bn_ca_t, tg_ca_t, tg_h_t in self.bt_templates:
                    for offset in (0, 1):
                        if bn_ca_t.shape[0] - offset == n_pin and n_pin >= 10:
                            ref_slice = bn_ca_t[offset:].to(device=device)
                            r_bt, t_bt = _kabsch_align(ref_slice, bn_pinned_det)
                            al = ref_slice @ r_bt.T + t_bt
                            rmsd = float(torch.sqrt(((al - bn_pinned_det) ** 2).sum(dim=-1).mean() + 1e-8).item())
                            if rmsd < best_rmsd:
                                best_rmsd = rmsd
                                best_match = (offset, r_bt, t_bt, tg_ca_t, tg_h_t)

                if best_match is not None and best_rmsd < 1.5:
                    offset, r_bt, t_bt, tg_ca_t, tg_h_t = best_match
                    target_eff_override = tg_ca_t.to(device=device) @ r_bt.T + t_bt
                    target_heavy_eff = tg_h_t.to(device=device) @ r_bt.T + t_bt
                    first_bn = max(0, first_pinned - offset)
                else:
                    first_bn = first_pinned

                binder_idx = rest_host_idx[first_bn:]
                fusion_idx = rest_host_idx[:first_bn]
                target_idx = rest_host_idx.new_empty((0,))
                bt_grp = 0
                sw_grps = tok_crdgrp[b, switch_idx]
                sw_mobile_idx = switch_idx[sw_grps > 0]
                switch_is_floating = False
                both_pinned = True
            else:
                target_cid = seen[1]
                target_idx = valid_idx[valid_cids == target_cid]
                if target_idx.numel() == 0:
                    continue

                # Robustly identify Binder vs Fusion regardless of whether BT is pinned (group 0) or floating (>0).
                target_grps = tok_crdgrp[b, target_idx]
                nonneg_tgrps = target_grps[target_grps >= 0]
                if nonneg_tgrps.numel() > 0:
                    bt_grp = int(nonneg_tgrps[0].item())
                    rest_grps = tok_crdgrp[b, rest_host_idx]
                    binder_mask = rest_grps == bt_grp
                    if binder_mask.any():
                        first_bn = int(torch.nonzero(binder_mask, as_tuple=False)[0, 0].item())
                        binder_idx = rest_host_idx[first_bn:]
                        fusion_idx = rest_host_idx[:first_bn]
                    else:
                        binder_idx = rest_host_idx.new_empty((0,))
                        fusion_idx = rest_host_idx
                else:
                    bt_grp = -1
                    binder_idx = rest_host_idx.new_empty((0,))
                    fusion_idx = rest_host_idx

                # Detect which rigid domain is floating (Switch floating, BT floating, or BOTH pinned in C_CRD=0).
                sw_grps = tok_crdgrp[b, switch_idx]
                sw_mobile_idx = switch_idx[sw_grps > 0]
                switch_is_floating = (bt_grp == 0) and (sw_mobile_idx.numel() > 0)
                both_pinned = (bt_grp == 0) and (sw_mobile_idx.numel() == 0)

            anchor_pred_det = ca_ang[b, anchor_idx].detach()
            if not torch.isfinite(anchor_pred_det).all() or anchor_pred_det.std() < 1e-3:
                continue

            r_mat, t_vec = _kabsch_align(anchor_ref, anchor_pred_det)
            y_aligned_det = y_clash_ref @ r_mat.T + t_vec  # [M, 3]
            cleft_aligned_det = (
                cleft_ref @ r_mat.T + t_vec if (cleft_ref is not None and cleft_ref.numel() > 0) else None
            )

            # Build SE(3)-coupled representations of Switch-frame and BT-frame points.
            if switch_is_floating:
                # Binder + Target are pinned in C_CRD (group 0): detach them so guidance never pulls fixed C_CRD.
                sw_mobile_pred = ca_ang[b, sw_mobile_idx]
                y_eff = _attach_se3_frame(sw_mobile_pred, y_aligned_det, rot_scale=self.se3_rot_scale, rigid_gain=self.se3_rigid_gain)
                anchor_eff = _attach_se3_frame(sw_mobile_pred, anchor_pred_det, rot_scale=self.se3_rot_scale, rigid_gain=self.se3_rigid_gain)
                face_eff = _attach_se3_frame(
                    sw_mobile_pred, ca_ang[b, face_idx].detach(), rot_scale=self.se3_rot_scale
                )
                switch_eff = _attach_se3_frame(
                    sw_mobile_pred, ca_ang[b, switch_idx].detach(), rot_scale=self.se3_rot_scale
                )
                cleft_eff = (
                    _attach_se3_frame(sw_mobile_pred, cleft_aligned_det, rot_scale=self.se3_rot_scale, rigid_gain=self.se3_rigid_gain)
                    if cleft_aligned_det is not None
                    else None
                )
                target_eff = ca_ang[b, target_idx].detach()
                binder_eff = ca_ang[b, binder_idx].detach() if binder_idx.numel() > 0 else ca_ang[b, binder_idx]
            elif both_pinned:
                # Both Switch and (Binder + Target) are pinned in global C_CRD (Stage-2 fixed-dock fusion-only guidance).
                y_eff = y_aligned_det
                anchor_eff = anchor_pred_det
                face_eff = ca_ang[b, face_idx].detach()
                switch_eff = ca_ang[b, switch_idx].detach()
                cleft_eff = cleft_aligned_det
                if target_eff_override is not None:
                    target_eff = target_eff_override
                elif target_idx.numel() > 0:
                    target_eff = ca_ang[b, target_idx].detach()
                else:
                    target_eff = ca_ang[b, :0].detach()
                binder_eff = ca_ang[b, binder_idx].detach() if binder_idx.numel() > 0 else ca_ang[b, binder_idx]
            else:
                # Switch is fixed/detached; Binder + Target float as C_CRDGRP > 0.
                y_eff = y_aligned_det
                anchor_eff = anchor_pred_det
                face_eff = ca_ang[b, face_idx].detach()
                switch_eff = ca_ang[b, switch_idx].detach()
                cleft_eff = cleft_aligned_det
                if self.couple_binder_com and binder_idx.numel() > 0:
                    bt_idx = torch.cat([binder_idx, target_idx], dim=0)
                    bt_pred = ca_ang[b, bt_idx]
                    target_eff = _attach_se3_frame(
                        bt_pred, ca_ang[b, target_idx].detach(), rot_scale=self.se3_rot_scale
                    )
                    binder_eff = _attach_se3_frame(
                        bt_pred, ca_ang[b, binder_idx].detach(), rot_scale=self.se3_rot_scale
                    )
                else:
                    target_eff = ca_ang[b, target_idx]
                    binder_eff = ca_ang[b, binder_idx]

            fusion_pred = ca_ang[b, fusion_idx]  # [F, 3], always grad-enabled

            # === 1 & 2. State-Y clash attraction & overlap dead-zone ===
            if target_eff.numel() > 0:
                dists_tm = torch.cdist(target_eff, y_eff)  # [T, M]
                softmin_per_y = -self.attract_tau * torch.logsumexp(-dists_tm / self.attract_tau, dim=0)
                k_eff = min(self.attract_k, softmin_per_y.numel())
                closest_k = torch.topk(softmin_per_y, k=k_eff, largest=False).values
                total_attract = total_attract + F.softplus(closest_k - self.attract_cutoff, beta=1.0).mean()

                overlap_b = torch.sigmoid((self.d_clash - dists_tm) / self.tau_clash).sum()
                norm_err = (F.relu(self.overlap_min - overlap_b) + F.relu(overlap_b - self.overlap_max)) / max(
                    self.overlap_min, 1.0
                )
                total_overlap = total_overlap + F.smooth_l1_loss(norm_err, torch.zeros_like(norm_err), beta=0.25)

            # === 3. Effector-cleft clearance (always protects Fusion+Binder; includes Target iff penalize_effector_clash) ===
            if cleft_eff is not None:
                cleft_pts = (
                    torch.cat([fusion_pred, binder_eff, target_eff], dim=0)
                    if self.penalize_effector_clash
                    else torch.cat([fusion_pred, binder_eff], dim=0)
                )
                if cleft_pts.numel() > 0:
                    d_cleft_mat = torch.cdist(cleft_pts, cleft_eff)
                    total_cleft = total_cleft + F.relu(self.d_cleft - d_cleft_mat).pow(2).sum() / 10.0

            # === 4. Legacy simple fusion attachment ===
            if fusion_idx.numel() > 0 and face_idx.numel() > 0:
                d_ff = torch.cdist(fusion_pred, face_eff)
                softmin_fus = -2.0 * torch.logsumexp(-d_ff / 2.0, dim=1)
                total_fusion_attach = total_fusion_attach + F.relu(softmin_fus - self.d_fusion_face).mean()

            # === 5. Switch mutable face burial (82-113 buried by Fusion + Binder) ===
            if (fusion_idx.numel() > 0 or binder_idx.numel() > 0) and face_idx.numel() > 0:
                partner_pred = torch.cat([fusion_pred, binder_eff], dim=0)
                d_fp = torch.cdist(face_eff, partner_pred)  # [11, F+B]
                nb_face = torch.sigmoid((self.d_pack - d_fp) / self.tau_pack).sum(dim=1)  # [11]
                nb_def = F.relu(self.target_sw_face_nb - nb_face) / max(self.target_sw_face_nb, 1.0)
                softmin_face_dist = -2.0 * torch.logsumexp(-d_fp / 2.0, dim=1)
                lr_face = F.relu(softmin_face_dist - 8.5).mean() / 10.0
                total_sw_face_burial = total_sw_face_burial + nb_def.mean() + lr_face

            # === 6. Legacy fusion burial ===
            if fusion_idx.numel() > 0:
                host_eff = torch.cat([switch_eff, fusion_pred, binder_eff], dim=0)
                d_fh = torch.cdist(fusion_pred, host_eff)
                n_host = host_eff.shape[0]
                fus_pos = torch.arange(
                    self.n_switch_residues,
                    self.n_switch_residues + fusion_idx.numel(),
                    device=device,
                )
                host_pos = torch.arange(n_host, device=device)
                non_local = (fus_pos[:, None] - host_pos[None, :]).abs() > 3
                nb_fus = (torch.sigmoid((self.d_pack - d_fh) / self.tau_pack) * non_local.float()).sum(dim=1)
                mean_def = F.relu(self.target_fus_nb - nb_fus).mean() / max(self.target_fus_nb, 1.0)
                k_neck = max(1, fusion_idx.numel() // 4)
                worst_neck = torch.topk(nb_fus, k=k_neck, largest=False).values
                neck_def = F.relu(self.min_fus_nb - worst_neck).mean() / max(self.min_fus_nb, 1.0)
                total_fusion_burial = total_fusion_burial + mean_def + neck_def

            # === 7. Legacy dual interface ===
            if fusion_idx.numel() > 0 and binder_idx.numel() > 0:
                d_f_anc = torch.cdist(fusion_pred, anchor_eff)
                d_f_bn = torch.cdist(fusion_pred, binder_eff)
                c_f_anc = torch.sigmoid((self.d_pack - d_f_anc) / self.tau_pack).sum()
                c_f_bn = torch.sigmoid((self.d_pack - d_f_bn) / self.tau_pack).sum()
                dual_def = (
                    F.relu(self.target_dual_contacts - c_f_anc)
                    + F.relu(self.target_dual_contacts - c_f_bn)
                ) / max(self.target_dual_contacts, 1.0)
                total_dual_interface = total_dual_interface + dual_def

            # === 8. Junction compactness ===
            if fusion_idx.numel() > 0 and binder_idx.numel() > 0 and face_idx.numel() > 0:
                face_com = face_eff.mean(dim=0)
                binder_com = binder_eff.mean(dim=0)
                dist_fb = torch.linalg.norm(binder_com - face_com)
                prox_loss = F.relu(dist_fb - self.max_face_binder_dist) / 10.0

                junc_pts = torch.cat([anchor_eff, fusion_pred, binder_eff], dim=0)
                junc_com = junc_pts.mean(dim=0, keepdim=True)
                rg_junc = torch.sqrt(((junc_pts - junc_com) ** 2).sum(dim=-1).mean() + 1e-6)
                rg_loss = F.relu(rg_junc - self.max_junction_rg) / 5.0
                total_junction_compact = total_junction_compact + prox_loss + rg_loss

            # === v3 Losses ===
            if fusion_idx.numel() > 0 and binder_idx.numel() > 0:
                # Auto-identify non-interface binder residues (CA > bn_non_if_cutoff from Target)
                if target_eff.numel() > 0:
                    d_bn_tg = torch.cdist(binder_eff.detach(), target_eff.detach()).min(dim=1).values
                    non_if_mask = d_bn_tg > self.bn_non_if_cutoff
                    bn_non_if = binder_eff[non_if_mask] if non_if_mask.sum() >= 5 else binder_eff
                else:
                    bn_non_if = binder_eff

                # === 9 (B2). Gentle non-restrictive Switch-face <-> Binder proximity ===
                if face_idx.numel() > 0 and bn_non_if.shape[0] > 0:
                    d_fb_mat = torch.cdist(face_eff, bn_non_if)  # [11, B_non_if]
                    k_dir = min(self.direct_sw_bn_k, d_fb_mat.numel())
                    closest_fb = torch.topk(d_fb_mat.reshape(-1), k=k_dir, largest=False).values
                    # Saturates to 0 once Switch-face & Binder are <= direct_sw_bn_max_dist (11 A)
                    prox_pull = F.relu(closest_fb.mean() - self.direct_sw_bn_max_dist) / 10.0
                    # Soft steric floor to prevent Switch crashing into Binder
                    d_sw_bn_all = torch.cdist(switch_eff, binder_eff)
                    steric_floor = F.relu(self.direct_sw_bn_min_dist - d_sw_bn_all).pow(2).sum() / 20.0
                    total_direct_sw_bn = total_direct_sw_bn + prox_pull + steric_floor

                # === 10 (B3a) & 11 (B3b). Cross-sectional Min-Cut + Normalized Laplacian Fiedler ===
                sub_pts = torch.cat([anchor_eff, fusion_pred, binder_eff], dim=0)  # [M, 3]
                n_anc = anchor_eff.shape[0]
                n_fus = fusion_pred.shape[0]
                m_sub = sub_pts.shape[0]
                d_sub = torch.cdist(sub_pts, sub_pts)  # [M, M]
                idx_m = torch.arange(m_sub, device=device)
                sep_m = (idx_m[:, None] - idx_m[None, :]).abs()
                w_nonlocal = torch.sigmoid((self.d_pack - d_sub) / self.tau_pack) * (sep_m >= 4).float()

                # Vectorized exact sequence cuts C(k) for k = n_anc .. n_anc + n_fus
                # Using 2D prefix sums over upper triangle w_upper[i, j] (i < j)
                w_upper = torch.triu(w_nonlocal, diagonal=4)  # [M, M]
                # For cut k: sum_{i < k, j >= k} w_upper[i, j]
                # Let row_prefix[k, j] = sum_{i < k} w_upper[i, j]
                cs_rows = torch.cumsum(w_upper, dim=0)  # [M, M], cs_rows[k-1, j] = sum_{i<=k-1} w_upper[i, j]
                # Suffix sum along j: suf[r, k] = sum_{j >= k} cs_rows[r, j]
                suf_cols = torch.flip(torch.cumsum(torch.flip(cs_rows, dims=[1]), dim=1), dims=[1])
                ks = torch.arange(n_anc, n_anc + n_fus + 1, device=device)  # [F+1]
                cuts = suf_cols[ks - 1, ks]  # [F+1] exact cross-sectional soft contacts for every k!

                # Normalized cut conductance: cut(k) / min(vol_L(k), vol_R(k))
                deg_nl = w_nonlocal.sum(dim=1) + 0.5  # [M]
                vol_prefix = torch.cumsum(deg_nl, dim=0)
                total_vol = vol_prefix[-1]
                vol_l = vol_prefix[ks - 1]
                vol_r = total_vol - vol_l
                norm_cuts = cuts / torch.minimum(vol_l, vol_r).clamp_min(1.0)

                # Length-invariant soft-minimum over all cut positions k
                n_cuts = float(cuts.numel())
                tau_c = self.mincut_tau
                soft_min_cut = -tau_c * (torch.logsumexp(-cuts / tau_c, dim=0) - torch.log(cuts.new_tensor(n_cuts)))
                tau_nc = 0.02
                soft_min_nc = -tau_nc * (
                    torch.logsumexp(-norm_cuts / tau_nc, dim=0) - torch.log(cuts.new_tensor(n_cuts))
                )
                cut_def = F.relu(self.target_mincut - soft_min_cut) / max(self.target_mincut, 1.0)
                nc_def = F.relu(self.target_normcut - soft_min_nc) / max(self.target_normcut, 0.01)
                total_mincut = total_mincut + cut_def + nc_def

                # Fiedler eigenvalue lambda_2 of normalized Laplacian L_sym = I - D^{-1/2} A D^{-1/2}
                adj = w_nonlocal + 0.25 * (sep_m == 1).float()
                deg_a = adj.sum(dim=1).clamp_min(1e-3)
                inv_sqrt_d = deg_a.rsqrt()
                eye_m = torch.eye(m_sub, device=device, dtype=sub_pts.dtype)
                # Tiny deterministic diagonal break prevents degenerate eigenvalue NaN in backward
                jitter = torch.diag(torch.linspace(0.0, 1e-4, m_sub, device=device, dtype=sub_pts.dtype))
                l_sym = eye_m - (inv_sqrt_d[:, None] * adj * inv_sqrt_d[None, :]) + jitter
                l_sym = 0.5 * (l_sym + l_sym.T)
                evals = torch.linalg.eigvalsh(l_sym)
                lambda2 = evals[1]
                total_fiedler = total_fiedler + F.relu(self.target_fiedler - lambda2) / max(
                    self.target_fiedler, 0.01
                )

                # === 12 (B4). Gentle Bridging-Core soft-AND (top-k fusion residues touching BOTH) ===
                d_f_anc_b = torch.cdist(fusion_pred, anchor_eff)  # [F, 35]
                d_f_bn_b = torch.cdist(fusion_pred, binder_eff)   # [F, B]
                # Mask out |i-j| < 4 at the two splice junctions
                fus_i = torch.arange(n_anc, n_anc + n_fus, device=device)
                anc_j = torch.arange(0, n_anc, device=device)
                bn_j = torch.arange(n_anc + n_fus, m_sub, device=device)
                c_i_anc = (
                    torch.sigmoid((self.d_bridge - d_f_anc_b) / self.tau_pack)
                    * ((fus_i[:, None] - anc_j[None, :]).abs() >= 4).float()
                ).sum(dim=1)
                c_i_bn = (
                    torch.sigmoid((self.d_bridge - d_f_bn_b) / self.tau_pack)
                    * ((fus_i[:, None] - bn_j[None, :]).abs() >= 4).float()
                ).sum(dim=1)
                b_score = torch.sqrt(c_i_anc * c_i_bn + 1e-4) - 1e-2  # [F]
                k_br = min(self.bridge_top_k, b_score.numel())
                top_br = torch.topk(b_score, k=k_br, largest=True).values.sum()
                total_bridge_core = total_bridge_core + F.relu(self.target_bridge_topk - top_br) / max(
                    self.target_bridge_topk, 1.0
                )

                # === 13. Symmetric Binder-side burial (top-k non-interface binder residues buried by Fus+Sw) ===
                sw_fus_pts = torch.cat([switch_eff, fusion_pred], dim=0)
                d_bp = torch.cdist(bn_non_if, sw_fus_pts)  # [B_non_if, 115+F]
                nb_bn = torch.sigmoid((self.d_pack - d_bp) / self.tau_pack).sum(dim=1)
                k_bp = min(self.bn_patch_top_k, nb_bn.numel())
                top_bn_nb = torch.topk(nb_bn, k=k_bp, largest=True).values
                bn_def = F.relu(self.target_bn_patch_nb - top_bn_nb).mean() / max(self.target_bn_patch_nb, 1.0)
                total_bn_patch_burial = total_bn_patch_burial + bn_def

            # === 14 (v4). Differentiable Target State-X steric repulsion (for monomer-host mode) ===
            if fusion_idx.numel() > 0:
                tg_rep_pts = target_heavy_eff if target_heavy_eff is not None else (
                    target_eff.detach() if target_eff.numel() > 0 else None
                )
                if tg_rep_pts is not None and tg_rep_pts.numel() > 0:
                    d_ftg = torch.cdist(fusion_pred, tg_rep_pts)  # [F, T_heavy]
                    total_target_repel = total_target_repel + F.relu(self.d_target_clear - d_ftg).pow(2).sum() / 10.0

        return {
            "attract_loss": total_attract,
            "overlap_loss": total_overlap,
            "cleft_loss": total_cleft,
            "fusion_attach_loss": total_fusion_attach,
            "sw_face_burial_loss": total_sw_face_burial,
            "fusion_burial_loss": total_fusion_burial,
            "dual_interface_loss": total_dual_interface,
            "junction_compact_loss": total_junction_compact,
            # v3 terms
            "direct_sw_bn_loss": total_direct_sw_bn,
            "mincut_loss": total_mincut,
            "fiedler_loss": total_fiedler,
            "bridge_core_loss": total_bridge_core,
            "bn_patch_burial_loss": total_bn_patch_burial,
            "target_x_repulsion_loss": total_target_repel,
        }
