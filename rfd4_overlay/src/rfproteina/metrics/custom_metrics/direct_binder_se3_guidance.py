"""Target-agnostic Direct SE(3)-Manifold Guidance for De Novo Switch-Fused Binders (Pipeline v5).

Extends Pipeline v4's fp32 SE(3) rigid-body co-refinement from fixed-binder monomer-host fusion
to direct multi-chain de novo binder generation extending from the C-terminus of a conformational
switch (e.g., AS0/AS1 res 1..N_sw + de novo B_new res N_sw+1..end) in the presence of ANY target
(single-chain or multi-chain protein, PTM-modified peptide/protein, or protein+ligand complex):

  - Stationary frame: Rigid target core pinned in global C_CRD (C_CRDGRP = 0). Optional flexible
    target regions (e.g., disordered loops/tails/phosphopeptides) remain FREE (C_CRD = False) and
    are automatically excluded from rigid Kabsch alignment and State-Y clash checks.
  - Rigidly co-refined Switch: Switch (1..N_sw-1 bb) pinned in C_CRD (0.000 A internal distortion)
    and rigidly translated + rotated in strict fp32 se(3) during t in [se3_t_start, se3_t_end]
    along the exact clash-preserving manifold:
      * State-Y BB+CB clash strictly against the target clash core (Y_BBCB >= y_bb_floor)
      * State-X BB+CB clearance against the full rigid target (X_min >= x_tg_floor, X25 <= cap)
      * Effector clearance >= se3_cleft_min_A (against rigid target when penalize_effector_clash=True;
        when False, effector enters State-Y clash volume while B_new still avoids the effector cleft)
  - Differentiable guidance on the de novo binder B_new (N_sw+1..end):
      * Effector cleft clearance (keeps B_new >= d_cleft clear of the effector in both modes)
      * Switch mutable attachment-face burial (couples Switch H3/H4 into B_new)
      * Cross-sectional soft min-cut & normalized Laplacian Fiedler lambda_2 on [Anchor + B_new]
        (prevents floppy hinges/necking across the Switch -> B_new junction)
      * Gentle direct anchor-binder proximity.
  - Native partial-diffusion support (Stage 2.5): exact initial noise x_0_sw recovery when
    t_init > 0 so decoupled partial diffusion stays 100% on the rigid-body forward marginal.
"""
from __future__ import annotations

import math
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFFile, get_structure
from jaxtyping import Float
from torch import Tensor

from atomworks.ml.conditions import C_CRD
from rfproteina.conditions import C_CRDGRP
from rfproteina.metrics.custom_metrics.se3_dock_refiner import (
    _parse_pdb_bb_and_heavy,
    _rodrigues_exp,
    _rot_angle_deg,
)
from rfproteina.metrics.custom_metrics.state_y_clash_guidance import _kabsch_align
from rfproteina.metrics.metric import Metric


def parse_chain_res_spec(spec: str | list[str] | dict[str, list[int]] | None) -> dict[str, set[int]]:
    """Parse specs like 'C:1-25,A:827-874' or {'C': [1,2,...]} into {chain_id: {res_ids}}.

    A bare chain ID (e.g. 'C' or 'C:*') maps to an empty set meaning 'all residues on chain C'.
    """
    if not spec:
        return {}
    if isinstance(spec, dict):
        return {str(k): set(int(r) for r in v) for k, v in spec.items()}
    tokens = spec if isinstance(spec, (list, tuple)) else str(spec).split(",")
    out: dict[str, set[int]] = {}
    for raw in tokens:
        tok = str(raw).strip()
        if not tok:
            continue
        if ":" not in tok:
            out.setdefault(tok, set())
            continue
        ch, rng = tok.split(":", 1)
        ch = ch.strip()
        rng = rng.strip()
        if not rng or rng == "*":
            out.setdefault(ch, set())
            continue
        s = out.setdefault(ch, set())
        for part in rng.split(";"):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                s.update(range(int(lo), int(hi) + 1))
            else:
                s.add(int(part))
    return out


def _matches_chain_res(chain_ids: np.ndarray, res_ids: np.ndarray, spec_map: dict[str, set[int]]) -> np.ndarray:
    mask = np.zeros(len(chain_ids), dtype=bool)
    for ch, rset in spec_map.items():
        cm = chain_ids == ch
        if rset:
            mask |= cm & np.isin(res_ids, list(rset))
        else:
            mask |= cm
    return mask


def _load_target_rigid_clouds(
    target_path: str | Path,
    target_keep_spec: str | None = None,
    target_free_spec: str | None = None,
    target_clash_spec: str | None = None,
    target_anchor_chain: str | None = None,
) -> dict[str, Any]:
    """Load canonical BB+CB clouds for ANY single- or multi-chain target PDB/mmCIF.

    Returns:
      - anchor_ca: CA coords [N_anc, 3] of the largest rigid protein chain in the target
        (used for exact Kabsch alignment onto the stationary target inside RFD4 batches).
      - y_bbcb: BB+CB (or heavy fallback for non-protein ligands) coords for State-Y clash.
      - x_bbcb: BB+CB (or heavy fallback) coords of the full rigid target for State-X & cleft clearance.
    """
    p = Path(target_path)
    if p.suffix.lower() in (".cif", ".mmcif"):
        arr = get_structure(CIFFile.read(str(p)), model=1, extra_fields=["auth_seq_id"])
    else:
        arr = PDBFile.read(str(p)).get_structure(model=1)

    el = np.char.upper(arr.element.astype(str))
    arr = arr[(el != "H") & (el != "D")]
    if "auth_seq_id" in arr.get_annotation_categories():
        res_ids = np.asarray(arr.auth_seq_id, dtype=int)
    else:
        res_ids = np.asarray(arr.res_id, dtype=int)
    chain_ids = np.asarray(arr.chain_id, dtype=str)

    keep_map = parse_chain_res_spec(target_keep_spec)
    if keep_map:
        km = _matches_chain_res(chain_ids, res_ids, keep_map)
        arr = arr[km]
        res_ids = res_ids[km]
        chain_ids = chain_ids[km]

    free_map = parse_chain_res_spec(target_free_spec)
    is_free = _matches_chain_res(chain_ids, res_ids, free_map) if free_map else np.zeros(len(arr), dtype=bool)
    is_rigid = ~is_free

    clash_map = parse_chain_res_spec(target_clash_spec)
    is_y = (_matches_chain_res(chain_ids, res_ids, clash_map) & is_rigid) if clash_map else is_rigid

    bbcb_names = ["N", "CA", "C", "O", "CB"]
    is_bbcb = np.isin(arr.atom_name, bbcb_names)
    # Keep heavy atoms for rigid non-protein ligands (no CA atoms on that chain)
    is_ca = arr.atom_name == "CA"

    x_mask = is_rigid & (is_bbcb | ~np.isin(chain_ids, np.unique(chain_ids[is_ca])))
    y_mask = is_y & (is_bbcb | ~np.isin(chain_ids, np.unique(chain_ids[is_ca])))

    x_bbcb = arr.coord[x_mask].astype(np.float32)
    y_bbcb = arr.coord[y_mask].astype(np.float32)
    if len(y_bbcb) == 0:
        y_bbcb = x_bbcb

    # Pick rigid protein anchor chain (explicit or largest rigid chain in is_y, fallback is_rigid)
    cand_chains = list(dict.fromkeys(chain_ids[is_y & is_ca].tolist()))
    if not cand_chains:
        cand_chains = list(dict.fromkeys(chain_ids[is_rigid & is_ca].tolist()))
    if target_anchor_chain and target_anchor_chain in cand_chains:
        anc_ch = target_anchor_chain
    elif cand_chains:
        anc_ch = max(cand_chains, key=lambda c: int((is_rigid & is_ca & (chain_ids == c)).sum()))
    else:
        raise ValueError(f"No rigid protein CA chain found in target '{target_path}' for SE(3) alignment.")

    anc_ca = arr.coord[is_rigid & is_ca & (chain_ids == anc_ch)].astype(np.float32)
    return {
        "anchor_chain": anc_ch,
        "anchor_ca": torch.tensor(anc_ca, dtype=torch.float32),
        "y_bbcb": torch.tensor(y_bbcb, dtype=torch.float32),
        "x_bbcb": torch.tensor(x_bbcb, dtype=torch.float32),
    }


def _parse_struct_bb_and_heavy(path: str | Path) -> dict[str, dict[str, Any]]:
    """Parse CA, BB, BB+CB, and heavy coords per chain for either PDB or mmCIF Switch files."""
    p = Path(path)
    if p.suffix.lower() not in (".cif", ".mmcif"):
        return _parse_pdb_bb_and_heavy(str(p))
    arr = get_structure(CIFFile.read(str(p)), model=1)
    el = np.char.upper(arr.element.astype(str))
    arr = arr[(el != "H") & (el != "D")]
    ca_by_ch: dict[str, dict[int, list[float]]] = {}
    bb_by_ch: dict[str, list[tuple[int, list[float]]]] = {}
    bbcb_by_ch: dict[str, list[tuple[int, list[float]]]] = {}
    h_by_ch: dict[str, list[tuple[int, list[float]]]] = {}
    for ch, rid, aname, xyz in zip(arr.chain_id, arr.res_id, arr.atom_name, arr.coord):
        ch_s = str(ch) or "_"
        rid_i = int(rid)
        an_s = str(aname).strip()
        xyz_l = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
        h_by_ch.setdefault(ch_s, []).append((rid_i, xyz_l))
        if an_s in ("N", "CA", "C", "O"):
            bb_by_ch.setdefault(ch_s, []).append((rid_i, xyz_l))
        if an_s in ("N", "CA", "C", "O", "CB"):
            bbcb_by_ch.setdefault(ch_s, []).append((rid_i, xyz_l))
        if an_s == "CA":
            ca_by_ch.setdefault(ch_s, {})[rid_i] = xyz_l
    return {"ca": ca_by_ch, "bb": bb_by_ch, "bbcb": bbcb_by_ch, "heavy": h_by_ch}


class DirectSwitchBinderSE3Guidance(Metric):
    """Differentiable continuous-core guidance on de novo binder + fp32 SE(3) Switch manifold refinement."""

    differentiable = True

    def __init__(
        self,
        switch_x_pdb: str,
        switch_y_pdb: str,
        target_cif: str,
        switch_chain: str = "A",
        effector_chain: str | None = "B",
        anchor_res_ids: list[int] | None = None,
        mutable_face_res_ids: list[int] | None = None,
        moving_res_range: tuple[int, int] = (1, 80),
        n_switch_residues: int = 115,
        # Target subset controls (100% target-agnostic!)
        target_keep_spec: str | None = None,
        target_free_spec: str | None = None,
        target_clash_spec: str | None = None,
        target_anchor_chain: str | None = None,
        # Differentiable binder-coupling guidance parameters (gentle early-only by default in v5)
        d_cleft: float = 5.2,
        d_pack: float = 10.0,
        tau_pack: float = 1.5,
        target_sw_face_nb: float = 8.5,
        target_mincut: float = 145.0,
        target_normcut: float = 0.14,
        mincut_tau: float = 12.0,
        target_fiedler: float = 0.12,
        direct_sw_bn_max_dist: float = 9.5,
        direct_sw_bn_k: int = 6,
        # Exact fp32 SE(3) Switch co-refinement parameters
        se3_t_start: float = 0.12,
        se3_t_end: float = 0.65,
        se3_grad_lr_trans: float = 0.40,
        se3_grad_lr_rot_deg: float = 1.2,
        se3_max_step_trans_A: float = 0.50,
        se3_max_step_rot_deg: float = 1.8,
        se3_max_total_trans_A: float = 6.5,
        se3_max_total_rot_deg: float = 26.0,
        se3_min_y_bbcb: int = 180,
        se3_cleft_min_A: float = 5.2,
        se3_x_tg_min_A: float = 2.2,
        se3_max_x_bbcb_25: int = 4,
        se3_w_deep_y: float = 0.45,
        se3_w_junc: float = 0.40,
        penalize_effector_clash: bool = True,
    ):
        super().__init__()
        self.anchor_res_ids = [int(r) for r in (anchor_res_ids or range(81, 116))]
        self.mutable_face_res_ids = [
            int(r) for r in (mutable_face_res_ids or [82, 86, 89, 93, 101, 102, 105, 106, 109, 112, 113])
        ]
        self.n_switch_residues = int(n_switch_residues)
        self.n_switch_pinned = self.n_switch_residues - 1  # C-terminal splice residue left free
        self.d_cleft = float(d_cleft)
        self.d_pack = float(d_pack)
        self.tau_pack = float(tau_pack)
        self.target_sw_face_nb = float(target_sw_face_nb)
        self.target_mincut = float(target_mincut)
        self.target_normcut = float(target_normcut)
        self.mincut_tau = float(mincut_tau)
        self.target_fiedler = float(target_fiedler)
        self.direct_sw_bn_max_dist = float(direct_sw_bn_max_dist)
        self.direct_sw_bn_k = int(direct_sw_bn_k)

        self.se3_t_start = float(se3_t_start)
        self.se3_t_end = float(se3_t_end)
        self.se3_grad_lr_trans = float(se3_grad_lr_trans)
        self.se3_grad_lr_rot_rad = math.radians(float(se3_grad_lr_rot_deg))
        self.se3_max_step_trans_A = float(se3_max_step_trans_A)
        self.se3_max_step_rot_rad = math.radians(float(se3_max_step_rot_deg))
        self.se3_max_total_trans_A = float(se3_max_total_trans_A)
        self.se3_max_total_rot_deg = float(se3_max_total_rot_deg)
        self.se3_min_y_bbcb = int(se3_min_y_bbcb)
        self.se3_cleft_min_A = float(se3_cleft_min_A)
        self.se3_x_tg_min_A = float(se3_x_tg_min_A)
        self.se3_max_x_bbcb_25 = int(se3_max_x_bbcb_25)
        self.se3_w_deep_y = float(se3_w_deep_y)
        self.se3_w_junc = float(se3_w_junc)
        self.penalize_effector_clash = bool(penalize_effector_clash)

        # Parse Switch State-X & State-Y (BB+CB) aligned on stationary anchor
        sx_p = _parse_struct_bb_and_heavy(switch_x_pdb)
        sy_p = _parse_struct_bb_and_heavy(switch_y_pdb)
        sx_rids = sorted(sx_p["ca"][switch_chain].keys())
        if len(sx_rids) != self.n_switch_residues:
            raise ValueError(
                f"Expected {self.n_switch_residues} residues in switch_x chain '{switch_chain}', found {len(sx_rids)}."
            )
        r2i = {r: idx for idx, r in enumerate(sx_rids)}
        self.anchor_0idx = [r2i[r] for r in self.anchor_res_ids]
        self.face_0idx = [r2i[r] for r in self.mutable_face_res_ids if r in r2i]

        self.sx_all_ca_ref = torch.tensor([sx_p["ca"][switch_chain][r] for r in sx_rids], dtype=torch.float32)
        self.sx_anc_ref = self.sx_all_ca_ref[self.anchor_0idx]
        self.sx_bbcb_ref = torch.tensor([xyz for _, xyz in sx_p["bbcb"][switch_chain]], dtype=torch.float32)

        sy_anc = torch.tensor([sy_p["ca"][switch_chain][r] for r in self.anchor_res_ids], dtype=torch.float32)
        r_yx, t_yx = _kabsch_align(sy_anc, self.sx_anc_ref)
        mov_lo, mov_hi = int(moving_res_range[0]), int(moving_res_range[1])
        sy_mov_pts = torch.tensor(
            [xyz for rid, xyz in sy_p["bbcb"][switch_chain] if mov_lo <= rid <= mov_hi], dtype=torch.float32
        ).reshape(-1, 3)
        self.sy_mov_bbcb_ref = sy_mov_pts @ r_yx.T + t_yx if sy_mov_pts.numel() > 0 else sy_mov_pts

        self.eff_bbcb_ref: Tensor | None = None
        self.eff_ca_ref: Tensor | None = None
        if effector_chain and effector_chain in sy_p["heavy"]:
            eff_src = sy_p["bbcb"].get(effector_chain) or sy_p["heavy"][effector_chain]
            eff_bbcb = torch.tensor([xyz for _, xyz in eff_src], dtype=torch.float32)
            self.eff_bbcb_ref = eff_bbcb @ r_yx.T + t_yx
            eff_rids = sorted(sy_p["ca"].get(effector_chain, {}).keys())
            if eff_rids:
                eff_ca = torch.tensor([sy_p["ca"][effector_chain][r] for r in eff_rids], dtype=torch.float32)
                self.eff_ca_ref = eff_ca @ r_yx.T + t_yx
            else:
                self.eff_ca_ref = self.eff_bbcb_ref  # Small-molecule effector fallback
            if not self.penalize_effector_clash:
                self.sy_mov_bbcb_ref = (
                    torch.cat([self.sy_mov_bbcb_ref, self.eff_bbcb_ref], dim=0)
                    if self.sy_mov_bbcb_ref.numel() > 0
                    else self.eff_bbcb_ref
                )

        # Load target rigid clouds (target-agnostic!)
        t_clouds = _load_target_rigid_clouds(
            target_path=target_cif,
            target_keep_spec=target_keep_spec,
            target_free_spec=target_free_spec,
            target_clash_spec=target_clash_spec,
            target_anchor_chain=target_anchor_chain,
        )
        self.tg_anchor_chain = t_clouds["anchor_chain"]
        self.tg_anchor_ca_ref = t_clouds["anchor_ca"]
        self.tg_y_bbcb_ref = t_clouds["y_bbcb"]
        self.tg_x_bbcb_ref = t_clouds["x_bbcb"]

        self._sim_state: list[dict[str, Any]] = []

    @cached_property
    def kwargs_to_compute_args(self) -> dict[str, tuple[str, ...]]:
        return {"bb_ca": ("state", "bb_ca"), "batch": ("extra_info", "batch")}

    def _transform_pts(self, pts: Tensor, com: Tensor, R: Tensor, t: Tensor) -> Tensor:
        return (pts - com[None, :]) @ R.T + com[None, :] + t[None, :]

    def _find_segments(self, b: int, batch: dict[str, Any], device: torch.device) -> dict[str, Any] | None:
        """Robustly locate Switch+B_new chain and stationary rigid target anchor chain."""
        padding_mask = batch["padding_mask"].to(device=device, dtype=torch.bool)
        is_context = batch["is_in_context_conditioning"].to(device=device, dtype=torch.bool)
        chain_iid = batch["chain_iid"].to(device=device)
        tok_crdgrp = batch[C_CRDGRP.full_name].to(device=device).max(dim=-1).values
        coords_ang = batch["coords"].to(device=device, dtype=torch.float32)

        valid_idx = torch.nonzero(padding_mask[b] & ~is_context[b], as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return None

        cids = torch.unique(chain_iid[b, valid_idx]).tolist()
        sw_chain_info = None
        tg_core_match = None

        n_sw_pin = self.n_switch_pinned
        sx_ref_pin = self.sx_all_ca_ref[:n_sw_pin].to(device=device)
        tg_ref_anc = self.tg_anchor_ca_ref.to(device=device)
        n_tg_anc = int(tg_ref_anc.shape[0])

        for cid in cids:
            c_idx = valid_idx[chain_iid[b, valid_idx] == cid]
            grps = tok_crdgrp[b, c_idx]
            # 1. Check if this chain is Switch + de novo B_new (starts with N_sw-1 pinned tokens + free C-term binder)
            if (
                sw_chain_info is None
                and c_idx.numel() >= self.n_switch_residues + 20
                and (grps[:n_sw_pin] == 0).all()
                and (grps[self.n_switch_residues :] == -1).all()
            ):
                ca_sw = coords_ang[b, c_idx[:n_sw_pin], 1, :]
                if torch.isfinite(ca_sw).all():
                    r_s, t_s = _kabsch_align(sx_ref_pin, ca_sw)
                    rmsd = float(torch.sqrt(((sx_ref_pin @ r_s.T + t_s - ca_sw) ** 2).sum(-1).mean() + 1e-8).item())
                    if rmsd < 0.8:
                        sw_chain_info = (c_idx, r_s, t_s)
                        continue
            # 2. Check if this chain is the stationary rigid target anchor chain
            pin_idx = c_idx[grps == 0]
            if tg_core_match is None and pin_idx.numel() == n_tg_anc:
                ca_tg = coords_ang[b, pin_idx, 1, :]
                if torch.isfinite(ca_tg).all():
                    r_t, t_t = _kabsch_align(tg_ref_anc, ca_tg)
                    rmsd = float(torch.sqrt(((tg_ref_anc @ r_t.T + t_t - ca_tg) ** 2).sum(-1).mean() + 1e-8).item())
                    if rmsd < 0.8:
                        tg_core_match = (c_idx, r_t, t_t)

        if sw_chain_info is None or tg_core_match is None:
            return None

        host_idx, r_s0, t_s0 = sw_chain_info
        tg_chain_idx, r_tg, t_tg = tg_core_match
        return {
            "host_idx": host_idx,
            "sw_idx": host_idx[: self.n_switch_residues],
            "sw_rigid_idx": host_idx[:n_sw_pin],
            "bn_new_idx": host_idx[self.n_switch_residues :],
            "tg_free_idx": tg_chain_idx[tok_crdgrp[b, tg_chain_idx] == -1],
            "r_s0": r_s0,
            "t_s0": t_s0,
            "r_tg": r_tg,
            "t_tg": t_tg,
        }

    def pre_simulation(self, x: dict[str, Tensor], batch: dict[str, Any], ts: dict[str, Tensor]) -> dict[str, Tensor]:
        device = x["bb_ca"].device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            return self._pre_simulation_fp32(x, batch, ts)

    def _pre_simulation_fp32(self, x: dict[str, Tensor], batch: dict[str, Any], ts: dict[str, Tensor]) -> dict[str, Tensor]:
        device = x["bb_ca"].device
        bsz = x["bb_ca"].shape[0]
        coords_ang = batch["coords"].to(device=device, dtype=torch.float32)

        self._sim_state = []
        for b in range(bsz):
            seg = self._find_segments(b, batch, device)
            if seg is None:
                print(f"[DIRECT-SE3-BINDER] WARNING: could not locate Switch/Target segments for b={b}; SE(3) inactive!", flush=True)
                self._sim_state.append({"active": False})
                continue

            sw_rig = seg["sw_rigid_idx"]
            r_s0, t_s0 = seg["r_s0"], seg["t_s0"]
            r_tg, t_tg = seg["r_tg"], seg["t_tg"]

            sw_ca_init = coords_ang[b, sw_rig, 1, :].clone()
            sw_com_init = sw_ca_init.mean(dim=0)
            sw_all_ca_0 = self.sx_all_ca_ref.to(device) @ r_s0.T + t_s0
            sx_bbcb_0 = self.sx_bbcb_ref.to(device) @ r_s0.T + t_s0
            sy_mov_bbcb_0 = self.sy_mov_bbcb_ref.to(device) @ r_s0.T + t_s0
            eff_bbcb_0 = self.eff_bbcb_ref.to(device) @ r_s0.T + t_s0 if self.eff_bbcb_ref is not None else None

            tg_y_bbcb_stat = self.tg_y_bbcb_ref.to(device) @ r_tg.T + t_tg
            tg_x_bbcb_stat = self.tg_x_bbcb_ref.to(device) @ r_tg.T + t_tg

            # Calibrate manifold floors against initial dock so t=t_init is guaranteed feasible
            y_bb_0 = int((torch.cdist(sy_mov_bbcb_0, tg_y_bbcb_stat) < 3.0).sum().item())
            d_xtg_0 = torch.cdist(sx_bbcb_0, tg_x_bbcb_stat)
            x_tg_0 = float(d_xtg_0.min().item())
            x_tg_25_0 = int((d_xtg_0 < 2.5).sum().item())

            x_tg_floor = min(self.se3_x_tg_min_A, max(1.80, x_tg_0 - 0.10))
            x_tg_25_cap = max(self.se3_max_x_bbcb_25, x_tg_25_0 + 1)
            y_bb_floor = max(
                min(self.se3_min_y_bbcb, max(60, y_bb_0 - 12)),
                min(255, int(0.92 * y_bb_0)),
            )

            cond_a37_init = batch[C_CRD.full_name][b, sw_rig].clone().to(device=device, dtype=torch.float32)
            cond_valid = torch.isfinite(cond_a37_init).all(dim=-1)

            # Exact initial noise recovery for BOTH de novo (t_init=0) AND partial diffusion (t_init>0)!
            t_init = float(ts["bb_ca"][0].item())
            x_init_sw = x["bb_ca"][b, sw_rig].detach().float()
            if 1e-3 < t_init < 0.999:
                x_0_sw = ((x_init_sw - t_init * (sw_ca_init / 10.0)) / (1.0 - t_init)).to(dtype=x["bb_ca"].dtype)
            else:
                x_0_sw = x["bb_ca"][b, sw_rig].detach().clone()

            self._sim_state.append({
                "active": True,
                "sw_idx": seg["sw_idx"],
                "sw_rigid_idx": sw_rig,
                "bn_new_idx": seg["bn_new_idx"],
                "tg_free_idx": seg["tg_free_idx"],
                "x_0_sw": x_0_sw,
                "sw_ca_init": sw_ca_init,
                "sw_all_ca_0": sw_all_ca_0,
                "sw_com_init": sw_com_init,
                "sx_bbcb_0": sx_bbcb_0,
                "sy_mov_bbcb_0": sy_mov_bbcb_0,
                "eff_bbcb_0": eff_bbcb_0,
                "tg_y_bbcb_stat": tg_y_bbcb_stat,
                "tg_x_bbcb_stat": tg_x_bbcb_stat,
                "y_bb_0": y_bb_0,
                "y_bb_floor": y_bb_floor,
                "x_tg_floor": x_tg_floor,
                "x_tg_25_cap": x_tg_25_cap,
                "cond_a37_init": cond_a37_init,
                "cond_valid": cond_valid,
                "cur_R": torch.eye(3, device=device, dtype=torch.float32),
                "cur_t": torch.zeros(3, device=device, dtype=torch.float32),
                "n_accepted": 0,
                "n_rejected": 0,
            })
        return x

    def _compute_anchor_binder_losses(
        self, anc_pts: Tensor, face_pts: Tensor, bn_pts: Tensor, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Shared fp32 continuous-core losses for [Switch_Anchor + B_new]."""
        sub_pts = torch.cat([anc_pts, bn_pts], dim=0)
        n_anc = anc_pts.shape[0]
        n_bn = bn_pts.shape[0]
        m_sub = sub_pts.shape[0]

        d_sub = torch.cdist(sub_pts, sub_pts)
        idx_m = torch.arange(m_sub, device=device)
        sep_m = (idx_m[:, None] - idx_m[None, :]).abs()
        w_nl = torch.sigmoid((self.d_pack - d_sub) / self.tau_pack) * (sep_m >= 4).float()

        w_upper = torch.triu(w_nl, diagonal=4)
        cs_rows = torch.cumsum(w_upper, dim=0)
        suf_cols = torch.flip(torch.cumsum(torch.flip(cs_rows, dims=[1]), dim=1), dims=[1])
        k_hi = min(m_sub - 18, n_anc + max(20, n_bn // 2))
        ks = torch.arange(n_anc, max(n_anc + 1, k_hi + 1), device=device)
        cuts = suf_cols[ks - 1, ks]

        deg_nl = w_nl.sum(dim=1) + 0.5
        vol_pref = torch.cumsum(deg_nl, dim=0)
        total_vol = vol_pref[-1]
        vol_l = vol_pref[ks - 1]
        vol_r = total_vol - vol_l
        norm_cuts = cuts / torch.minimum(vol_l, vol_r).clamp_min(1.0)

        n_cuts = float(cuts.numel())
        soft_mc = -self.mincut_tau * (torch.logsumexp(-cuts / self.mincut_tau, dim=0) - torch.log(cuts.new_tensor(n_cuts)))
        soft_nc = -0.02 * (torch.logsumexp(-norm_cuts / 0.02, dim=0) - torch.log(cuts.new_tensor(n_cuts)))
        mc_loss = (
            F.relu(self.target_mincut - soft_mc) / max(self.target_mincut, 1.0)
            + F.relu(self.target_normcut - soft_nc) / max(self.target_normcut, 0.01)
        )

        adj = w_nl + 0.25 * (sep_m == 1).float()
        inv_sd = adj.sum(dim=1).clamp_min(1e-3).rsqrt()
        jitter = torch.diag(torch.linspace(0.0, 1e-4, m_sub, device=device, dtype=sub_pts.dtype))
        l_sym = torch.eye(m_sub, device=device, dtype=sub_pts.dtype) - (inv_sd[:, None] * adj * inv_sd[None, :]) + jitter
        l_sym = 0.5 * (l_sym + l_sym.T)
        lam2 = torch.linalg.eigvalsh(l_sym)[1]
        fl_loss = F.relu(self.target_fiedler - lam2) / max(self.target_fiedler, 0.01)

        d_fp = torch.cdist(face_pts, bn_pts)
        nb_face = torch.sigmoid((self.d_pack - d_fp) / self.tau_pack).sum(dim=1)
        nb_def = F.relu(self.target_sw_face_nb - nb_face) / max(self.target_sw_face_nb, 1.0)
        softmin_f = -2.0 * torch.logsumexp(-d_fp / 2.0, dim=1)
        sw_face_loss = nb_def.mean() + F.relu(softmin_f - 8.5).mean() / 10.0

        k_d = min(self.direct_sw_bn_k, d_fp.numel())
        closest = torch.topk(d_fp.reshape(-1), k=k_d, largest=False).values
        prox_loss = F.relu(closest.mean() - self.direct_sw_bn_max_dist) / 10.0
        return mc_loss, fl_loss, sw_face_loss, prox_loss

    def compute(self, bb_ca: Float[Tensor, "b n 3"], batch: Any) -> dict[str, Tensor]:
        device = bb_ca.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            return self._compute_fp32(bb_ca, batch)

    def _compute_fp32(self, bb_ca: Float[Tensor, "b n 3"], batch: Any) -> dict[str, Tensor]:
        device = bb_ca.device
        ca_ang = bb_ca.float() * 10.0
        zero = (ca_ang * 0.0).sum()

        tot_cleft = zero
        tot_face = zero
        tot_mincut = zero
        tot_fiedler = zero
        tot_prox = zero

        anc_0 = torch.tensor(self.anchor_0idx, device=device, dtype=torch.long)
        face_0 = torch.tensor(self.face_0idx, device=device, dtype=torch.long)
        eff_ca_ref = self.eff_ca_ref.to(device=device).clone() if self.eff_ca_ref is not None else None
        anc_ref = self.sx_anc_ref.to(device=device).clone()

        for b in range(ca_ang.shape[0]):
            if b < len(self._sim_state) and self._sim_state[b].get("active", False):
                st = self._sim_state[b]
                sw_idx = st["sw_idx"].clone()
                bn_idx = st["bn_new_idx"].clone()
            else:
                seg = self._find_segments(b, batch, device)
                if seg is None:
                    continue
                sw_idx = seg["sw_idx"].clone()
                bn_idx = seg["bn_new_idx"].clone()

            if bn_idx.numel() < 20:
                continue

            anc_det = ca_ang[b, sw_idx[anc_0]].detach().clone()
            face_det = ca_ang[b, sw_idx[face_0]].detach().clone()
            if not torch.isfinite(anc_det).all() or anc_det.std() < 1e-3:
                continue

            bn_pred = ca_ang[b, bn_idx]  # grad-enabled on B_new only!

            # 1. Effector cleft exclusion on B_new (enforced even when penalize_effector_clash=False so HE binds cleanly)
            if eff_ca_ref is not None and eff_ca_ref.numel() > 0:
                r_m, t_v = _kabsch_align(anc_ref, anc_det)
                eff_al = eff_ca_ref @ r_m.T + t_v
                d_cl = torch.cdist(bn_pred, eff_al)
                tot_cleft = tot_cleft + F.relu(self.d_cleft - d_cl).pow(2).sum() / 10.0

            # 2. Continuous-core coupling between Switch Anchor & de novo B_new
            mc_l, fl_l, face_l, prox_l = self._compute_anchor_binder_losses(anc_det, face_det, bn_pred, device)
            tot_mincut = tot_mincut + mc_l
            tot_fiedler = tot_fiedler + fl_l
            tot_face = tot_face + face_l
            tot_prox = tot_prox + prox_l

        return {
            "cleft_loss": tot_cleft,
            "sw_face_burial_loss": tot_face,
            "mincut_loss": tot_mincut,
            "fiedler_loss": tot_fiedler,
            "direct_sw_bn_loss": tot_prox,
        }

    def _check_manifold_feasible(self, st: dict[str, Any], R_try: Tensor, t_try: Tensor) -> tuple[bool, int, float]:
        if float(torch.linalg.norm(t_try).item()) > self.se3_max_total_trans_A:
            return False, 0, 0.0
        if _rot_angle_deg(R_try) > self.se3_max_total_rot_deg:
            return False, 0, 0.0

        com = st["sw_com_init"]
        sx_h = self._transform_pts(st["sx_bbcb_0"], com, R_try, t_try)
        d_xtg = torch.cdist(sx_h, st["tg_x_bbcb_stat"])
        if float(d_xtg.min().item()) < st["x_tg_floor"]:
            return False, 0, 0.0
        if int((d_xtg < 2.5).sum().item()) > st["x_tg_25_cap"]:
            return False, 0, 0.0

        cleft_min = 99.0
        if st["eff_bbcb_0"] is not None and self.penalize_effector_clash:
            eff_h = self._transform_pts(st["eff_bbcb_0"], com, R_try, t_try)
            cleft_min = float(torch.cdist(eff_h, st["tg_x_bbcb_stat"]).min().item())
            if cleft_min < self.se3_cleft_min_A:
                return False, 0, cleft_min

        sy_bb = self._transform_pts(st["sy_mov_bbcb_0"], com, R_try, t_try)
        y_bb = int((torch.cdist(sy_bb, st["tg_y_bbcb_stat"]) < 3.0).sum().item())
        if y_bb < st["y_bb_floor"]:
            return False, y_bb, cleft_min

        return True, y_bb, cleft_min

    def _compute_se3_step(self, st: dict[str, Any], bn_pred_ang: Tensor) -> tuple[Tensor, Tensor]:
        device = bn_pred_ang.device
        with torch.amp.autocast(device_type=device.type, enabled=False), torch.inference_mode(False), torch.enable_grad():
            cur_R_n = st["cur_R"].detach().float().clone()
            cur_t_n = st["cur_t"].detach().float().clone()
            sw_com_n = st["sw_com_init"].detach().float().clone()
            sw_all_0_n = st["sw_all_ca_0"].detach().float().clone()
            bn_det = bn_pred_ang.detach().float().clone()

            xi_t = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
            xi_w = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
            R_eff = _rodrigues_exp(xi_w) @ cur_R_n
            t_eff = cur_t_n + xi_t

            sw_all = self._transform_pts(sw_all_0_n, sw_com_n, R_eff, t_eff)
            anc_eff = sw_all[self.anchor_0idx]
            face_eff = sw_all[self.face_0idx]

            mc_l, fl_l, face_l, prox_l = self._compute_anchor_binder_losses(anc_eff, face_eff, bn_det, device)

            junc_l = sw_all.new_zeros(())
            if bn_det.shape[0] >= 2:
                d_end_b0 = torch.linalg.norm(sw_all[-2] - bn_det[0])
                d_end_b1 = torch.linalg.norm(sw_all[-2] - bn_det[1])
                junc_l = (
                    F.relu(torch.abs(d_end_b0 - 6.2) - 1.5).pow(2)
                    + 0.5 * F.relu(torch.abs(d_end_b1 - 7.5) - 2.0).pow(2)
                ) / 10.0

            sx_h_eff = self._transform_pts(st["sx_bbcb_0"].detach().float().clone(), sw_com_n, R_eff, t_eff)
            tg_x_n = st["tg_x_bbcb_stat"].detach().float().clone()
            tg_y_n = st["tg_y_bbcb_stat"].detach().float().clone()
            bar_xt = F.relu((st["x_tg_floor"] + 0.35) - torch.cdist(sx_h_eff, tg_x_n)).pow(2).sum()

            bar_clf = sw_all.new_zeros(())
            if st["eff_bbcb_0"] is not None and self.penalize_effector_clash:
                eff_h_eff = self._transform_pts(st["eff_bbcb_0"].detach().float().clone(), sw_com_n, R_eff, t_eff)
                bar_clf = F.relu((self.se3_cleft_min_A + 0.50) - torch.cdist(eff_h_eff, tg_x_n)).pow(2).sum()

            sy_bb_eff = self._transform_pts(st["sy_mov_bbcb_0"].detach().float().clone(), sw_com_n, R_eff, t_eff)
            soft_ybb = torch.sigmoid((3.0 - torch.cdist(sy_bb_eff, tg_y_n)) / 0.35).sum()
            y_target_deep = float(max(st["y_bb_0"] + 25, 280))
            bar_ybb = F.relu(float(st["y_bb_floor"] + 8) - soft_ybb) / 20.0
            deep_y_pull = F.relu(y_target_deep - soft_ybb) / max(y_target_deep, 50.0)

            total_loss = (
                1.0 * mc_l
                + 1.0 * fl_l
                + 1.0 * face_l
                + 0.4 * prox_l
                + self.se3_w_junc * junc_l
                + 4.0 * bar_xt
                + 2.5 * bar_clf
                + 1.5 * bar_ybb
                + self.se3_w_deep_y * deep_y_pull
            )
            gt, gw = torch.autograd.grad(total_loss, [xi_t, xi_w])
            gt = torch.nan_to_num(gt, nan=0.0, posinf=0.0, neginf=0.0)
            gw = torch.nan_to_num(gw, nan=0.0, posinf=0.0, neginf=0.0)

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
        device = x["bb_ca"].device
        t_cur = float(t["bb_ca"][0].item())
        t_next = float(ts["bb_ca"][step + 1].item())
        in_window = (t_cur >= self.se3_t_start) and (t_cur <= self.se3_t_end)

        with torch.amp.autocast(device_type=device.type, enabled=False), torch.no_grad():
            for b, st in enumerate(self._sim_state):
                if not st.get("active", False):
                    continue
                sw_rig = st["sw_rigid_idx"]
                bn_idx = st["bn_new_idx"]
                com = st["sw_com_init"]

                if in_window and bn_idx.numel() >= 20:
                    bn_pred_ang = x_1_pred["bb_ca"][b, bn_idx].float() * 10.0
                    dt_prop, dw_prop = self._compute_se3_step(st, bn_pred_ang)
                    dt_prop = dt_prop.reshape(3)
                    dw_prop = dw_prop.reshape(3)
                    dt_norm = float(torch.linalg.norm(dt_prop).item())
                    if dt_norm > self.se3_max_step_trans_A:
                        dt_prop = dt_prop * (self.se3_max_step_trans_A / dt_norm)
                    dw_norm = float(torch.linalg.norm(dw_prop).item())
                    if dw_norm > self.se3_max_step_rot_rad:
                        dw_prop = dw_prop * (self.se3_max_step_rot_rad / dw_norm)

                    accepted = False
                    zero3 = torch.zeros_like(dt_prop)
                    for alpha, dtv, dwv in (
                        (1.0, dt_prop, dw_prop),
                        (0.5, dt_prop, dw_prop),
                        (0.5, dt_prop, 0.35 * dw_prop),
                        (0.25, dt_prop, dw_prop),
                        (0.25, zero3, dw_prop),
                        (0.5, dt_prop, zero3),
                        (0.12, zero3, dw_prop),
                        (0.15, dt_prop, zero3),
                    ):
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

                c_init = st["cond_a37_init"]
                c_valid = st["cond_valid"]
                c_rel = c_init - com[None, None, :]
                c_new = torch.einsum("naj,ij->nai", c_rel, st["cur_R"]) + com[None, None, :] + st["cur_t"][None, None, :]
                c_out = torch.where(c_valid[..., None], c_new, c_init)
                batch[C_CRD.full_name][b, sw_rig] = c_out.to(dtype=batch[C_CRD.full_name].dtype)

                sw_ca_rigid_nm = self._transform_pts(st["sw_ca_init"], com, st["cur_R"], st["cur_t"]) / 10.0
                x_proj = (1.0 - t_next) * st["x_0_sw"] + t_next * sw_ca_rigid_nm.to(dtype=x["bb_ca"].dtype)
                x["bb_ca"][b, sw_rig] = x_proj

                if step == nsteps - 1:
                    _, y_bb_f, clf_f = self._check_manifold_feasible(st, st["cur_R"], st["cur_t"])
                    sx_f = self._transform_pts(st["sx_bbcb_0"], com, st["cur_R"], st["cur_t"])
                    x_min_f = float(torch.cdist(sx_f, st["tg_x_bbcb_stat"]).min().item())
                    print(
                        f"[DIRECT-SE3-BINDER] b={b} dTrans={float(torch.linalg.norm(st['cur_t'])):.2f}A "
                        f"dRot={_rot_angle_deg(st['cur_R']):.1f}deg | Ybbcb={st['y_bb_0']}->{y_bb_f} "
                        f"Xmin={x_min_f:.2f}A clf={clf_f:.1f}A | steps acc/rej={st['n_accepted']}/{st['n_rejected']}",
                        flush=True,
                    )
        return x
