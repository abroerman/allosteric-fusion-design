"""Pipeline v5: Direct De Novo Switch-Fused Binder Design (Stage-1 Switch Docking + Annotated CIF & PD Builders).

Supports BOTH Stage-1 docking regimes:
  1. Seed-guided docking (`--seed-binders`): docks the conformational switch (e.g. AS0/AS1) against
     one or more prior binder+target complexes, pooling diverse switch poses around the seed pocket
     before discarding the seed binder and generating a brand-new binder directly off Switch's C-terminus.
  2. Target-only docking (no prior binder needed): docks the switch directly against the target around
     user-specified `--hotspots`, leaving an open binding cavity facing Switch's C-terminus & attachment face.

Also builds round-trip validated RFD4-Proteina annotated mmCIFs for:
  - Stage 1.5 / Stage 2 de novo binder generation (`insert_expandable_segment`), with optional
    flexible target regions (`--target-free-res`), PTM dianionic charges, atom-level `C_HOT`, `C_HB`,
    and `C_RAS` conditioning; and
  - Stage 2.5 decoupled partial diffusion (`--run-partial-diffusion`) from AF3-refolded Stage-2 hits
    with optional focused `--pd-hotspots` (two-stage hotspot tightening!).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
from biotite.structure.io.pdbx import CIFFile, get_structure, set_structure
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .dock_seam import (
    MAX_ASA,
    kabsch,
    load_structure_any,
    strip_hydrogens,
    uniform_so3_rotations,
)

# Smart default atom selections for PTM / aromatic / standard hotspots
DEFAULT_HOTSPOT_ATOMS: dict[str, list[str]] = {
    "SEP": ["P", "O1P", "O2P", "O3P"],
    "TPO": ["P", "O1P", "O2P", "O3P"],
    "PTR": ["P", "O1P", "O2P", "O3P"],
    "PHE": ["CG", "CE1", "CE2", "CZ"],
    "TYR": ["CG", "CE1", "CE2", "CZ", "OH"],
    "TRP": ["CG", "CD2", "CE2", "CZ2", "CZ3"],
}
PHOS_RESNAMES = {"SEP", "TPO", "PTR"}
PHOS_HB_ATOMS = ["O1P", "O2P", "O3P"]
PHOS_RASA_ATOMS = ["P", "O1P", "O2P", "O3P"]
METAL_CHARGES = {"MG": 2, "ZN": 2, "CA": 2, "MN": 2, "FE": 2}


def parse_chain_res_spec(spec: str | list[str] | None) -> dict[str, set[int]]:
    """Parse 'A:827-874,C:1-171,D:1' or 'C:18,C:19,C:22' -> {chain: {res_ids}}.

    Empty set for a chain means 'all residues on that chain'.
    """
    if not spec:
        return {}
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
        ch, rng = ch.strip(), rng.strip()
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


def parse_atom_spec(spec: str | list[str] | None) -> list[tuple[str, int, list[str] | None]]:
    """Parse 'C:18,C:19' or 'C:18:O1P+O2P+O3P,C:19:O1P+O2P+O3P' -> [(chain, res_id, atoms_or_None)]."""
    if not spec:
        return []
    tokens = spec if isinstance(spec, (list, tuple)) else str(spec).split(",")
    out: list[tuple[str, int, list[str] | None]] = []
    for raw in tokens:
        tok = str(raw).strip()
        if not tok:
            continue
        parts = tok.split(":")
        if len(parts) < 2:
            raise ValueError(f"Expected 'CHAIN:RES' or 'CHAIN:RES:ATOM1+ATOM2', got '{tok}'")
        ch = parts[0].strip()
        atoms = [a.strip() for a in parts[2].split("+") if a.strip()] if len(parts) >= 3 and parts[2].strip() else None
        for rtok in parts[1].split(";"):
            rtok = rtok.strip()
            if "-" in rtok:
                lo, hi = rtok.split("-", 1)
                for r in range(int(lo), int(hi) + 1):
                    out.append((ch, r, atoms))
            elif rtok:
                out.append((ch, int(rtok), atoms))
    return out


def _matches_chain_res(chain_ids: np.ndarray, res_ids: np.ndarray, spec_map: dict[str, set[int]]) -> np.ndarray:
    mask = np.zeros(len(chain_ids), dtype=bool)
    for ch, rset in spec_map.items():
        cm = chain_ids == ch
        mask |= (cm & np.isin(res_ids, list(rset))) if rset else cm
    return mask


def _choose_coi_chain_id(target_chains: list[str], preferred: str = "E") -> str:
    used = set(target_chains)
    if preferred not in used:
        return preferred
    for cand in "EFGHIJKLMNOPQRSTUVWXYZABCD":
        if cand not in used:
            return cand
    raise RuntimeError(f"No unused chain ID available outside {sorted(used)}")


def load_canonical_target_biotite(target_path: Path, target_keep_spec: str | None = None) -> struc.AtomArray:
    """Load target PDB/CIF preserving author numbering and trimming to optional --target-keep."""
    if target_path.suffix.lower() in (".cif", ".mmcif"):
        aa = get_structure(CIFFile.read(str(target_path)), model=1, use_author_fields=True)
    else:
        aa = load_structure_any(target_path)
    aa = strip_hydrogens(aa)
    keep_map = parse_chain_res_spec(target_keep_spec)
    if keep_map:
        km = _matches_chain_res(np.asarray(aa.chain_id, dtype=str), np.asarray(aa.res_id, dtype=int), keep_map)
        aa = aa[km].copy()
    return aa


def load_target_clouds(
    canon_aa: struc.AtomArray,
    target_free_spec: str | None = None,
    target_clash_spec: str | None = None,
    hotspot_spec: str | None = None,
) -> dict[str, Any]:
    """Build rigid target clouds for Stage-1 direct switch docking.

    Splits:
      - ``y_*``: structured clash-target core (defaults to all rigid target atoms, or restricted by
        ``target_clash_spec`` so State-Y clash is independent of accessory chains / flexible tails).
      - ``x_*``: full rigid target (all non-free atoms) for State-X & effector clearance.
      - ``focus_pts`` / ``focus_com``: hotspot heavy-atom centroid guiding binder cavity direction.
    """
    bb_names = ["N", "CA", "C", "O"]
    bbcb_names = ["N", "CA", "C", "O", "CB"]
    chain_ids = np.asarray(canon_aa.chain_id, dtype=str)
    res_ids = np.asarray(canon_aa.res_id, dtype=int)
    fin = np.isfinite(canon_aa.coord).all(axis=-1)

    free_map = parse_chain_res_spec(target_free_spec)
    is_free = _matches_chain_res(chain_ids, res_ids, free_map) if free_map else np.zeros(len(canon_aa), dtype=bool)
    is_rigid = (~is_free) & fin

    clash_map = parse_chain_res_spec(target_clash_spec)
    is_y = (_matches_chain_res(chain_ids, res_ids, clash_map) & is_rigid) if clash_map else is_rigid

    is_ca = canon_aa.atom_name == "CA"
    prot_chains = set(chain_ids[is_ca].tolist())
    is_nonprot = ~np.isin(chain_ids, list(prot_chains))
    is_bb = np.isin(canon_aa.atom_name, bb_names) | is_nonprot
    is_bbcb = np.isin(canon_aa.atom_name, bbcb_names) | is_nonprot

    rigid_ca_mask = is_rigid & is_ca
    y_ca_mask = is_y & is_ca
    if not y_ca_mask.any():
        y_ca_mask = is_y

    # SASA on rigid target to identify surface seeds on clash core
    rigid_aa = canon_aa[is_rigid]
    sasa_r = struc.sasa(rigid_aa, probe_radius=1.4, point_number=100)
    r_ch = np.asarray(rigid_aa.chain_id, dtype=str)
    r_rid = np.asarray(rigid_aa.res_id, dtype=int)
    r_is_y = _matches_chain_res(r_ch, r_rid, clash_map) if clash_map else np.ones(len(rigid_aa), dtype=bool)
    y_surf_ca = []
    for ch in dict.fromkeys(r_ch[r_is_y].tolist()):
        cm = r_is_y & (r_ch == ch)
        for rid in sorted(set(int(x) for x in r_rid[cm])):
            m = cm & (r_rid == rid)
            ca_m = m & (rigid_aa.atom_name == "CA")
            if ca_m.any() and float(np.nansum(sasa_r[m])) > 25.0:
                y_surf_ca.append(rigid_aa.coord[ca_m][0].astype(np.float64))
    if len(y_surf_ca) < 15:
        y_surf_ca = [c.astype(np.float64) for c in canon_aa.coord[y_ca_mask]]

    # Hotspot / focus atom cloud
    hot_items = parse_atom_spec(hotspot_spec)
    focus_mask = np.zeros(len(canon_aa), dtype=bool)
    for ch, rid, atoms in hot_items:
        rm = (chain_ids == ch) & (res_ids == rid) & fin
        if not rm.any():
            continue
        rname = str(canon_aa.res_name[rm][0]).upper()
        use_atoms = atoms or DEFAULT_HOTSPOT_ATOMS.get(rname)
        if use_atoms:
            sm = rm & np.isin(canon_aa.atom_name, use_atoms)
            focus_mask |= sm if sm.any() else rm
        else:
            focus_mask |= rm
    if not focus_mask.any():
        focus_pts = np.array(y_surf_ca, dtype=np.float64)
    else:
        focus_pts = canon_aa.coord[focus_mask].astype(np.float64)

    y_bbcb_m = is_y & is_bbcb
    y_bb_m = is_y & is_bb
    x_bbcb_m = is_rigid & is_bbcb
    y_bbcb = canon_aa.coord[y_bbcb_m].astype(np.float64)
    y_bb = canon_aa.coord[y_bb_m].astype(np.float64)
    y_heavy = canon_aa.coord[is_y].astype(np.float64)
    x_bbcb = canon_aa.coord[x_bbcb_m].astype(np.float64)
    x_heavy = canon_aa.coord[is_rigid].astype(np.float64)
    rigid_ca = canon_aa.coord[rigid_ca_mask].astype(np.float64)

    return {
        "target_chains": list(dict.fromkeys(chain_ids.tolist())),
        "rigid_ca": rigid_ca,
        "rigid_ca_keys": [(str(c), int(r)) for c, r in zip(chain_ids[rigid_ca_mask], res_ids[rigid_ca_mask])],
        "y_ca": canon_aa.coord[y_ca_mask].astype(np.float64),
        "y_surf_ca": np.array(y_surf_ca, dtype=np.float64),
        "y_bbcb": y_bbcb,
        "y_bbcb_keys": [(str(c), int(r)) for c, r in zip(chain_ids[y_bbcb_m], res_ids[y_bbcb_m])],
        "y_bb": y_bb,
        "y_heavy": y_heavy,
        "x_ca": rigid_ca,
        "x_bbcb": x_bbcb,
        "x_heavy": x_heavy,
        "focus_pts": focus_pts,
        "focus_com": focus_pts.mean(axis=0),
        "y_bbcb_tree": cKDTree(y_bbcb),
        "y_bb_tree": cKDTree(y_bb),
        "y_heavy_tree": cKDTree(y_heavy),
        "x_bbcb_tree": cKDTree(x_bbcb),
        "x_ca_tree": cKDTree(rigid_ca),
        "y_ca_tree": cKDTree(canon_aa.coord[y_ca_mask].astype(np.float64)),
        "focus_tree": cKDTree(focus_pts),
    }


def load_aligned_seed_binder(
    seed_path: Path,
    tg_clouds: dict[str, Any],
    seed_binder_chain: str | None = None,
) -> dict[str, Any]:
    """Align a prior (Seed Binder + Target) complex onto the canonical rigid target frame."""
    if seed_path.suffix.lower() in (".cif", ".mmcif"):
        aa = get_structure(CIFFile.read(str(seed_path)), model=1, use_author_fields=True)
    else:
        aa = load_structure_any(seed_path)
    aa = strip_hydrogens(aa)

    ca_map: dict[tuple[str, int], np.ndarray] = {}
    for idx in np.flatnonzero(aa.atom_name == "CA"):
        ca_map[(str(aa.chain_id[idx]), int(aa.res_id[idx]))] = aa.coord[idx].astype(np.float64)

    mob_pts, ref_pts = [], []
    for k, rxyz in zip(tg_clouds["rigid_ca_keys"], tg_clouds["rigid_ca"]):
        if k in ca_map:
            mob_pts.append(ca_map[k])
            ref_pts.append(rxyz)
    if len(mob_pts) < 15:
        raise ValueError(
            f"Seed '{seed_path}' matched only {len(mob_pts)} rigid target CA atoms against canonical target."
        )
    r_al, t_al = kabsch(np.array(mob_pts), np.array(ref_pts))
    aa.coord = (aa.coord.astype(np.float64) @ r_al.T + t_al).astype(np.float32)
    al_rmsd = float(np.sqrt(np.mean(np.sum((np.array(mob_pts) @ r_al.T + t_al - np.array(ref_pts)) ** 2, axis=-1))))

    # Auto-detect seed binder chain if not specified (any protein chain not in canonical target_chains)
    if seed_binder_chain is None:
        tg_chs = set(tg_clouds["target_chains"])
        extra = [ch for ch in dict.fromkeys(np.asarray(aa.chain_id, dtype=str).tolist()) if ch not in tg_chs]
        if not extra:
            raise ValueError(f"Could not auto-detect seed binder chain in '{seed_path}' (target chains={tg_chs}).")
        seed_binder_chain = extra[0]

    bn = aa[(aa.chain_id == seed_binder_chain) & struc.filter_amino_acids(aa)]
    if len(bn) == 0:
        raise ValueError(f"Empty seed binder chain '{seed_binder_chain}' in '{seed_path}'.")

    bn_ca = bn[bn.atom_name == "CA"].coord.astype(np.float64)
    bn_bbcb = bn[np.isin(bn.atom_name, ["N", "CA", "C", "O", "CB"])].coord.astype(np.float64)
    bn_ca_tree = cKDTree(bn_ca)

    # Non-interface surface residues on seed binder
    sasa_bn = struc.sasa(bn, probe_radius=1.4, point_number=100)
    rstarts = struc.get_residue_starts(bn, add_exclusive_stop=True)
    non_if_ca = []
    for i in range(len(rstarts) - 1):
        sl = slice(rstarts[i], rstarts[i + 1])
        sub = bn[sl]
        ca_m = sub.atom_name == "CA"
        if not ca_m.any():
            continue
        rname = str(sub.res_name[0]).upper()
        rasa = float(np.nansum(sasa_bn[sl])) / MAX_ASA.get(rname, 180.0)
        d_tg = float(tg_clouds["x_bbcb_tree"].query(sub.coord, k=1)[0].min())
        if rasa >= 0.18 and d_tg >= 5.5:
            non_if_ca.append(sub.coord[ca_m][0].astype(np.float64))
    if len(non_if_ca) < 6:
        non_if_ca = [c for c in bn_ca]
    non_if_ca_arr = np.array(non_if_ca, dtype=np.float64)

    bt_bbcb = np.vstack([bn_bbcb, tg_clouds["x_bbcb"]])
    bt_ca = np.vstack([bn_ca, tg_clouds["x_ca"]])
    surf = tg_clouds["y_surf_ca"]
    surf_free = surf[bn_ca_tree.query(surf, k=1)[0] > 7.0]
    if len(surf_free) < 20:
        surf_free = surf

    return {
        "seed_name": seed_path.stem,
        "binder_chain": seed_binder_chain,
        "align_rmsd": round(al_rmsd, 3),
        "bn_ca": bn_ca,
        "bn_bbcb": bn_bbcb,
        "bn_com": bn_ca.mean(axis=0),
        "bn_res1_ca": bn_ca[0],
        "bn_non_if_ca": non_if_ca_arr,
        "y_surf_free": surf_free,
        "bt_bbcb": bt_bbcb,
        "bt_ca": bt_ca,
        "bn_bbcb_tree": cKDTree(bn_bbcb),
        "bn_ca_tree": bn_ca_tree,
        "bt_bbcb_tree": cKDTree(bt_bbcb),
        "bt_ca_tree": cKDTree(bt_ca),
    }


def _evaluate_direct_dock(
    R: np.ndarray,
    t: np.ndarray,
    sw: dict[str, Any],
    tg: dict[str, Any],
    seed_bt: dict[str, Any] | None = None,
    detailed: bool = True,
) -> dict[str, Any]:
    """Score a Switch pose for direct C-terminal de novo binder generation (seed-guided OR target-only)."""
    sx_bbcb = sw["sx_bbcb"] @ R.T + t
    sy_mov_bbcb = sw["sy_mov_bbcb"] @ R.T + t
    sy_mov_bb = sw["sy_mov_bb"] @ R.T + t
    sy_mov_heavy = sw["sy_mov_heavy"] @ R.T + t
    has_eff = len(sw["eff_bbcb"]) > 0
    eff_bbcb = (sw["eff_bbcb"] @ R.T + t) if has_eff else np.zeros((0, 3))
    penalize_eff = bool(sw.get("penalize_effector_clash", True))

    res_end = sw["sx_res_end_ca"] @ R.T + t
    face_com = sw["face_com"] @ R.T + t
    face_norm = sw["face_normal"] @ R.T
    cterm_axis = sw["cterm_axis"] @ R.T

    # 1. State-X BB+CB clearance against full rigid target
    d_xtg = tg["x_bbcb_tree"].query(sx_bbcb, k=1)[0]
    x_min_tg = float(d_xtg.min())
    x_tg_20 = int(sum(len(nb) for nb in tg["x_bbcb_tree"].query_ball_point(sx_bbcb, r=2.0)))
    x_tg_25 = int(sum(len(nb) for nb in tg["x_bbcb_tree"].query_ball_point(sx_bbcb, r=2.5)))
    x_tg_30 = int(sum(len(nb) for nb in tg["x_bbcb_tree"].query_ball_point(sx_bbcb, r=3.0)))

    # 2. Clearance against focus/hotspot site (Switch must NOT occlude the target binding hotspot!)
    focus_clear = float(tg["focus_tree"].query(sx_bbcb, k=1)[0].min())

    # Optional seed binder clearance
    if seed_bt is not None:
        x_min_bn = float(seed_bt["bn_bbcb_tree"].query(sx_bbcb, k=1)[0].min())
        x_bn_26 = int(sum(len(nb) for nb in seed_bt["bn_bbcb_tree"].query_ball_point(sx_bbcb, r=2.6)))
    else:
        x_min_bn = 99.0
        x_bn_26 = 0

    # 3. Effector clearance
    if has_eff and penalize_eff:
        cleft_min_tg = float(tg["x_bbcb_tree"].query(eff_bbcb, k=1)[0].min())
        cleft_min_all = float(seed_bt["bt_bbcb_tree"].query(eff_bbcb, k=1)[0].min()) if seed_bt is not None else cleft_min_tg
    else:
        cleft_min_tg = 99.0
        cleft_min_all = float(seed_bt["bn_bbcb_tree"].query(eff_bbcb, k=1)[0].min()) if (has_eff and seed_bt is not None) else 99.0

    # 4. State-Y BB+CB clash strictly against structured clash target
    y_nbs = tg["y_bbcb_tree"].query_ball_point(sy_mov_bbcb, r=3.0)
    y_bbcb_30 = int(sum(len(nb) for nb in y_nbs))
    hit_idx = {idx for nb in y_nbs for idx in nb}
    y_res_30 = len({tg["y_bbcb_keys"][idx] for idx in hit_idx}) if hit_idx else 0
    y_bb_30 = int(sum(len(nb) for nb in tg["y_bb_tree"].query_ball_point(sy_mov_bb, r=3.0)))
    y_heavy_30 = int(sum(len(nb) for nb in tg["y_heavy_tree"].query_ball_point(sy_mov_heavy, r=3.0))) if detailed else 0

    # 5. Geometry toward binder zone (seed binder COM if present, else target hotspot centroid!)
    target_zone = seed_bt["bn_com"] if seed_bt is not None else tg["focus_com"]
    v_end_zone = target_zone - res_end
    d_end_zone = float(np.linalg.norm(v_end_zone))
    cos_h4_zone = float(np.dot(v_end_zone, cterm_axis) / max(d_end_zone, 1e-6))

    v_face_zone = target_zone - face_com
    d_face_zone = float(np.linalg.norm(v_face_zone))
    cos_face_zone = float(np.dot(v_face_zone, face_norm) / max(d_face_zone, 1e-6))

    d_end_focus = float(np.linalg.norm(tg["focus_com"] - res_end))

    # Composite AS117-calibrated score rewarding deep State-Y clash, open pocket reachability, and face alignment
    score = -999.0
    if (
        x_tg_20 == 0
        and x_tg_25 <= 4
        and x_bn_26 == 0
        and cleft_min_tg >= 5.0
        and focus_clear >= 5.5
        and y_bbcb_30 >= 80
    ):
        y_sc = min(y_bbcb_30, 320) * 0.45 + min(y_res_30, 24) * 3.0
        # Optimal distance from Switch C-term to target binder zone: 12-26 A (room for B_new core!)
        dist_opt = 18.0
        dist_pen = max(0.0, abs(d_end_zone - dist_opt) - 6.0) * 3.5
        focus_pen = max(0.0, d_end_focus - 30.0) * 2.5 + max(0.0, 10.0 - d_end_focus) * 4.0
        face_sc = cos_face_zone * 35.0
        cterm_sc = max(-0.5, cos_h4_zone) * 18.0
        x_pen = x_tg_25 * 5.0 + max(0.0, 2.4 - x_min_tg) * 15.0 + max(0.0, x_tg_30 - 12) * 2.0
        cleft_bonus = min(cleft_min_all, 10.0) * 1.5
        score = y_sc + face_sc + cterm_sc + cleft_bonus - dist_pen - focus_pen - x_pen

    return {
        "score": round(float(score), 2),
        "y_bbcb_30": y_bbcb_30,
        "y_res_30": y_res_30,
        "y_bb_30": y_bb_30,
        "y_heavy_30": y_heavy_30,
        "x_min_tg": round(x_min_tg, 2),
        "x_tg_20": x_tg_20,
        "x_tg_25": x_tg_25,
        "x_tg_30": x_tg_30,
        "x_min_bn": round(x_min_bn, 2),
        "x_bn_26": x_bn_26,
        "focus_clear": round(focus_clear, 2),
        "cleft_min_tg": round(cleft_min_tg, 2),
        "cleft_min_all": round(cleft_min_all, 2),
        "d_end_zone": round(d_end_zone, 2),
        "d_end_focus": round(d_end_focus, 2),
        "cos_face_zone": round(cos_face_zone, 3),
        "cos_h4_zone": round(cos_h4_zone, 3),
    }


def _direct_coarse_worker(payload: tuple) -> list[tuple[float, np.ndarray, np.ndarray]]:
    rots_chunk, tg_seeds, sw_lite, tg_lite, seed_lite, rng_seed = payload
    rng = np.random.default_rng(rng_seed)
    x_ca_tree = cKDTree(tg_lite["x_ca"])
    y_ca_tree = cKDTree(tg_lite["y_ca"])
    focus_tree = cKDTree(tg_lite["focus_pts"])
    has_seed = seed_lite is not None
    bn_ca_tree = cKDTree(seed_lite["bn_ca"]) if has_seed else None
    cleft_tree = cKDTree(seed_lite["bt_ca"]) if (has_seed and sw_lite["penalize_effector_clash"]) else x_ca_tree

    vy_local = sw_lite["vy_core_ca"]
    vy_com = vy_local.mean(0)
    sx_local = sw_lite["sx_ca"]
    eff_local = sw_lite["eff_ca"]
    has_eff = len(eff_local) > 0 and sw_lite["penalize_effector_clash"]
    face_com_l = sw_lite["face_com"]
    face_norm_l = sw_lite["face_normal"]
    rend_l = sw_lite["sx_res_end_ca"]
    zone_pt = seed_lite["bn_com"] if has_seed else tg_lite["focus_com"]
    focus_com = tg_lite["focus_com"]

    hits: list[tuple[float, np.ndarray, np.ndarray]] = []
    for R in rots_chunk:
        sx_rot = sx_local @ R.T
        vy_rot = vy_local @ R.T
        vy_c_rot = vy_com @ R.T
        eff_rot = eff_local @ R.T if has_eff else None
        fc_rot = face_com_l @ R.T
        fn_rot = face_norm_l @ R.T
        rend_rot = rend_l @ R.T

        ts = tg_seeds - vy_c_rot[None, :] + rng.normal(0.0, 1.4, size=tg_seeds.shape)
        v_ez = zone_pt[None, :] - (rend_rot[None, :] + ts)
        d_ez = np.linalg.norm(v_ez, axis=-1)
        v_fz = zone_pt[None, :] - (fc_rot[None, :] + ts)
        d_fz = np.linalg.norm(v_fz, axis=-1)
        cos_f = (v_fz @ fn_rot) / np.maximum(d_fz, 1e-6)
        d_ef = np.linalg.norm(focus_com[None, :] - (rend_rot[None, :] + ts), axis=-1)

        keep = (d_ez >= 9.0) & (d_ez <= 34.0) & (d_ef >= 8.5) & (d_ef <= 36.0) & (cos_f > 0.15)
        for j in np.where(keep)[0]:
            t = ts[j]
            sx_pose = sx_rot + t
            if x_ca_tree.query(sx_pose, k=1)[0].min() < 3.2:
                continue
            if focus_tree.query(sx_pose, k=1)[0].min() < 5.0:
                continue
            if has_seed and bn_ca_tree.query(sx_pose, k=1)[0].min() < 3.5:
                continue
            if has_eff and cleft_tree.query(eff_rot + t, k=1)[0].min() < 4.5:
                continue
            y_cnt = int((y_ca_tree.query(vy_rot + t, k=1)[0] < 6.0).sum())
            if y_cnt < 5:
                continue
            sc = y_cnt * 2.5 + cos_f[j] * 18.0 - abs(d_ez[j] - 18.0) * 0.7
            hits.append((float(sc), R, t))
    return hits


def dock_switch_for_denovo_binder(
    sys_name: str,
    canon_aa: struc.AtomArray,
    tg_clouds: dict[str, Any],
    sw: dict[str, Any],
    out_dir: Path,
    seed_binders: list[Path] | None = None,
    seed_binder_chain: str | None = None,
    n_top: int = 12,
    n_rotations: int = 6000,
    n_workers: int = 4,
    seed: int = 777,
) -> list[dict[str, Any]]:
    """Stage-1 Switch docking for direct de novo binder generation (multi-seed OR target-only)."""
    t0 = time.time()
    rots = uniform_so3_rotations(n=n_rotations)
    rng = np.random.default_rng(seed)

    sw_lite = {
        k: sw[k]
        for k in ("vy_core_ca", "sx_ca", "eff_ca", "face_com", "face_normal", "sx_res_end_ca", "penalize_effector_clash")
    }
    tg_lite = {k: tg_clouds[k] for k in ("x_ca", "y_ca", "focus_pts", "focus_com")}

    seed_entries: list[tuple[str, dict[str, Any] | None]] = []
    if seed_binders:
        for sp in seed_binders:
            sb = load_aligned_seed_binder(sp, tg_clouds, seed_binder_chain=seed_binder_chain)
            seed_entries.append((sb["seed_name"], sb))
    else:
        seed_entries.append(("target_only", None))

    all_refined: list[tuple[float, np.ndarray, np.ndarray, dict[str, Any], str]] = []
    tg_com = tg_clouds["y_ca"].mean(0)

    for s_idx, (sname, sb) in enumerate(seed_entries):
        surf = sb["y_surf_free"] if sb is not None else tg_clouds["y_surf_ca"]
        base_seeds = surf[rng.choice(len(surf), size=110, replace=False)] if len(surf) > 110 else surf
        out_n = base_seeds - tg_com[None, :]
        out_n = out_n / np.maximum(np.linalg.norm(out_n, axis=-1, keepdims=True), 1e-6)
        tg_seeds = np.vstack([base_seeds, base_seeds + 2.5 * out_n])
        seed_lite = {k: sb[k] for k in ("bn_ca", "bt_ca", "bn_com")} if sb is not None else None

        if n_workers > 1:
            chunks = np.array_split(rots, n_workers)
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                res_chunks = list(
                    ex.map(
                        _direct_coarse_worker,
                        [(ch, tg_seeds, sw_lite, tg_lite, seed_lite, seed + 100 * s_idx + i) for i, ch in enumerate(chunks)],
                    )
                )
            coarse = [h for ch in res_chunks for h in ch]
        else:
            coarse = _direct_coarse_worker((rots, tg_seeds, sw_lite, tg_lite, seed_lite, seed + 100 * s_idx))

        coarse.sort(key=lambda x: x[0], reverse=True)
        sx_com_0 = sw["sx_ca"].mean(0)
        div_coarse, coms = [], []
        for sc, R, t in coarse[:20000]:
            cpos = sx_com_0 @ R.T + t
            if not coms or float(np.linalg.norm(np.array(coms) - cpos[None, :], axis=-1).min()) >= 1.4:
                div_coarse.append((sc, R, t))
                coms.append(cpos)
                if len(div_coarse) >= 1600:
                    break

        scored = []
        for _, R, t in div_coarse:
            det = _evaluate_direct_dock(R, t, sw, tg_clouds, seed_bt=sb, detailed=False)
            if det["score"] > -100.0:
                scored.append((det["score"], R, t, det))
        scored.sort(key=lambda x: x[0], reverse=True)

        # Basin clustering before local SE(3) refinement
        basins = []
        for sc, R, t, det in scored:
            pose = sw["sx_ca"] @ R.T + t
            if all(float(np.sqrt(np.mean(np.sum((pose - pp) ** 2, axis=-1)))) >= 5.0 for *_, pp in basins):
                basins.append((sc, R, t, det, pose))
                if len(basins) >= max(24, n_top * 3):
                    break

        n_seed_ok = 0
        for sc0, R0, t0_v, det0, _ in basins:
            best_sc, best_R, best_t, best_det = sc0, R0, t0_v, det0
            for step_s, n_it in ((1.3, 35), (0.5, 25)):
                for _ in range(n_it):
                    drot = Rotation.from_rotvec(rng.normal(0.0, 0.055 * step_s, size=3)).as_matrix()
                    R_try = drot @ best_R
                    t_try = best_t + rng.normal(0.0, step_s, size=3)
                    d_try = _evaluate_direct_dock(R_try, t_try, sw, tg_clouds, seed_bt=sb, detailed=False)
                    if d_try["score"] > best_sc:
                        best_sc, best_R, best_t, best_det = d_try["score"], R_try, t_try, d_try
            best_det = _evaluate_direct_dock(best_R, best_t, sw, tg_clouds, seed_bt=sb, detailed=True)
            if best_det["score"] > 0.0 and best_det["y_bbcb_30"] >= 100:
                all_refined.append((best_det["score"], best_R, best_t, best_det, sname))
                n_seed_ok += 1
        print(
            f"[{sys_name}:direct-dock:{sname}] coarse={len(coarse)} detailed={len(scored)} basins={len(basins)} valid={n_seed_ok} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    all_refined.sort(key=lambda x: x[0], reverse=True)
    selected: list[tuple[float, np.ndarray, np.ndarray, dict[str, Any], str]] = []
    for item in all_refined:
        _, R, t, _, _ = item
        pose = sw["sx_ca"] @ R.T + t
        if all(float(np.sqrt(np.mean(np.sum((pose - (sw["sx_ca"] @ pR.T + pt)) ** 2, axis=-1)))) >= 4.5 for _, pR, pt, _, _ in selected):
            selected.append(item)
            if len(selected) >= n_top:
                break

    if not selected:
        raise RuntimeError(f"Direct Stage-1 docking found 0 valid Switch poses for '{sys_name}'. Try loosening focus/clash specs.")

    dock_dir = out_dir / "docked_poses"
    dock_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for d_idx, (sc, R, t, det, sname) in enumerate(selected):
        exported.append({
            "dock_idx": d_idx,
            "dock_id": f"dock{d_idx:02d}",
            "seed_name": sname,
            "R": R.tolist(),
            "t": t.tolist(),
            **det,
        })
        print(
            f"  [{sys_name}_dock{d_idx:02d}] seed={sname:16s} sc={det['score']:6.1f} | Ybbcb={det['y_bbcb_30']:3d}(res={det['y_res_30']:2d}) "
            f"| Xmin={det['x_min_tg']:4.2f}A clf={det['cleft_min_tg']:4.1f}A foc={det['focus_clear']:4.1f}A | dZone={det['d_end_zone']:4.1f}A cosF={det['cos_face_zone']:+.2f}",
            flush=True,
        )

    (out_dir / "stage1_direct_docks.json").write_text(json.dumps({"sys_name": sys_name, "docks": exported}, indent=2) + "\n")
    return exported


def _apply_common_direct_conditions(
    aa: Any,
    coi_chain: str,
    n_switch: int,
    sw: dict[str, Any],
    target_free_spec: str | None,
    hotspot_spec: str | None,
    hb_acceptor_spec: str | None,
    hb_donor_spec: str | None,
    target_buried_spec: str | None,
    dianionic_phos: bool,
    switch_face_rasa_mode: str,
    no_cys: bool,
) -> Any:
    """Apply standardized Pipeline v5 conditioning annotations to a multi-chain (Target + Switch+B_new) AtomArrayPlus."""
    import rfproteina.conditions  # noqa: F401
    from atomworks.io.transforms.atom_array import add_id_and_entity_annotations, add_iid_annotations
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from rfproteina.conditions import C_CRDGRP, C_HB, C_HOT, C_RAS, C_SEQ_PROB_CYS, HBondEnum, RasaEnum
    from rfproteina.conditions_reporting import sync_index_groups

    ensure_annotations(aa, "is_protein", "is_ligand", "is_polymer")
    for cat in list(aa.get_annotation_categories()):
        if cat.startswith(("condition_", "annotation_", "mask_")):
            aa.del_annotation(cat)

    chain_ids = np.asarray(aa.chain_id, dtype=str)
    res_ids = np.asarray(aa.res_id, dtype=int)
    res_names = np.char.upper(np.asarray(aa.res_name, dtype=str))
    atom_names = np.asarray(aa.atom_name, dtype=str)

    # Formal charges: divalent metals (+2) and optional physiological pH 7.4 dianionic phosphates (O2P/O3P = -1)
    charges = np.asarray(aa.charge, dtype=int).copy() if "charge" in aa.get_annotation_categories() else np.zeros(aa.array_length(), dtype=int)
    for m_res, m_chg in METAL_CHARGES.items():
        charges[res_names == m_res] = m_chg
    if dianionic_phos:
        m_di = np.isin(res_names, list(PHOS_RESNAMES)) & np.isin(atom_names, ["O2P", "O3P"])
        charges[m_di] = -1
    aa.set_annotation("charge", charges)

    is_coi = chain_ids == coi_chain
    is_sw = is_coi & (res_ids <= n_switch)
    is_bn = is_coi & (res_ids > n_switch)
    is_mut_face = is_sw & np.isin(res_ids, sw["mutable_face_res_ids"])
    is_cleft = is_sw & np.isin(res_ids, sw["cleft_exposed_rids"])

    # Sequence conditioning: Target + Switch fixed known; Switch mutable face + B_new FREE
    seq_fixed = (~is_bn) & (~is_mut_face)
    C_SEQ.set_annotation_from_ground_truth(aa, seq_fixed)
    if no_cys:
        cys_prob = C_SEQ_PROB_CYS.default_annotation(aa).copy()
        cys_prob[is_bn | is_mut_face] = 0.0
        C_SEQ_PROB_CYS.set_annotation(aa, cys_prob)

    # Coordinate conditioning: rigid Target (excluding target_free_spec) + Switch(1..N_sw-1) pinned in global C_CRD
    free_map = parse_chain_res_spec(target_free_spec)
    is_tg_free = _matches_chain_res(chain_ids, res_ids, free_map) if free_map else np.zeros(aa.array_length(), dtype=bool)
    fin = np.isfinite(aa.coord).all(axis=-1)
    is_bb = aa.is_protein & np.isin(atom_names, ["N", "CA", "C", "O"]) & fin
    is_tg_lig = (~is_coi) & (~aa.is_protein) & (~is_tg_free) & fin

    pinned_crd = (
        ((~is_coi) & (~is_tg_free) & is_bb)
        | is_tg_lig
        | (is_sw & (res_ids <= (n_switch - 1)) & is_bb)
    )
    C_CRD.set_annotation_from_ground_truth(aa, pinned_crd)
    C_CRDGRP.set_annotation(aa, np.where(pinned_crd, 0, -1).astype(int), on_internal_coord_mismatch="clear")

    # Atom-level Hotspots (C_HOT)
    hot_mask = np.zeros(aa.array_length(), dtype=bool)
    for ch, rid, atoms in parse_atom_spec(hotspot_spec):
        rm = (chain_ids == ch) & (res_ids == rid)
        if not rm.any():
            continue
        rn = str(res_names[rm][0])
        use_atoms = atoms or DEFAULT_HOTSPOT_ATOMS.get(rn)
        if use_atoms:
            sm = rm & np.isin(atom_names, use_atoms)
            hot_mask |= sm if sm.any() else rm
        else:
            cb_m = rm & (atom_names == "CB")
            hot_mask |= cb_m if cb_m.any() else (rm & (atom_names == "CA"))
    C_HOT.set_annotation(aa, hot_mask)

    # Atom-level H-Bond conditioning (C_HB)
    hb_arr = C_HB.default_annotation(aa).copy()
    for ch, rid, atoms in parse_atom_spec(hb_acceptor_spec):
        rm = (chain_ids == ch) & (res_ids == rid)
        if not rm.any():
            continue
        rn = str(res_names[rm][0])
        use_atoms = atoms or (PHOS_HB_ATOMS if rn in PHOS_RESNAMES else ["O"])
        hb_arr[rm & np.isin(atom_names, use_atoms)] = int(HBondEnum.ACCEPTOR)
    for ch, rid, atoms in parse_atom_spec(hb_donor_spec):
        rm = (chain_ids == ch) & (res_ids == rid)
        if not rm.any():
            continue
        use_atoms = atoms or ["N"]
        hb_arr[rm & np.isin(atom_names, use_atoms)] = int(HBondEnum.DONOR)
    C_HB.set_annotation(aa, hb_arr.astype(int))

    # Atom-level RASA conditioning (C_RAS)
    ras_arr = C_RAS.default_annotation(aa).copy()
    for ch, rid, atoms in parse_atom_spec(target_buried_spec):
        rm = (chain_ids == ch) & (res_ids == rid)
        if not rm.any():
            continue
        rn = str(res_names[rm][0])
        use_atoms = atoms or (PHOS_RASA_ATOMS if rn in PHOS_RESNAMES else ["CA"])
        ras_arr[rm & np.isin(atom_names, use_atoms)] = int(RasaEnum.BURIED)

    if switch_face_rasa_mode == "light5_ca":
        face_rids = sorted(sw["mutable_face_res_ids"])
        # Pick up to 5 evenly-spaced representative CA atoms along the Switch attachment face
        if len(face_rids) > 5:
            idx5 = np.linspace(0, len(face_rids) - 1, 5).round().astype(int)
            face5 = [face_rids[i] for i in idx5]
        else:
            face5 = face_rids
        ras_arr[is_sw & np.isin(res_ids, face5) & (atom_names == "CA")] = int(RasaEnum.BURIED)
    elif switch_face_rasa_mode == "full_bb":
        ras_arr[is_mut_face & np.isin(atom_names, ["N", "CA", "C", "O"])] = int(RasaEnum.BURIED)
    ras_arr[is_cleft] = int(RasaEnum.EXPOSED)
    C_RAS.set_annotation(aa, ras_arr.astype(int))

    C_IDX.set_annotation(aa, np.ones(aa.array_length(), dtype=bool))
    aa = add_id_and_entity_annotations(aa, overwrite=True)
    aa = add_iid_annotations(aa, overwrite=True)
    sync_index_groups(aa, preserve_manual_edits=False)
    return aa


def build_denovo_annotated_cifs(
    sys_name: str,
    target_path: Path,
    switch_x_pdb: Path,
    switch_chain: str,
    sw: dict[str, Any],
    docks: list[dict[str, Any]],
    binder_lengths: list[str],
    out_dir: Path,
    target_keep_spec: str | None = None,
    target_free_spec: str | None = None,
    hotspot_spec: str | None = None,
    hb_acceptor_spec: str | None = None,
    hb_donor_spec: str | None = None,
    target_buried_spec: str | None = None,
    dianionic_phos: bool = True,
    switch_face_rasa_mode: str = "light5_ca",
    no_cys: bool = True,
) -> tuple[Path, str]:
    """Build round-trip validated multi-chain annotated CIFs (Target + Switch + expandable B_new) + Hydra manifest."""
    import rfproteina.conditions  # noqa: F401
    from atomworks.io import parse
    from atomworks.io.transforms.atom_array import add_id_and_entity_annotations, add_iid_annotations
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus, concatenate_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from rfproteina.conditions_reporting import (
        check_index_group_molecule_consistency,
        check_index_group_res_id_gaps,
        run_pipeline_validation,
        sync_index_groups,
    )
    from rfproteina.utils.expandable_segments import insert_expandable_segment
    from rfproteina.utils.parse_presets import ANNOTATED_CIF, DISTILLATION

    cif_dir = out_dir / "annotated_cifs"
    cif_dir.mkdir(parents=True, exist_ok=True)

    # Convert Switch State-X to clean mmCIF once so atomworks DISTILLATION parser handles both PDB & CIF identically
    sw_raw = strip_hydrogens(load_structure_any(switch_x_pdb))
    sw_raw = sw_raw[(sw_raw.chain_id == switch_chain) & struc.filter_amino_acids(sw_raw)].copy()
    sw_old_rids = sorted(set(int(r) for r in sw_raw.res_id))
    sw_rmap = {old: i + 1 for i, old in enumerate(sw_old_rids)}
    sw_raw.res_id = np.array([sw_rmap[int(r)] for r in sw_raw.res_id], dtype=int)
    sw_clean_cif = out_dir / "_switch_x_clean.cif"
    cf_sw = CIFFile()
    set_structure(cf_sw, sw_raw)
    cf_sw.write(str(sw_clean_cif))

    tg_aa = as_atom_array_plus(parse(str(target_path), config=DISTILLATION)["assemblies"]["1"][0])
    ensure_annotations(tg_aa, "is_protein", "is_ligand", "is_polymer")
    if "auth_seq_id" in tg_aa.get_annotation_categories():
        tg_aa.res_id = np.asarray(tg_aa.auth_seq_id, dtype=int)
    keep_map = parse_chain_res_spec(target_keep_spec)
    if keep_map:
        km = _matches_chain_res(np.asarray(tg_aa.chain_id, dtype=str), np.asarray(tg_aa.res_id, dtype=int), keep_map)
        tg_aa = tg_aa[km].copy()

    tg_chains = list(dict.fromkeys(np.asarray(tg_aa.chain_id, dtype=str).tolist()))
    coi_chain = _choose_coi_chain_id(tg_chains, preferred="E")
    n_switch = int(sw["n_switch"])

    sw_aa_base = as_atom_array_plus(parse(str(sw_clean_cif), config=DISTILLATION)["assemblies"]["1"][0])
    ensure_annotations(sw_aa_base, "is_protein", "is_ligand", "is_polymer")
    sw_aa_base.chain_id[:] = coi_chain
    sw_ca_base = sw_aa_base[sw_aa_base.atom_name == "CA"].coord.astype(np.float64)
    r_orig, t_orig = kabsch(sw_ca_base, sw["sx_ca"])

    checks = (run_pipeline_validation, check_index_group_res_id_gaps, check_index_group_molecule_consistency)
    manifest_lines = []

    for d in docks:
        did = d["dock_id"]
        R = np.asarray(d["R"], dtype=np.float64)
        t = np.asarray(d["t"], dtype=np.float64)

        sw_d = sw_aa_base.copy()
        sw_in_sx = sw_d.coord.astype(np.float64) @ r_orig.T + t_orig
        sw_d.coord = (sw_in_sx @ R.T + t).astype(np.float32)

        # Harmonize annotations before concatenation
        t_cp = tg_aa.copy()
        t_cats = set(t_cp.get_annotation_categories())
        s_cats = set(sw_d.get_annotation_categories())
        for c in list(t_cats - s_cats):
            t_cp.del_annotation(c)
        for c in list(s_cats - t_cats):
            sw_d.del_annotation(c)
        comb = concatenate_atom_array_plus([t_cp, sw_d])
        comb = add_id_and_entity_annotations(comb, overwrite=True)
        comb = add_iid_annotations(comb, overwrite=True)
        sync_index_groups(comb, preserve_manual_edits=False)

        for rng_str in binder_lengths:
            lo_s, hi_s = rng_str.split("-")
            lo_l, hi_l = int(lo_s), int(hi_s)
            lbl = f"len{lo_l}_{hi_l}"
            spec_name = f"{sys_name}_{did}_{lbl}"

            # Insert expandable C-terminal binder segment after Switch res N_sw
            exp_aa = insert_expandable_segment(
                comb.copy(),
                chain_iid=f"{coi_chain}_1",
                after_res_id=n_switch,
                min_length=lo_l,
                max_length=hi_l,
            )
            exp_aa = _apply_common_direct_conditions(
                exp_aa,
                coi_chain=coi_chain,
                n_switch=n_switch,
                sw=sw,
                target_free_spec=target_free_spec,
                hotspot_spec=hotspot_spec,
                hb_acceptor_spec=hb_acceptor_spec,
                hb_donor_spec=hb_donor_spec,
                target_buried_spec=target_buried_spec,
                dianionic_phos=dianionic_phos,
                switch_face_rasa_mode=switch_face_rasa_mode,
                no_cys=no_cys,
            )

            viols = [msg for chk in checks for msg in chk(exp_aa)]
            if viols:
                raise ValueError(f"{spec_name}: Pre-save validation failed:\n" + "\n".join(viols))

            out_cif = cif_dir / f"{spec_name}.cif"
            to_cif_file(exp_aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
            reloaded = as_atom_array_plus(parse(str(out_cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
            viols2 = [msg for chk in checks for msg in chk(reloaded)]
            if viols2:
                raise ValueError(f"{spec_name}: Round-trip validation failed:\n" + "\n".join(viols2))

            manifest_lines.append(f"{spec_name}:\n  input: {out_cif.resolve()}\n")

    manifest_yaml = out_dir / f"{sys_name}_direct_inputs.yaml"
    manifest_yaml.write_text("\n".join(manifest_lines))
    print(
        f"[DIRECT-PREP] Built {len(manifest_lines)} round-trip validated annotated CIFs (COI={coi_chain}) -> {manifest_yaml}",
        flush=True,
    )
    return manifest_yaml, coi_chain


def build_partial_diffusion_cifs(
    parents: list[dict[str, Any]],
    coi_chain: str,
    n_switch: int,
    sw: dict[str, Any],
    out_dir: Path,
    target_free_spec: str | None = None,
    pd_hotspot_spec: str | None = None,
    hb_acceptor_spec: str | None = None,
    hb_donor_spec: str | None = None,
    target_buried_spec: str | None = None,
    dianionic_phos: bool = True,
    switch_face_rasa_mode: str = "light5_ca",
    no_cys: bool = True,
) -> Path:
    """Build Stage-2.5 decoupled partial-diffusion CIFs from AF3-refolded Stage-2 hits (intact continuous coords!)."""
    import rfproteina.conditions  # noqa: F401
    from atomworks.io import parse
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from rfproteina.conditions_reporting import (
        check_index_group_molecule_consistency,
        check_index_group_res_id_gaps,
        run_pipeline_validation,
    )
    from rfproteina.utils.parse_presets import ANNOTATED_CIF

    pd_dir = out_dir / "pd_inputs"
    pd_dir.mkdir(parents=True, exist_ok=True)
    checks = (run_pipeline_validation, check_index_group_res_id_gaps, check_index_group_molecule_consistency)
    manifest_lines = []

    for idx, p in enumerate(parents):
        pname = p.get("parent_name") or f"pd_{idx:02d}_{Path(p['af3_refolded_cif']).stem}"
        af3_cif = Path(p["af3_refolded_cif"])
        aa = as_atom_array_plus(parse(str(af3_cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
        aa = _apply_common_direct_conditions(
            aa,
            coi_chain=coi_chain,
            n_switch=n_switch,
            sw=sw,
            target_free_spec=target_free_spec,
            hotspot_spec=pd_hotspot_spec,
            hb_acceptor_spec=hb_acceptor_spec,
            hb_donor_spec=hb_donor_spec,
            target_buried_spec=target_buried_spec,
            dianionic_phos=dianionic_phos,
            switch_face_rasa_mode=switch_face_rasa_mode,
            no_cys=no_cys,
        )
        viols = [msg for chk in checks for msg in chk(aa)]
        if viols:
            raise ValueError(f"{pname}: PD pre-save validation failed:\n" + "\n".join(viols))

        out_cif = pd_dir / f"{pname}.cif"
        to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
        reloaded = as_atom_array_plus(parse(str(out_cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
        viols2 = [msg for chk in checks for msg in chk(reloaded)]
        if viols2:
            raise ValueError(f"{pname}: PD round-trip validation failed:\n" + "\n".join(viols2))

        manifest_lines.append(f"{pname}:\n  input: {out_cif.resolve()}\n")
        print(f"  [PD-PREP] {out_cif.name} validated (from {af3_cif.name})", flush=True)

    manifest_yaml = pd_dir / "pd_inputs.yaml"
    manifest_yaml.write_text("\n".join(manifest_lines))
    return manifest_yaml
