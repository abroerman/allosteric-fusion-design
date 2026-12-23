"""Stage-0 complex preparation and Stage-1 fusion-aware seam-aligned rigid SE(3) docking.

100% portable: takes any conformational switch (State X + State Y/effector PDB/CIF) and
any drop-in binder-target complex (Chain A = Binder, Chain B = Target).
"""
from __future__ import annotations

import math
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import biotite.structure as struc
import numpy as np
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFFile, get_structure, set_structure
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

MAX_ASA = {
    "ALA": 121.0, "ARG": 265.0, "ASN": 187.0, "ASP": 187.0, "CYS": 148.0,
    "GLN": 214.0, "GLU": 214.0, "GLY": 97.0,  "HIS": 216.0, "ILE": 195.0,
    "LEU": 191.0, "LYS": 230.0, "MET": 203.0, "PHE": 228.0, "PRO": 154.0,
    "SER": 143.0, "THR": 163.0, "TRP": 264.0, "TYR": 255.0, "VAL": 165.0,
}


def compress_ranges(res_ids: list[int]) -> str:
    if not res_ids:
        return "[]"
    ids = sorted(set(int(r) for r in res_ids))
    parts = []
    start = prev = ids[0]
    for r in ids[1:]:
        if r == prev + 1:
            prev = r
        else:
            parts.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = r
    parts.append(f"{start}-{prev}" if start != prev else f"{start}")
    return "[" + ", ".join(parts) + "]"


def parse_res_spec(spec: str) -> list[int]:
    """Parse '81-115' or '82,86,89,93,101-102' into sorted 1-based ints."""
    out: list[int] = []
    for tok in spec.replace(" ", "").split(","):
        if not tok:
            continue
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(tok))
    return sorted(set(out))


def load_structure_any(path: Path) -> struc.AtomArray:
    if path.suffix.lower() in (".cif", ".mmcif"):
        return get_structure(CIFFile.read(str(path)), model=1)
    return PDBFile.read(str(path)).get_structure(model=1)


def strip_hydrogens(arr: struc.AtomArray) -> struc.AtomArray:
    el = np.char.upper(arr.element.astype(str))
    return arr[(el != "H") & (el != "D")]


def kabsch(ref: np.ndarray, mob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rc, mc = ref.mean(0, keepdims=True), mob.mean(0, keepdims=True)
    u, _, vt = np.linalg.svd((ref - rc).T @ (mob - mc))
    v = vt.T
    d = np.ones(3)
    if np.linalg.det(v @ u.T) < 0:
        d[2] = -1.0
    r = v @ np.diag(d) @ u.T
    t = (mc - rc @ r.T)[0]
    return r, t


def uniform_so3_rotations(n: int = 2000) -> np.ndarray:
    phi = math.sqrt(2.0)
    psi = 1.533751168755204288118041
    qs = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        s = i + 0.5
        t = s / n
        d = 2.0 * math.pi * s
        r = math.sqrt(t)
        R = math.sqrt(1.0 - t)
        qs[i] = [r * math.sin(d / phi), r * math.cos(d / phi), R * math.sin(d / psi), R * math.cos(d / psi)]
    return Rotation.from_quat(qs).as_matrix()


def load_switch_data(
    switch_x_pdb: Path,
    switch_y_pdb: Path,
    anchor_res_ids: list[int],
    mutable_face_res_ids: list[int],
    moving_res_range: tuple[int, int] = (1, 80),
    switch_chain: str = "A",
    effector_chain: str | None = "B",
    min_dist_from_x_ang: float = 4.0,
    penalize_effector_clash: bool = True,
) -> dict:
    """Load Switch State X + State Y (aligned on anchor) and auto-derive V_Y clash core and effector cleft."""
    sx_all = strip_hydrogens(load_structure_any(switch_x_pdb))
    sy_all = strip_hydrogens(load_structure_any(switch_y_pdb))

    sx = sx_all[(sx_all.chain_id == switch_chain) & struc.filter_amino_acids(sx_all)]
    sy_a = sy_all[(sy_all.chain_id == switch_chain) & struc.filter_amino_acids(sy_all)]
    sy_eff = sy_all[sy_all.chain_id == effector_chain] if effector_chain else sy_all[:0]

    sx_rids = sorted(set(int(r) for r in sx.res_id))
    sy_rids = sorted(set(int(r) for r in sy_a.res_id))
    r2i_x = {r: i for i, r in enumerate(sx_rids)}
    r2i_y = {r: i for i, r in enumerate(sy_rids)}

    sx_ca = sx[sx.atom_name == "CA"].coord.astype(np.float64)
    sy_ca = sy_a[sy_a.atom_name == "CA"].coord.astype(np.float64)
    anc_x_0 = np.array([r2i_x[r] for r in anchor_res_ids], dtype=int)
    anc_y_0 = np.array([r2i_y[r] for r in anchor_res_ids], dtype=int)
    r_yx, t_yx = kabsch(sy_ca[anc_y_0], sx_ca[anc_x_0])

    sy_a_al = sy_a.copy()
    sy_a_al.coord = sy_a.coord @ r_yx.T + t_yx
    sy_eff_al = sy_eff.copy()
    if len(sy_eff_al) > 0:
        sy_eff_al.coord = sy_eff.coord @ r_yx.T + t_yx

    sy_ca_al = sy_ca @ r_yx.T + t_yx
    lo_m, hi_m = moving_res_range
    mov_rids = [r for r in sy_rids if lo_m <= r <= hi_m]
    mov_0 = np.array([r2i_y[r] for r in mov_rids], dtype=int)
    d_mov_to_x = np.linalg.norm(sy_ca_al[mov_0][:, None, :] - sx.coord[None, :, :], axis=-1).min(axis=1)
    vy_core_mask = d_mov_to_x > min_dist_from_x_ang
    vy_core_rids = [r for r, k in zip(mov_rids, vy_core_mask) if k]
    vy_core_ca = sy_ca_al[mov_0[vy_core_mask]]
    if len(vy_core_ca) == 0 and (penalize_effector_clash or len(sy_eff_al) == 0):
        raise ValueError(f"No State-Y moving residues found > {min_dist_from_x_ang} A from State X.")

    face_0 = np.array([r2i_x[r] for r in mutable_face_res_ids], dtype=int)
    # Earlier-half of attachment face (H3 for AS1) kept unpinched so fusion helices pack cleanly across full face
    split_h3 = max(1, min(4, len(face_0) // 2))
    h3_0 = face_0[:split_h3]

    anc_com = sx_ca[anc_x_0].mean(0)
    face_com = sx_ca[face_0].mean(0)
    face_normal = face_com - anc_com
    face_normal /= max(float(np.linalg.norm(face_normal)), 1e-8)

    # C-terminal helix/segment exit axis (last ~15 residues up to N_sw - 1)
    ct_end = len(sx_ca) - 2
    ct_start = max(anc_x_0[0], ct_end - 14)
    cterm_axis = sx_ca[ct_end] - sx_ca[ct_start]
    cterm_axis /= max(float(np.linalg.norm(cterm_axis)), 1e-8)

    sy_mov_mask = (sy_a_al.res_id >= lo_m) & (sy_a_al.res_id <= hi_m)
    bb_names = ["N", "CA", "C", "O"]
    bbcb_names = ["N", "CA", "C", "O", "CB"]
    sy_mov_bb = sy_a_al.coord[sy_mov_mask & np.isin(sy_a_al.atom_name, bb_names)].astype(np.float64)
    sy_mov_bbcb = sy_a_al.coord[sy_mov_mask & np.isin(sy_a_al.atom_name, bbcb_names)].astype(np.float64)
    if len(sy_mov_bbcb) == 0:
        sy_mov_bbcb = sy_mov_bb

    # Auto-derive clean effector-cleft EXPOSED residues (strictly excluding attachment face & its neighbors!)
    face_protect = set(mutable_face_res_ids)
    for r in mutable_face_res_ids:
        face_protect.update([r - 1, r + 1])
    face_protect.update([sx_rids[-2], sx_rids[-1]])
    # For AS1, also protect H3/H4 fusion-contacting neighbors (85, 92, 96) if not within 5.5 A of effector
    cleft_exposed: list[int] = []
    if len(sy_eff_al) > 0:
        eff_coords = sy_eff_al.coord
        anc_set = set(anchor_res_ids)
        for r in sx_rids:
            if r in face_protect:
                continue
            rc_y = sy_a_al.coord[sy_a_al.res_id == r]
            if len(rc_y) == 0:
                continue
            d_eff = float(np.linalg.norm(rc_y[:, None, :] - eff_coords[None, :, :], axis=-1).min())
            if (r in anc_set and d_eff <= 5.5) or (r not in anc_set and d_eff <= 6.5):
                cleft_exposed.append(r)

    eff_heavy = sy_eff_al.coord.astype(np.float64) if len(sy_eff_al) > 0 else np.zeros((0, 3), dtype=np.float64)
    eff_bb = (
        sy_eff_al.coord[np.isin(sy_eff_al.atom_name, bb_names)].astype(np.float64)
        if len(sy_eff_al) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    if len(eff_bb) == 0 and len(eff_heavy) > 0:
        eff_bb = eff_heavy  # Small-molecule effector fallback
    eff_bbcb = (
        sy_eff_al.coord[np.isin(sy_eff_al.atom_name, bbcb_names)].astype(np.float64)
        if len(sy_eff_al) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    if len(eff_bbcb) == 0 and len(eff_heavy) > 0:
        eff_bbcb = eff_heavy  # Small-molecule effector fallback
    eff_ca_arr = sy_eff_al[sy_eff_al.atom_name == "CA"].coord.astype(np.float64) if len(sy_eff_al) > 0 else np.zeros((0, 3), dtype=np.float64)
    if len(eff_ca_arr) == 0 and len(eff_heavy) > 0:
        eff_ca_arr = eff_heavy  # Small-molecule effector fallback

    sy_mov_heavy_arr = sy_a_al.coord[sy_mov_mask].astype(np.float64)
    if not penalize_effector_clash and len(eff_heavy) > 0:
        # Direct Target <-> Effector clash allowed & rewarded as productive State-Y clash volume!
        vy_core_ca = np.vstack([vy_core_ca, eff_ca_arr]) if len(vy_core_ca) > 0 else eff_ca_arr.copy()
        sy_mov_heavy_arr = np.vstack([sy_mov_heavy_arr, eff_heavy]) if len(sy_mov_heavy_arr) > 0 else eff_heavy.copy()
        sy_mov_bb = np.vstack([sy_mov_bb, eff_bb]) if len(sy_mov_bb) > 0 else eff_bb.copy()
        sy_mov_bbcb = np.vstack([sy_mov_bbcb, eff_bbcb]) if len(sy_mov_bbcb) > 0 else eff_bbcb.copy()

    sx_is_bb = np.isin(sx.atom_name, bb_names)
    sx_bb = sx.coord[sx_is_bb].astype(np.float64)
    sx_bbcb = sx.coord[np.isin(sx.atom_name, bbcb_names)].astype(np.float64)
    sx_sc = sx.coord[~sx_is_bb].astype(np.float64)
    if len(sx_sc) == 0:
        sx_sc = sx_bb

    return {
        "n_switch": len(sx_rids),
        "sx_rids": sx_rids,
        "anchor_res_ids": anchor_res_ids,
        "mutable_face_res_ids": mutable_face_res_ids,
        "vy_core_rids": vy_core_rids,
        "cleft_exposed_rids": sorted(set(cleft_exposed)),
        "penalize_effector_clash": bool(penalize_effector_clash),
        "sx_heavy": sx.coord.astype(np.float64),
        "sx_bb": sx_bb,
        "sx_bbcb": sx_bbcb,
        "sx_sc": sx_sc,
        "sx_ca": sx_ca,
        "sx_anc_ca": sx_ca[anc_x_0],
        "sx_face_ca": sx_ca[face_0],
        "sx_h3_ca": sx_ca[h3_0],
        "sx_res_end_ca": sx_ca[ct_end],
        "face_com": face_com,
        "face_normal": face_normal,
        "cterm_axis": cterm_axis,
        "sy_mov_heavy": sy_mov_heavy_arr,
        "sy_mov_bb": sy_mov_bb,
        "sy_mov_bbcb": sy_mov_bbcb,
        "vy_core_ca": vy_core_ca,
        "eff_heavy": eff_heavy,
        "eff_bb": eff_bb,
        "eff_bbcb": eff_bbcb,
        "eff_ca": eff_ca_arr,
    }


def prepare_dropin_complex(
    bt_pdb: Path,
    switch_x_pdb: Path,
    out_dir: Path,
    sys_name: str,
    switch_chain: str = "A",
    binder_chain: str = "A",
    target_chain: str = "B",
    interface_cutoff: float = 5.5,
    core_nb10_cutoff: int = 16,
) -> dict:
    """Renumber Switch (A:1..N_sw) + Binder (A:N_sw+1..N_sw+N_bn) + Target (B:1..N_tg) and detect interface/core."""
    prep_dir = out_dir / "prepared"
    prep_dir.mkdir(parents=True, exist_ok=True)

    sx = strip_hydrogens(load_structure_any(switch_x_pdb))
    sx = sx[(sx.chain_id == switch_chain) & struc.filter_amino_acids(sx)].copy()
    sx_old = sorted(set(int(r) for r in sx.res_id))
    n_switch = len(sx_old)
    sx_map = {old: idx + 1 for idx, old in enumerate(sx_old)}
    sx.chain_id[:] = "A"
    sx.res_id = np.array([sx_map[int(r)] for r in sx.res_id], dtype=sx.res_id.dtype)

    bt = strip_hydrogens(load_structure_any(bt_pdb))
    bn = bt[(bt.chain_id == binder_chain) & struc.filter_amino_acids(bt)].copy()
    tg = bt[bt.chain_id == target_chain].copy()
    if len(bn) == 0 or len(tg) == 0:
        raise ValueError(f"Expected non-empty binder chain '{binder_chain}' and target chain '{target_chain}' in {bt_pdb}")

    bn_old = sorted(set(int(r) for r in bn.res_id))
    bn_map = {old: idx + 1 for idx, old in enumerate(bn_old)}
    n_binder = len(bn_old)

    tg_old = sorted(set(int(r) for r in tg.res_id))
    tg_map = {old: idx + 1 for idx, old in enumerate(tg_old)}
    n_target = len(tg_old)

    d_bn_tg = np.linalg.norm(bn.coord[:, None, :] - tg.coord[None, :, :], axis=-1).min(axis=1)
    if_old = set(int(r) for r in bn.res_id[d_bn_tg < interface_cutoff])
    if_strict_old = set(int(r) for r in bn.res_id[d_bn_tg < 5.0])

    bn_ca = bn[bn.atom_name == "CA"]
    d_bn_ca = np.linalg.norm(bn_ca.coord[:, None, :] - bn_ca.coord[None, :, :], axis=-1)
    nb10 = (d_bn_ca <= 10.0).sum(axis=1) - 1
    core_old = set(int(bn_ca.res_id[i]) for i in range(len(bn_ca)) if nb10[i] >= core_nb10_cutoff)
    cys_old = set(int(bn_ca.res_id[i]) for i in range(len(bn_ca)) if str(bn_ca.res_name[i]).upper() == "CYS")

    fixed_old = if_old | core_old | cys_old
    binder_fixed_renum = sorted(bn_map[r] for r in fixed_old)
    binder_mutable_renum = sorted(r for r in range(1, n_binder + 1) if r not in set(binder_fixed_renum))
    binder_if_exposed_renum = sorted(bn_map[r] for r in if_strict_old)

    bn.chain_id[:] = "A"
    bn.res_id = np.array([n_switch + bn_map[int(r)] for r in bn.res_id], dtype=bn.res_id.dtype)
    tg.chain_id[:] = "B"
    tg.res_id = np.array([tg_map[int(r)] for r in tg.res_id], dtype=tg.res_id.dtype)

    combined = sx + bn + tg
    for ann, val in [("b_factor", 0.0), ("occupancy", 1.0)]:
        if ann not in combined.get_annotation_categories():
            combined.set_annotation(ann, np.full(len(combined), val, dtype=np.float32))
    comb_cif = prep_dir / f"{sys_name}_combined.cif"
    cf = CIFFile()
    set_structure(cf, combined)
    cf.write(str(comb_cif))

    return {
        "sys_name": sys_name,
        "bt_pdb": str(bt_pdb.resolve()),
        "combined_cif": str(comb_cif.resolve()),
        "n_switch": n_switch,
        "n_binder": n_binder,
        "n_target": n_target,
        "has_non_canonical_target": bool((~struc.filter_amino_acids(tg)).any()),
        "binder_fixed_renum": binder_fixed_renum,
        "binder_mutable_renum": binder_mutable_renum,
        "binder_if_exposed_renum": binder_if_exposed_renum,
    }


def load_bt_data(combined_cif: Path, n_switch: int, binder_mutable_renum: list[int]) -> dict:
    arr = strip_hydrogens(get_structure(CIFFile.read(str(combined_cif)), model=1))
    bt = arr[((arr.chain_id == "A") & (arr.res_id > n_switch)) | (arr.chain_id == "B")]
    sasa = struc.sasa(bt, probe_radius=1.4, point_number=100)

    bn = bt[bt.chain_id == "A"]
    tg = bt[bt.chain_id == "B"]
    bn_sasa = sasa[bt.chain_id == "A"]

    bn_ca = bn[bn.atom_name == "CA"].coord.astype(np.float64)
    tg_ca = tg[tg.atom_name == "CA"].coord.astype(np.float64)
    if len(tg_ca) == 0:
        tg_ca = tg.coord.astype(np.float64)
    tg_heavy = tg.coord.astype(np.float64)
    tg_is_bb = np.isin(tg.atom_name, ["N", "CA", "C", "O"])
    tg_is_bbcb = np.isin(tg.atom_name, ["N", "CA", "C", "O", "CB"])
    tg_bb = tg.coord[tg_is_bb].astype(np.float64)
    tg_bbcb = tg.coord[tg_is_bbcb].astype(np.float64)
    tg_bbcb_rids = tg.res_id[tg_is_bbcb].astype(int)
    tg_sc = tg.coord[~tg_is_bb].astype(np.float64)
    if len(tg_bb) == 0:
        tg_bb = tg_heavy
    if len(tg_bbcb) == 0:
        tg_bbcb = tg_heavy
        tg_bbcb_rids = tg.res_id.astype(int)
    if len(tg_sc) == 0:
        tg_sc = tg_heavy
    bn_heavy = bn.coord.astype(np.float64)
    bn_is_bb = np.isin(bn.atom_name, ["N", "CA", "C", "O"])
    bn_is_bbcb = np.isin(bn.atom_name, ["N", "CA", "C", "O", "CB"])
    bn_bb = bn.coord[bn_is_bb].astype(np.float64)
    bn_bbcb = bn.coord[bn_is_bbcb].astype(np.float64)
    bn_sc = bn.coord[~bn_is_bb].astype(np.float64)
    if len(bn_sc) == 0:
        bn_sc = bn_bb
    bt_heavy = bt.coord.astype(np.float64)
    bt_bbcb = np.vstack([bn_bbcb, tg_bbcb])
    bt_ca = np.vstack([bn_ca, tg_ca])

    # Binder N-terminus outward extension axis (Bn_5 -> Bn_1, pointing out of Binder fold)
    k_nt = min(4, len(bn_ca) - 1)
    bn_nterm_out = bn_ca[0] - bn_ca[k_nt]
    bn_nterm_out /= max(float(np.linalg.norm(bn_nterm_out)), 1e-8)

    mut_on_a = set(int(r) + n_switch for r in binder_mutable_renum)
    res_starts = struc.get_residue_starts(bn, add_exclusive_stop=True)
    non_if_rids, non_if_ca = [], []
    for i in range(len(res_starts) - 1):
        sl = slice(res_starts[i], res_starts[i + 1])
        sub = bn[sl]
        rid = int(sub.res_id[0])
        rname = str(sub.res_name[0]).upper()
        ca_m = sub.atom_name == "CA"
        if not ca_m.any():
            continue
        rasa = float(bn_sasa[sl].sum()) / MAX_ASA.get(rname, 180.0)
        min_d_tg = float(np.linalg.norm(sub.coord[:, None, :] - tg_heavy[None, :, :], axis=-1).min())
        if rid in mut_on_a and rname != "CYS" and rasa >= 0.18 and min_d_tg >= 6.0:
            non_if_rids.append(rid)
            non_if_ca.append(sub.coord[ca_m][0])

    if len(non_if_rids) < 6:
        # Fallback for very small binders: relax RASA/mutability slightly while staying >=5.5 A from Target
        non_if_rids, non_if_ca = [], []
        for i in range(len(res_starts) - 1):
            sl = slice(res_starts[i], res_starts[i + 1])
            sub = bn[sl]
            rid = int(sub.res_id[0])
            ca_m = sub.atom_name == "CA"
            if not ca_m.any():
                continue
            min_d_tg = float(np.linalg.norm(sub.coord[:, None, :] - tg_heavy[None, :, :], axis=-1).min())
            if min_d_tg >= 5.5:
                non_if_rids.append(rid)
                non_if_ca.append(sub.coord[ca_m][0])

    tg_sasa = sasa[bt.chain_id == "B"]
    tg_res_starts = struc.get_residue_starts(tg, add_exclusive_stop=True)
    tg_surf_ca = []
    for i in range(len(tg_res_starts) - 1):
        sl = slice(tg_res_starts[i], tg_res_starts[i + 1])
        sub = tg[sl]
        ca_m = sub.atom_name == "CA"
        if not ca_m.any():
            continue
        if float(tg_sasa[sl].sum()) > 35.0:
            ca_xyz = sub.coord[ca_m][0]
            if float(np.linalg.norm(bn_ca - ca_xyz[None, :], axis=-1).min()) > 7.5:
                tg_surf_ca.append(ca_xyz)

    return {
        "raw_arr": arr,
        "bn_heavy": bn_heavy,
        "bn_bbcb": bn_bbcb,
        "tg_heavy": tg_heavy,
        "tg_bbcb": tg_bbcb,
        "tg_bbcb_rids": tg_bbcb_rids,
        "bt_heavy": bt_heavy,
        "bt_bbcb": bt_bbcb,
        "bn_ca": bn_ca,
        "tg_ca": tg_ca,
        "bt_ca": bt_ca,
        "bn_res1_ca": bn_ca[0],
        "bn_nterm_out": bn_nterm_out,
        "bn_non_if_rids": np.array(non_if_rids, dtype=int),
        "bn_non_if_ca": np.array(non_if_ca, dtype=np.float64),
        "tg_surf_ca": np.array(tg_surf_ca, dtype=np.float64) if tg_surf_ca else tg_ca,
        "bt_heavy_tree": cKDTree(bt_heavy),
        "bt_bbcb_tree": cKDTree(bt_bbcb),
        "tg_heavy_tree": cKDTree(tg_heavy),
        "tg_bb_tree": cKDTree(tg_bb),
        "tg_bbcb_tree": cKDTree(tg_bbcb),
        "tg_sc_tree": cKDTree(tg_sc),
        "bn_heavy_tree": cKDTree(bn_heavy),
        "bn_bb_tree": cKDTree(bn_bb),
        "bn_bbcb_tree": cKDTree(bn_bbcb),
        "bn_sc_tree": cKDTree(bn_sc),
        "bn_ca_tree": cKDTree(bn_ca),
        "bt_ca_tree": cKDTree(bt_ca),
        "tg_ca_tree": cKDTree(tg_ca),
    }


def evaluate_dock_pose(R: np.ndarray, t: np.ndarray, sw: dict, bt: dict, detailed: bool = True) -> dict:
    """Score candidate SE(3) Switch pose (Pipeline v4: AS117-calibrated BB+CB clash, deep State-Y, N-term & patch)."""
    sx_bbcb = sw["sx_bbcb"] @ R.T + t
    sy_mov_heavy = sw["sy_mov_heavy"] @ R.T + t
    sy_mov_bb = sw["sy_mov_bb"] @ R.T + t
    sy_mov_bbcb = sw["sy_mov_bbcb"] @ R.T + t
    has_eff = len(sw["eff_bbcb"]) > 0
    eff_bbcb = sw["eff_bbcb"] @ R.T + t if has_eff else np.zeros((0, 3))
    anc_ca = sw["sx_anc_ca"] @ R.T + t
    face_ca = sw["sx_face_ca"] @ R.T + t
    h3_ca = sw["sx_h3_ca"] @ R.T + t
    res_end = sw["sx_res_end_ca"] @ R.T + t
    cterm_axis = sw["cterm_axis"] @ R.T

    # AS117-calibrated BB+CB (N,CA,C,O,CB) State-X clash only — distal sidechain atoms can relax away!
    # AS117_H_1 overlay: min BB+CB = 0.92 A (5 pairs <2.5A, 9 <3.0A); relaxed AS117_TH_1: min BB+CB = 2.52 A (0 <2.5A).
    d_xtg_1 = bt["tg_bbcb_tree"].query(sx_bbcb, k=1)[0]
    x_min_bbcb_tg = float(d_xtg_1.min())
    x_bbcb_tg_20 = int(sum(len(nb) for nb in bt["tg_bbcb_tree"].query_ball_point(sx_bbcb, r=2.0)))
    x_bbcb_tg_25 = int(sum(len(nb) for nb in bt["tg_bbcb_tree"].query_ball_point(sx_bbcb, r=2.5)))
    x_bbcb_tg_30 = int(sum(len(nb) for nb in bt["tg_bbcb_tree"].query_ball_point(sx_bbcb, r=3.0)))

    d_xbn_1 = bt["bn_bbcb_tree"].query(sx_bbcb, k=1)[0]
    x_min_bbcb_bn = float(d_xbn_1.min())
    x_bbcb_bn_26 = int(sum(len(nb) for nb in bt["bn_bbcb_tree"].query_ball_point(sx_bbcb, r=2.6)))

    penalize_eff = bool(sw.get("penalize_effector_clash", True))
    cleft_tree_bt = bt["bt_bbcb_tree"] if penalize_eff else bt["bn_bbcb_tree"]
    cleft_min = float(cleft_tree_bt.query(eff_bbcb, k=1)[0].min()) if has_eff else 99.0

    # State-Y clash depth on BB+CB (AS117 = 262 pairs <3.0A across 15 Target residues, 183 BB-BB, 496 heavy)
    y_bbcb_nbs = bt["tg_bbcb_tree"].query_ball_point(sy_mov_bbcb, r=3.0)
    y_bbcb_30 = int(sum(len(nb) for nb in y_bbcb_nbs))
    y_eff_bbcb_30 = int(sum(len(nb) for nb in bt["tg_bbcb_tree"].query_ball_point(eff_bbcb, r=3.0))) if has_eff else 0
    hit_tg_idx = {idx for nb in y_bbcb_nbs for idx in nb}
    y_bbcb_res_30 = len({int(bt["tg_bbcb_rids"][idx]) for idx in hit_tg_idx}) if hit_tg_idx else 0
    y_bb_30 = int(sum(len(nb) for nb in bt["tg_bb_tree"].query_ball_point(sy_mov_bb, r=3.0)))
    y_heavy_30 = int(sum(len(nb) for nb in bt["tg_heavy_tree"].query_ball_point(sy_mov_heavy, r=3.0))) if detailed else 0

    v_end_b1 = bt["bn_res1_ca"] - res_end
    d_term = float(np.linalg.norm(v_end_b1))
    cos_h4_b1 = float(np.dot(cterm_axis, v_end_b1) / max(d_term, 1e-6))
    proj_b1 = float(np.dot(cterm_axis, v_end_b1))

    d_anc_bn_mat = np.linalg.norm(anc_ca[:, None, :] - bt["bn_ca"][None, :, :], axis=-1)
    d_anc_bn_min = float(d_anc_bn_mat.min())
    dir_ab_ca10 = int((d_anc_bn_mat < 10.0).sum())
    d_h3_bn_ca = float(np.linalg.norm(h3_ca[:, None, :] - bt["bn_ca"][None, :, :], axis=-1).min())

    if not detailed:
        return {
            "x_bbcb_tg_20": x_bbcb_tg_20,
            "x_bbcb_tg_25": x_bbcb_tg_25,
            "x_bbcb_tg_30": x_bbcb_tg_30,
            "x_min_bbcb_tg": x_min_bbcb_tg,
            "x_bbcb_bn_26": x_bbcb_bn_26,
            "x_min_bbcb_bn": x_min_bbcb_bn,
            "cleft_min": cleft_min,
            "y_bbcb_30": y_bbcb_30,
            "y_bbcb_res_30": y_bbcb_res_30,
            "y_bb_30": y_bb_30,
            "d_term": d_term,
            "d_anc_bn_min": d_anc_bn_min,
            "dir_ab_ca10": dir_ab_ca10,
            "cos_h4_b1": cos_h4_b1,
        }

    bn_ni_ca = bt["bn_non_if_ca"]
    bn_ni_rids = bt["bn_non_if_rids"]
    all_tree = cKDTree(np.vstack([sx_bbcb, bt["bt_bbcb"]]))
    eff_tree = cKDTree(eff_bbcb) if has_eff else None
    face_tree = cKDTree(face_ca)
    bn_ni_tree = cKDTree(bn_ni_ca)

    d_bn_to_face = face_tree.query(bn_ni_ca, k=1)[0]
    near_bn_mask = d_bn_to_face < 24.0
    box_pts = np.vstack([face_ca, res_end[None], bt["bn_res1_ca"][None], bn_ni_ca[near_bn_mask] if near_bn_mask.any() else bn_ni_ca])
    lo, hi = box_pts.min(0) - 6.0, box_pts.max(0) + 6.0
    step = 2.0
    xs = np.arange(lo[0], hi[0] + 0.1, step)
    ys = np.arange(lo[1], hi[1] + 0.1, step)
    zs = np.arange(lo[2], hi[2] + 0.1, step)
    nx, ny, nz = len(xs), len(ys), len(zs)
    if nx * ny * nz > 140000:
        return {
            "score": -1e6, "x_bbcb_tg_20": x_bbcb_tg_20, "x_bbcb_tg_25": x_bbcb_tg_25,
            "x_bbcb_tg_30": x_bbcb_tg_30, "x_min_bbcb_tg": round(x_min_bbcb_tg, 2),
            "x_bbcb_bn_26": x_bbcb_bn_26, "x_min_bbcb_bn": round(x_min_bbcb_bn, 2),
            "cleft_min": round(cleft_min, 2), "y_bbcb_30": y_bbcb_30, "y_bbcb_res_30": y_bbcb_res_30,
            "y_heavy_30": y_heavy_30, "y_bb_30": y_bb_30, "bn_wall_rids": [],
        }

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    d_all = all_tree.query(pts, k=1)[0]
    free_mask = d_all >= 2.7
    if eff_tree is not None:
        free_mask &= eff_tree.query(pts, k=1)[0] >= 4.8

    d_face = face_tree.query(pts, k=1)[0]
    d_bn = bn_ni_tree.query(pts, k=1)[0]
    bridge_mask = free_mask & (d_face <= 12.5) & (d_bn <= 12.5)
    corridor_mask = free_mask & ((d_face <= 16.5) | (d_bn <= 16.5))

    labeled, n_comp = cc_label(bridge_mask.reshape((nx, ny, nz)))
    if n_comp > 0:
        sizes = np.bincount(labeled.ravel())[1:]
        best_c = int(np.argmax(sizes)) + 1
        main_bridge_mask = (labeled == best_c).ravel()
        n_bridge_vox = int(sizes[best_c - 1])
    else:
        main_bridge_mask = np.zeros(len(pts), dtype=bool)
        n_bridge_vox = 0
    bridge_pts = pts[main_bridge_mask]

    cos_b1_ext = -1.0
    if n_bridge_vox >= 5:
        b_com = bridge_pts.mean(0)
        v_b1_cav = b_com - bt["bn_res1_ca"]
        cos_b1_ext = float(np.dot(v_b1_cav, bt["bn_nterm_out"]) / max(float(np.linalg.norm(v_b1_cav)), 1e-6))
        b_tree = cKDTree(bridge_pts)
        sw_cov = int((b_tree.query(face_ca, k=1)[0] <= 9.5).sum())
        sw_h3_cov = int((b_tree.query(h3_ca, k=1)[0] <= 9.5).sum())
        d_bn_to_b = b_tree.query(bn_ni_ca, k=1)[0]
        bn_cov = int((d_bn_to_b <= 11.0).sum())
        bn_order = np.argsort(d_bn_to_b)
        bn_wall_rids = sorted(int(bn_ni_rids[i]) for i in bn_order[: min(18, len(bn_ni_rids))])
    else:
        sw_cov, sw_h3_cov, bn_cov, bn_wall_rids = 0, 0, 0, []

    n_placeholder_helices = 0
    best_sw_end_d, best_bn_end_d = 99.0, 99.0
    if n_bridge_vox >= 10:
        b_com = bridge_pts.mean(0)
        _, _, vt = np.linalg.svd(bridge_pts - b_com, full_matrices=False)
        cand_axes = [cterm_axis, vt[0]] + ([vt[1]] if len(vt) > 1 else [])
        rod_s = np.linspace(-9.0, 9.0, 9)[:, None]
        centers = bridge_pts[:: max(1, len(bridge_pts) // 48)]
        rod_cands = []
        for ax in cand_axes:
            ax = ax / (np.linalg.norm(ax) + 1e-8)
            for c0 in centers:
                rpts = c0[None, :] + rod_s * ax[None, :]
                if all_tree.query(rpts, k=1)[0].min() < 2.7:
                    continue
                if eff_tree is not None and eff_tree.query(rpts, k=1)[0].min() < 4.5:
                    continue
                df = face_tree.query(rpts, k=1)[0]
                db = bn_ni_tree.query(rpts, k=1)[0]
                n_sf, n_bn, n_both = int((df <= 11.5).sum()), int((db <= 11.5).sum()), int(((df <= 11.5) & (db <= 11.5)).sum())
                if (n_sf >= 4 and n_bn >= 4) or n_both >= 3:
                    d_sw_ep = min(float(np.linalg.norm(rpts[0] - res_end)), float(np.linalg.norm(rpts[-1] - res_end)))
                    d_bn_ep = min(float(np.linalg.norm(rpts[0] - bt["bn_res1_ca"])), float(np.linalg.norm(rpts[-1] - bt["bn_res1_ca"])))
                    ep_bonus = (2.5 if d_sw_ep <= 10.5 else 0.0) + (2.5 if d_bn_ep <= 10.5 else 0.0)
                    rod_cands.append((n_both * 2.0 + min(n_sf, n_bn) + ep_bonus, rpts, d_sw_ep, d_bn_ep))
        rod_cands.sort(key=lambda x: x[0], reverse=True)
        best_rods = []
        for _, rpts, d_sw_ep, d_bn_ep in rod_cands:
            if all(np.linalg.norm(rpts[:, None, :] - prev[None, :, :], axis=-1).min() >= 7.5 for prev in best_rods):
                best_rods.append(rpts)
                best_sw_end_d = min(best_sw_end_d, d_sw_ep)
                best_bn_end_d = min(best_bn_end_d, d_bn_ep)
                if len(best_rods) >= 3:
                    break
        n_placeholder_helices = len(best_rods)

    corridor_grid = corridor_mask.reshape((nx, ny, nz))

    def nearest_free(xyz):
        ijk = np.clip(np.round((xyz - lo) / step).astype(int), [0, 0, 0], [nx - 1, ny - 1, nz - 1])
        best, bd = None, 1e9
        for di in range(-4, 5):
            for dj in range(-4, 5):
                for dk in range(-4, 5):
                    ni, nj, nk = ijk[0] + di, ijk[1] + dj, ijk[2] + dk
                    if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz and corridor_grid[ni, nj, nk]:
                        d2 = di * di + dj * dj + dk * dk
                        if d2 < bd:
                            bd, best = d2, (ni, nj, nk)
        return best

    s_ijk, e_ijk = nearest_free(res_end), nearest_free(bt["bn_res1_ca"])
    bfs_dist_a = 999.0
    if s_ijk is not None and e_ijk is not None and n_bridge_vox > 0:
        vis = np.zeros((nx, ny, nz), dtype=bool)
        q = deque([(s_ijk[0], s_ijk[1], s_ijk[2], 0)])
        vis[s_ijk] = True
        while q:
            ci, cj, ck, st = q.popleft()
            if (ci, cj, ck) == e_ijk:
                bfs_dist_a = st * step
                break
            if st > 50:
                continue
            for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                ni, nj, nk = ci + di, cj + dj, ck + dk
                if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz and corridor_grid[ni, nj, nk] and not vis[ni, nj, nk]:
                    vis[ni, nj, nk] = True
                    q.append((ni, nj, nk, st + 1))

    penalty = 0.0
    if x_bbcb_tg_20 > 0:
        penalty += 120.0 * x_bbcb_tg_20
    if x_bbcb_tg_25 > 4:
        penalty += 35.0 * (x_bbcb_tg_25 - 4)
    else:
        penalty += 2.0 * x_bbcb_tg_25
    if x_bbcb_tg_30 > 12:
        penalty += 10.0 * (x_bbcb_tg_30 - 12)
    if x_bbcb_bn_26 > 0:
        penalty += 90.0 * x_bbcb_bn_26
    if cleft_min < 5.0:
        penalty += 55.0 * (5.0 - cleft_min)
    if y_bbcb_30 < 120:
        penalty += 2.2 * (120 - y_bbcb_30)
    if bfs_dist_a > 48.0:
        penalty += 30.0
    if d_term > 32.0:
        penalty += 4.0 * (d_term - 32.0)
    elif d_term < 10.0:
        penalty += 4.0 * (10.0 - d_term)
    if d_h3_bn_ca < 7.5:
        penalty += 10.0 * (7.5 - d_h3_bn_ca)
    if d_anc_bn_min > 6.8:
        penalty += 14.0 * (d_anc_bn_min - 6.8)
    elif d_anc_bn_min < 4.3:
        penalty += 12.0 * (4.3 - d_anc_bn_min)

    seam_score = min(dir_ab_ca10, 45) * 1.5 + max(0.0, 16.0 - abs(d_anc_bn_min - 5.2) * 3.5)
    back_align_score = max(0.0, min(0.80, -cos_h4_b1)) * 55.0 - max(0.0, cos_h4_b1) * 30.0
    bn_nterm_score = max(-0.5, min(0.85, cos_b1_ext)) * 30.0
    vox_score = min(n_bridge_vox, 240) * 0.24
    cov_score = min(sw_cov, len(face_ca)) * 3.5 + sw_h3_cov * 4.5 + min(bn_cov, 24) * 3.8
    helix_score = n_placeholder_helices * 16.0
    loop_conn_score = (
        (10.0 if best_sw_end_d <= 10.5 else max(0.0, 10.0 - (best_sw_end_d - 10.5) * 1.2))
        + (10.0 if best_bn_end_d <= 10.5 else max(0.0, 10.0 - (best_bn_end_d - 10.5) * 1.2))
    )
    # Balanced AS117-calibrated State-Y BB+CB clash reward (saturates slightly above AS117=262/15 at 305/17 -> max +129 pts
    # providing ~15% headroom for post-AF2 relaxation WITHOUT sacrificing Binder-seam fusionability bnCov / cosB1 / cosH4 / pHel!)
    y_score = min(y_bbcb_30, 305) * 0.30 + min(y_bbcb_res_30, 17) * 2.2
    term_bonus = max(0.0, 14.0 - abs(d_term - 19.0) * 0.5) + (12.0 if bfs_dist_a <= 38.0 else 0.0)

    total_score = (
        seam_score + back_align_score + bn_nterm_score + vox_score + cov_score
        + helix_score + loop_conn_score + y_score + term_bonus - penalty
    )
    return {
        "score": round(float(total_score), 2),
        "x_bbcb_tg_20": x_bbcb_tg_20,
        "x_bbcb_tg_25": x_bbcb_tg_25,
        "x_bbcb_tg_30": x_bbcb_tg_30,
        "x_min_bbcb_tg": round(x_min_bbcb_tg, 2),
        "x_bbcb_bn_26": x_bbcb_bn_26,
        "x_min_bbcb_bn": round(x_min_bbcb_bn, 2),
        "cleft_min": round(cleft_min, 2),
        "y_bbcb_30": y_bbcb_30,
        "y_eff_bbcb_30": y_eff_bbcb_30,
        "y_bbcb_res_30": y_bbcb_res_30,
        "y_heavy_30": y_heavy_30,
        "y_bb_30": y_bb_30,
        "n_bridge_vox": n_bridge_vox,
        "sw_cov": sw_cov,
        "sw_h3_cov": sw_h3_cov,
        "bn_cov": bn_cov,
        "n_placeholder_helices": n_placeholder_helices,
        "best_sw_end_d": round(best_sw_end_d, 1),
        "best_bn_end_d": round(best_bn_end_d, 1),
        "d_term": round(d_term, 1),
        "bfs_dist_A": round(bfs_dist_a, 1),
        "d_anc_bn_min": round(d_anc_bn_min, 2),
        "dir_ab_ca10": dir_ab_ca10,
        "d_h3_bn_ca": round(d_h3_bn_ca, 2),
        "cos_h4_b1": round(cos_h4_b1, 2),
        "cos_b1_ext": round(cos_b1_ext, 2),
        "proj_b1": round(proj_b1, 1),
        "bn_wall_rids": bn_wall_rids,
    }


def _coarse_scan_worker(args: tuple) -> list[tuple[float, np.ndarray, np.ndarray]]:
    rots_chunk, tg_seeds, sw_lite, bt_lite, seed = args
    rng = np.random.default_rng(seed)
    bt_ca_tree = cKDTree(bt_lite["bt_ca"])
    bn_ca_tree = cKDTree(bt_lite["bn_ca"])
    tg_ca_tree = cKDTree(bt_lite["tg_ca"])

    vy_com_local = sw_lite["vy_core_ca"].mean(0)
    sx_ca_local, anc_ca_local = sw_lite["sx_ca"], sw_lite["sx_anc_ca"]
    vy_local, eff_ca_local = sw_lite["vy_core_ca"], sw_lite["eff_ca"]
    has_eff = len(eff_ca_local) > 0
    penalize_eff = bool(sw_lite.get("penalize_effector_clash", True))
    cleft_ca_tree = bt_ca_tree if penalize_eff else bn_ca_tree
    seed_coms = [vy_com_local]
    if not penalize_eff and has_eff:
        eff_com_local = eff_ca_local.mean(0)
        if float(np.linalg.norm(eff_com_local - vy_com_local)) > 4.0:
            seed_coms.append(eff_com_local)
    face_com_local, face_norm_local = sw_lite["face_com"], sw_lite["face_normal"]
    rend_local, cterm_local = sw_lite["sx_res_end_ca"], sw_lite["cterm_axis"]
    bn_ni_com, bn_res1 = bt_lite["bn_ni_com"], bt_lite["bn_res1_ca"]

    hits = []
    for R in rots_chunk:
        sx_rot = sx_ca_local @ R.T
        anc_rot = anc_ca_local @ R.T
        vy_rot = vy_local @ R.T
        eff_rot = eff_ca_local @ R.T if has_eff else None
        fc_rot = face_com_local @ R.T
        fn_rot = face_norm_local @ R.T
        rend_rot = rend_local @ R.T
        ct_rot = cterm_local @ R.T

        for c_local in seed_coms:
            vy_c_rot = c_local @ R.T
            ts = tg_seeds - vy_c_rot[None, :] + rng.normal(0.0, 1.3, size=tg_seeds.shape)
            v_end_b1 = bn_res1[None, :] - (rend_rot[None, :] + ts)
            d_terms = np.linalg.norm(v_end_b1, axis=-1)
            cos_h4 = (v_end_b1 @ ct_rot) / np.maximum(d_terms, 1e-6)
            v_fb = bn_ni_com[None, :] - (fc_rot[None, :] + ts)
            d_fb = np.linalg.norm(v_fb, axis=-1)
            cos_f = (v_fb @ fn_rot) / np.maximum(d_fb, 1e-6)

            for j in np.where((d_terms >= 9.5) & (d_terms <= 34.0) & (d_fb <= 34.0) & (cos_f > 0.15) & (cos_h4 <= 0.25))[0]:
                t = ts[j]
                # Allow Target CA as close as 3.2 A (AS117=3.44 A) while keeping Binder CA >= 3.7 A
                if tg_ca_tree.query(sx_rot + t, k=1)[0].min() < 3.2:
                    continue
                if bn_ca_tree.query(sx_rot + t, k=1)[0].min() < 3.7:
                    continue
                if has_eff and cleft_ca_tree.query(eff_rot + t, k=1)[0].min() < 4.5:
                    continue
                y_ca_cnt = int((tg_ca_tree.query(vy_rot + t, k=1)[0] < 6.0).sum())
                if y_ca_cnt < 6:
                    continue
                d_anc_bn = bn_ca_tree.query(anc_rot + t, k=1)[0]
                min_ab = float(d_anc_bn.min())
                if min_ab > 8.5:
                    continue
                ca10 = int((d_anc_bn < 10.0).sum())
                coarse_sc = ca10 * 1.2 + (-cos_h4[j]) * 12.0 + y_ca_cnt * 2.2 - max(0.0, min_ab - 5.2) * 3.0
                hits.append((coarse_sc, R, t))
    return hits


def dock_seam_aligned(
    sys_name: str,
    scfg: dict,
    sw: dict,
    dock_cif_dir: Path,
    n_top: int = 12,
    n_rotations: int = 8000,
    n_workers: int = 4,
    seed: int = 777,
) -> list[dict]:
    """Pipeline v3 Stage-1 global SO(3) + pre-refinement basin clustering + local SE(3) refinement."""
    t0 = time.time()
    n_switch = int(scfg["n_switch"])
    bt = load_bt_data(Path(scfg["combined_cif"]), n_switch, scfg["binder_mutable_renum"])
    rots = uniform_so3_rotations(n=n_rotations)
    rng = np.random.default_rng(seed)

    tg_surf = bt["tg_surf_ca"]
    tg_com = bt["tg_ca"].mean(0)
    base_seeds = tg_surf[rng.choice(len(tg_surf), size=120, replace=False)] if len(tg_surf) > 120 else tg_surf
    out_n = base_seeds - tg_com[None, :]
    out_n = out_n / np.maximum(np.linalg.norm(out_n, axis=-1, keepdims=True), 1e-6)
    tg_seeds = np.vstack([base_seeds, base_seeds + 2.5 * out_n])

    sw_lite = {
        k: sw[k]
        for k in ("vy_core_ca", "sx_ca", "sx_anc_ca", "eff_ca", "face_com", "face_normal", "sx_res_end_ca", "cterm_axis", "penalize_effector_clash")
    }
    bt_lite = {
        "bt_ca": bt["bt_ca"],
        "bn_ca": bt["bn_ca"],
        "tg_ca": bt["tg_ca"],
        "bn_ni_com": bt["bn_non_if_ca"].mean(0),
        "bn_res1_ca": bt["bn_res1_ca"],
    }

    if n_workers > 1:
        chunks = np.array_split(rots, n_workers)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res_chunks = list(ex.map(_coarse_scan_worker, [(ch, tg_seeds, sw_lite, bt_lite, seed + i) for i, ch in enumerate(chunks)]))
        coarse_hits = [h for ch in res_chunks for h in ch]
    else:
        coarse_hits = _coarse_scan_worker((rots, tg_seeds, sw_lite, bt_lite, seed))

    coarse_hits.sort(key=lambda x: x[0], reverse=True)
    print(f"[{sys_name}] v3 Coarse scan ({n_rotations} SO(3) x {len(tg_seeds)} seeds): {len(coarse_hits)} hits in {time.time() - t0:.1f}s.", flush=True)

    # Pre-diversify top coarse poses so one basin does not saturate detailed scoring
    diverse_coarse, coarse_coms = [], []
    sx_com_0 = sw["sx_ca"].mean(0)
    for sc, R, t in coarse_hits[:25000]:
        c_pos = sx_com_0 @ R.T + t
        if len(coarse_coms) < 2000:
            if not coarse_coms or float(np.linalg.norm(np.array(coarse_coms) - c_pos[None, :], axis=-1).min()) >= 1.2:
                diverse_coarse.append((sc, R, t))
                coarse_coms.append(c_pos)
        else:
            break
    if len(diverse_coarse) < 1800:
        diverse_coarse = coarse_hits[:2000]

    scored = []
    for _, R, t in diverse_coarse[:2500]:
        fast = evaluate_dock_pose(R, t, sw, bt, detailed=False)
        if fast["x_bbcb_tg_20"] > 4 or fast["x_bbcb_bn_26"] > 4 or fast["cleft_min"] < 4.0 or fast["y_bbcb_30"] < 55:
            continue
        det = evaluate_dock_pose(R, t, sw, bt, detailed=True)
        if det["score"] > -120.0:
            scored.append((det["score"], R, t, det))
    scored.sort(key=lambda x: x[0], reverse=True)
    print(f"[{sys_name}] Detailed v4 (BB+CB) pass: {len(scored)} valid poses (top={scored[0][0] if scored else -1:.1f}). Clustering basins...", flush=True)

    # Pre-refinement topological basin clustering (RMSD >= 5.5 A OR distinct Binder patch Jaccard < 0.55)
    max_basins = max(90, int(n_top) * 5)
    basins = []
    for sc, R, t, det in scored:
        sw_pose = sw["sx_ca"] @ R.T + t
        bset = set(det["bn_wall_rids"])
        if all(
            (float(np.sqrt(np.mean(np.sum((sw_pose - ppose) ** 2, axis=-1)))) >= 5.5)
            or (len(bset & pbset) / max(1, len(bset | pbset)) < 0.55)
            for _, _, _, _, ppose, pbset in basins
        ):
            basins.append((sc, R, t, det, sw_pose, bset))
            if len(basins) >= max_basins:
                break
    print(f"[{sys_name}] Refining {len(basins)} distinct topological basins (target top {n_top})...", flush=True)

    refined = []
    for sc0, R0, t0_vec, det0, _, _ in basins:
        best_sc, best_R, best_t, best_det = sc0, R0, t0_vec, det0
        for step_scale, n_it in ((1.4, 40), (0.55, 30)):
            for _ in range(n_it):
                drot = Rotation.from_rotvec(rng.normal(0.0, 0.055 * step_scale, size=3)).as_matrix()
                R_try = drot @ best_R
                t_try = best_t + rng.normal(0.0, step_scale, size=3)
                fast = evaluate_dock_pose(R_try, t_try, sw, bt, detailed=False)
                if (
                    fast["x_bbcb_tg_20"] > max(0, best_det["x_bbcb_tg_20"])
                    or fast["x_bbcb_bn_26"] > max(0, best_det["x_bbcb_bn_26"])
                    or fast["cleft_min"] < 5.0
                    or fast["y_bbcb_30"] < 100
                ):
                    continue
                det_try = evaluate_dock_pose(R_try, t_try, sw, bt, detailed=True)
                if det_try["score"] > best_sc:
                    best_sc, best_R, best_t, best_det = det_try["score"], R_try, t_try, det_try
        if (
            best_det["x_bbcb_tg_20"] == 0
            and best_det["x_bbcb_tg_25"] <= 4
            and best_det["x_bbcb_tg_30"] <= 12
            and best_det["x_bbcb_bn_26"] == 0
            and best_det["cleft_min"] >= 5.0
            and best_det["y_bbcb_30"] >= 120
        ):
            refined.append((best_sc, best_R, best_t, best_det))

    if not refined:
        refined = [x for x in scored if x[3]["x_bbcb_tg_20"] == 0 and x[3]["x_bbcb_bn_26"] == 0] or scored[:n_top]
    refined.sort(key=lambda x: x[0], reverse=True)

    selected = []
    for sc, R, t, det in refined:
        sw_ca_pose = sw["sx_ca"] @ R.T + t
        if all(float(np.sqrt(np.mean(np.sum((sw_ca_pose - (sw["sx_ca"] @ pR.T + pt)) ** 2, axis=-1)))) >= 4.5 for _, pR, pt, _ in selected):
            selected.append((sc, R, t, det))
            if len(selected) >= n_top:
                break

    dock_cif_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    raw_arr = bt["raw_arr"]
    sw_mask = (raw_arr.chain_id == "A") & (raw_arr.res_id <= n_switch)
    r_orig, t_orig = kabsch(raw_arr[sw_mask & (raw_arr.atom_name == "CA")].coord.astype(np.float64), sw["sx_ca"])

    for d_idx, (sc, R, t, det) in enumerate(selected):
        docked = raw_arr.copy()
        sw_in_sx = docked.coord[sw_mask].astype(np.float64) @ r_orig.T + t_orig
        docked.coord[sw_mask] = (sw_in_sx @ R.T + t).astype(np.float32)

        out_cif = dock_cif_dir / f"{sys_name}_dock{d_idx:02d}.cif"
        cif = CIFFile()
        set_structure(cif, docked)
        cif.write(str(out_cif))

        exported.append({"dock_idx": d_idx, "cif_path": str(out_cif.resolve()), **det})
        eff_tag = f" Yeff={det.get('y_eff_bbcb_30', 0):3d}" if not sw.get("penalize_effector_clash", True) else ""
        print(
            f"  [{sys_name}_dock{d_idx:02d}] sc={det['score']:6.1f} | Ybbcb={det['y_bbcb_30']:3d}(res={det['y_bbcb_res_30']:2d}){eff_tag} Ybb={det['y_bb_30']:3d} Yh3={det['y_heavy_30']:3d} "
            f"| Xmin={det['x_min_bbcb_tg']:4.2f}A X25={det['x_bbcb_tg_25']} X30={det['x_bbcb_tg_30']:2d} Xbn={det['x_min_bbcb_bn']:4.2f}A clf={det['cleft_min']:4.1f} "
            f"| bnCov={det['bn_cov']:2d} cosB1={det['cos_b1_ext']:+.2f} cosH4={det['cos_h4_b1']:+.2f} "
            f"| pHel={det['n_placeholder_helices']} ep={det['best_sw_end_d']:4.1f}/{det['best_bn_end_d']:4.1f} "
            f"| dAB={det['d_anc_bn_min']:4.1f} CA10={det['dir_ab_ca10']:2d}",
            flush=True,
        )
    return exported


def compute_broad_binder_wall(
    cif_path: Path,
    n_switch: int,
    anchor_res_ids: list[int],
    k_buried: int = 18,
    min_target_dist: float = 6.5,
    min_sasa: float = 20.0,
) -> dict[str, list[int]]:
    """Select a broad surface-exposed, non-interface, non-Cys Binder patch facing the Switch seam (Pipeline v2).

    Returns Chain-A residue IDs (> n_switch) for:
      - ``broad_wall``: up to ``k_buried`` residues for ``C_RAS: BURIED``.
      - ``unlock_seq``: surface-exposed non-interface subset to unlock from ``C_SEQ`` so RFD4 can build a
        wide hydrophobic core across the Binder flank while strictly preserving Binder core (SASA < 20 A^2),
        target-interface (< 6.5 A), and Cys disulfides.
      - ``bn_if_exposed``: Binder target-interface residues (< 5.0 A to Target, disjoint from ``broad_wall``).
    """
    st = get_structure(CIFFile.read(str(cif_path)), model=1)
    el = np.char.upper(st.element.astype(str))
    st = st[(el != "H") & (el != "D")]
    sw = st[(st.chain_id == "A") & (st.res_id <= n_switch)]
    bn = st[(st.chain_id == "A") & (st.res_id > n_switch)]
    tg = st[st.chain_id == "B"]

    d_bt_atom = np.linalg.norm(bn.coord[:, None, :] - tg.coord[None, :, :], axis=-1).min(axis=1)
    bn_rids = sorted(set(int(r) for r in bn.res_id))
    d_bt_res: dict[int, float] = {}
    res_name_map: dict[int, str] = {}
    ca_map: dict[int, np.ndarray] = {}
    for r in bn_rids:
        m = bn.res_id == r
        d_bt_res[r] = float(d_bt_atom[m].min())
        res_name_map[r] = str(bn.res_name[m][0]).upper()
        ca_m = m & (bn.atom_name == "CA")
        if ca_m.any():
            ca_map[r] = bn.coord[ca_m][0]

    atom_sasa = struc.sasa(bn, vdw_radii="Single")
    res_sasa = {r: float(np.nansum(atom_sasa[bn.res_id == r])) for r in bn_rids}

    anc_set = set(int(r) for r in anchor_res_ids)
    sw_anc_ca = sw[np.isin(sw.res_id, list(anc_set)) & (sw.atom_name == "CA")].coord
    sw_end_ca = sw[(sw.res_id == n_switch) & (sw.atom_name == "CA")].coord[0]
    bn_0_ca = ca_map[min(bn_rids)]
    seam_mid = 0.5 * (sw_end_ca + bn_0_ca)

    bn_if_5 = sorted(r for r in bn_rids if d_bt_res[r] < 5.0)
    cands = []
    for r in bn_rids:
        if r not in ca_map or d_bt_res[r] < min_target_dist or res_name_map[r] == "CYS":
            continue
        if res_sasa[r] < min_sasa:
            continue
        d_anc = float(np.linalg.norm(sw_anc_ca - ca_map[r][None, :], axis=-1).min())
        d_mid = float(np.linalg.norm(seam_mid - ca_map[r]))
        cands.append((0.60 * d_anc + 0.40 * d_mid, r))
    cands.sort()
    broad_wall = [r for _, r in cands[:k_buried]]
    for j_r in (n_switch + 1, n_switch + 2):
        if j_r in d_bt_res and d_bt_res[j_r] >= 6.0 and j_r not in broad_wall:
            broad_wall.append(j_r)
    broad_wall = sorted(set(broad_wall))[:k_buried]
    wall_set = set(broad_wall)
    unlock_seq = sorted(
        r for r in broad_wall
        if res_sasa[r] >= min_sasa and d_bt_res[r] >= min_target_dist and res_name_map[r] != "CYS"
    )
    return {
        "broad_wall": broad_wall,
        "unlock_seq": unlock_seq,
        "bn_if_exposed": [r for r in bn_if_5 if r not in wall_set],
    }
