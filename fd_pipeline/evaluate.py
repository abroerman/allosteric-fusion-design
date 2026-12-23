"""Portable structural evaluator for facilitated-dissociation fusion designs (Monomer-Host & Two-Chain)."""
from __future__ import annotations

import csv
from pathlib import Path

import biotite.structure as struc
import numpy as np
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFFile, get_structure


def kabsch_rmsd(ref: np.ndarray, mob: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    rc = ref.mean(axis=0, keepdims=True)
    mc = mob.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd((ref - rc).T @ (mob - mc))
    v = vt.T
    d = np.ones(3)
    if np.linalg.det(v @ u.T) < 0:
        d[2] = -1.0
    r = v @ np.diag(d) @ u.T
    t = mc - rc @ r.T
    al = ref @ r.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((al - mob) ** 2, axis=-1))))
    return r, t, rmsd


def load_heavy(path: Path) -> struc.AtomArray:
    if path.suffix.lower() == ".pdb":
        aa = PDBFile.read(str(path)).get_structure(model=1)
    else:
        aa = get_structure(CIFFile.read(str(path)), model=1)
    elem = np.char.upper(aa.element.astype(str))
    return aa[(elem != "H") & (elem != "D")]


def get_chain_ca_by_order(arr: struc.AtomArray) -> tuple[np.ndarray, list[str]]:
    ca = arr[arr.atom_name == "CA"]
    return ca.coord.astype(np.float64), [str(r) for r in ca.res_name]


def helix_fraction(ca: np.ndarray) -> float:
    n = len(ca)
    if n < 5:
        return 0.0
    is_hel = np.zeros(n, dtype=bool)
    for i in range(n - 4):
        d3 = np.linalg.norm(ca[i + 3] - ca[i])
        d4 = np.linalg.norm(ca[i + 4] - ca[i])
        if 4.6 <= d3 <= 5.8 and 5.6 <= d4 <= 7.0:
            is_hel[i : i + 5] = True
    return float(is_hel.mean())


def heavy_contacts_nonlocal(arr: struc.AtomArray, r1: list[int], r2: list[int], cut: float = 4.5, min_sep: int = 3) -> int:
    m1 = np.isin(arr.res_id, r1)
    m2 = np.isin(arr.res_id, r2)
    if not m1.any() or not m2.any():
        return 0
    c1, id1 = arr.coord[m1], arr.res_id[m1]
    c2, id2 = arr.coord[m2], arr.res_id[m2]
    d = np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=-1)
    sep = np.abs(id1[:, None] - id2[None, :]) >= min_sep
    return int(((d < cut) & sep).sum())


def compute_continuous_core_metrics(
    host_aa: struc.AtomArray,
    host_ca: np.ndarray,
    host_res_ids: list[int],
    n_switch: int,
    n_fusion: int,
    anchor_start_0idx: int,
) -> dict[str, float | int]:
    """Compute cross-sectional min-cut (heavy <4.5 A, |i-j|>=4), Fiedler lambda_2, direct Anc-Bn, and bridge res."""
    sub_res_ids = host_res_ids[anchor_start_0idx:]
    sub_ca = host_ca[anchor_start_0idx:]
    m = len(sub_res_ids)
    n_anc = n_switch - anchor_start_0idx
    res_id_to_sub = {rid: idx for idx, rid in enumerate(sub_res_ids)}

    sub_atoms = host_aa[np.isin(host_aa.res_id, sub_res_ids)]
    atom_sub_idx = np.array([res_id_to_sub[int(r)] for r in sub_atoms.res_id], dtype=int)
    coords = sub_atoms.coord

    d_ca = np.linalg.norm(sub_ca[:, None, :] - sub_ca[None, :, :], axis=-1)
    res_atoms_list = [coords[atom_sub_idx == i] for i in range(m)]
    h45 = np.zeros((m, m), dtype=np.int32)
    h50 = np.zeros((m, m), dtype=np.int32)
    for i in range(m):
        ci = res_atoms_list[i]
        if len(ci) == 0:
            continue
        for j in np.where((np.arange(m) >= i + 4) & (d_ca[i] < 14.5))[0]:
            cj = res_atoms_list[j]
            if len(cj) == 0:
                continue
            dmin = float(np.linalg.norm(ci[:, None, :] - cj[None, :, :], axis=-1).min())
            if dmin < 5.0:
                h50[i, j] = h50[j, i] = 1
                if dmin < 4.5:
                    h45[i, j] = h45[j, i] = 1

    cuts_h = [(k + anchor_start_0idx, int(h45[:k, k:].sum())) for k in range(n_anc, n_anc + n_fusion + 1)]
    min_cut_pos, min_cut_h = min(cuts_h, key=lambda x: x[1])
    cut_k115_h, cut_kend_h = cuts_h[0][1], cuts_h[-1][1]

    idx_m = np.arange(m)
    sep_m = np.abs(idx_m[:, None] - idx_m[None, :])
    w_nl = (1.0 / (1.0 + np.exp(np.clip((d_ca - 10.0) / 1.5, -30.0, 30.0)))) * (sep_m >= 4)
    soft_mincut_ca = float(min(w_nl[:k, k:].sum() for k in range(n_anc, n_anc + n_fusion + 1)))

    deg_nl = w_nl.sum(axis=1) + 0.5
    norm_cut = float(
        min(
            float(w_nl[:k, k:].sum()) / max(min(float(deg_nl[:k].sum()), float(deg_nl[k:].sum())), 1.0)
            for k in range(n_anc, n_anc + n_fusion + 1)
        )
    )

    adj = w_nl + 0.25 * (sep_m == 1)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(adj.sum(axis=1), 1e-3))
    l_sym = np.eye(m) - (inv_sqrt_d[:, None] * adj * inv_sqrt_d[None, :])
    l_sym = 0.5 * (l_sym + l_sym.T)
    fiedler_l2 = float(np.linalg.eigvalsh(l_sym)[1])

    bn_s = n_anc + n_fusion
    dir_ab_h = int(h45[:n_anc, bn_s:].sum())
    dir_ab_ca10 = int((d_ca[:n_anc, bn_s:] < 10.0).sum())

    if n_fusion > 0:
        fus_sl = slice(n_anc, bn_s)
        bridge_h5 = int(((h50[fus_sl, :n_anc].sum(axis=1) > 0) & (h50[fus_sl, bn_s:].sum(axis=1) > 0)).sum())
        bridge_ca10 = int((((d_ca[fus_sl, :n_anc] < 10.0).sum(axis=1) > 0) & ((d_ca[fus_sl, bn_s:] < 10.0).sum(axis=1) > 0)).sum())
    else:
        bridge_h5 = bridge_ca10 = 0

    return {
        "min_cut_H": min_cut_h,
        "min_cut_pos": min_cut_pos,
        "cut_k115_H": cut_k115_h,
        "cut_kEnd_H": cut_kend_h,
        "soft_mincut_CA": round(soft_mincut_ca, 1),
        "norm_cut": round(norm_cut, 4),
        "fiedler_l2": round(fiedler_l2, 4),
        "dir_ab_H": dir_ab_h,
        "dir_ab_CA10": dir_ab_ca10,
        "bridge_H5": bridge_h5,
        "bridge_CA10": bridge_ca10,
    }


def evaluate_run_directory(
    samples_dir: Path,
    scfg: dict,
    switch_x_pdb: Path,
    switch_y_pdb: Path,
    anchor_res_ids: list[int],
    mutable_face_res_ids: list[int],
    moving_res_range: tuple[int, int] = (1, 80),
    switch_chain: str = "A",
    effector_chain: str | None = "B",
    out_csv: Path | None = None,
    penalize_effector_clash: bool = True,
) -> list[dict]:
    """Evaluate all generated CIFs in samples_dir against Switch X/Y and full Binder+Target reference."""
    n_switch = int(scfg["n_switch"])
    n_binder = int(scfg["n_binder"])
    sys_name = scfg["sys_name"]
    anchor_0idx = [r - 1 for r in anchor_res_ids]
    mut_face_0idx = [r - 1 for r in mutable_face_res_ids]
    switch_fixed_0idx = [r - 1 for r in range(1, n_switch + 1) if r not in set(mutable_face_res_ids)]

    sx_all = load_heavy(switch_x_pdb)
    sy_all = load_heavy(switch_y_pdb)
    sx_a = sx_all[(sx_all.chain_id == switch_chain) & struc.filter_amino_acids(sx_all)]
    sy_a = sy_all[(sy_all.chain_id == switch_chain) & struc.filter_amino_acids(sy_all)]
    sy_eff = sy_all[sy_all.chain_id == effector_chain] if effector_chain else sy_all[:0]

    sx_ca, sx_seq = get_chain_ca_by_order(sx_a)
    sy_ca, _ = get_chain_ca_by_order(sy_a)
    r_yx, t_yx, _ = kabsch_rmsd(sy_ca[anchor_0idx], sx_ca[anchor_0idx])
    sy_a_al = sy_a.copy()
    sy_a_al.coord = sy_a.coord @ r_yx.T + t_yx
    has_eff = len(sy_eff) > 0
    eff_al_coords = sy_eff.coord @ r_yx.T + t_yx if has_eff else np.zeros((0, 3))
    eff_al_bb = (
        sy_eff.coord[np.isin(sy_eff.atom_name, ["N", "CA", "C", "O"])] @ r_yx.T + t_yx
        if has_eff
        else np.zeros((0, 3))
    )
    if has_eff and len(eff_al_bb) == 0:
        eff_al_bb = eff_al_coords
    eff_al_bbcb = (
        sy_eff.coord[np.isin(sy_eff.atom_name, ["N", "CA", "C", "O", "CB"])] @ r_yx.T + t_yx
        if has_eff
        else np.zeros((0, 3))
    )
    if has_eff and len(eff_al_bbcb) == 0:
        eff_al_bbcb = eff_al_coords
    eff_al_ca = (
        sy_eff.coord[sy_eff.atom_name == "CA"] @ r_yx.T + t_yx
        if has_eff
        else np.zeros((0, 3))
    )
    if has_eff and len(eff_al_ca) == 0:
        eff_al_ca = eff_al_coords

    lo_m, hi_m = moving_res_range
    sy_mov_mask = (sy_a_al.res_id >= lo_m) & (sy_a_al.res_id <= hi_m)
    sy_mov_heavy = sy_a_al.coord[sy_mov_mask]
    sy_mov_bb = sy_a_al.coord[sy_mov_mask & np.isin(sy_a_al.atom_name, ["N", "CA", "C", "O"])]
    sy_mov_bbcb = sy_a_al.coord[sy_mov_mask & np.isin(sy_a_al.atom_name, ["N", "CA", "C", "O", "CB"])]
    sy_mov_ca = sy_a_al.coord[sy_mov_mask & (sy_a_al.atom_name == "CA")]
    if not penalize_effector_clash and has_eff:
        sy_mov_heavy = np.vstack([sy_mov_heavy, eff_al_coords]) if len(sy_mov_heavy) > 0 else eff_al_coords
        sy_mov_bb = np.vstack([sy_mov_bb, eff_al_bb]) if len(sy_mov_bb) > 0 else eff_al_bb
        sy_mov_bbcb = np.vstack([sy_mov_bbcb, eff_al_bbcb]) if len(sy_mov_bbcb) > 0 else eff_al_bbcb
        sy_mov_ca = np.vstack([sy_mov_ca, eff_al_ca]) if len(sy_mov_ca) > 0 else eff_al_ca

    raw_comb = load_heavy(Path(scfg["combined_cif"]))
    bn_ref = raw_comb[(raw_comb.chain_id == "A") & (raw_comb.res_id > n_switch)]
    tg_ref = raw_comb[raw_comb.chain_id == "B"]
    bn_ref_ca, bn_ref_seq = get_chain_ca_by_order(bn_ref)
    tg_ref_ca, _ = get_chain_ca_by_order(tg_ref)
    if len(tg_ref_ca) == 0:
        tg_ref_ca = tg_ref.coord.astype(np.float64)
    tg_ref_heavy = tg_ref.coord.astype(np.float64)
    tg_ref_bb = tg_ref.coord[np.isin(tg_ref.atom_name, ["N", "CA", "C", "O"])].astype(np.float64)
    tg_ref_bbcb = tg_ref.coord[np.isin(tg_ref.atom_name, ["N", "CA", "C", "O", "CB"])].astype(np.float64)
    if len(tg_ref_bb) == 0:
        tg_ref_bb = tg_ref_heavy
    if len(tg_ref_bbcb) == 0:
        tg_ref_bbcb = tg_ref_heavy
    bn_fixed_0idx = [r - 1 for r in scfg["binder_fixed_renum"]]

    cif_files = sorted(
        p for p in samples_dir.rglob("*")
        if p.is_file() and p.name.endswith(".cif") and "trajectory" not in p.name
    )

    rows = []
    for cif in cif_files:
        aa = load_heavy(cif)
        chains = []
        for ch in aa.chain_id:
            s = str(ch)
            if s not in chains:
                chains.append(s)
        if not chains:
            continue
        host_aa = aa[(aa.chain_id == chains[0]) & struc.filter_amino_acids(aa)]
        tgt_aa = aa[aa.chain_id == chains[1]] if len(chains) >= 2 else None

        host_res_ids = sorted(set(int(r) for r in host_aa.res_id))
        n_host = len(host_res_ids)
        n_fusion = n_host - n_switch - n_binder
        if n_fusion < 0:
            continue

        sw_res_ids = host_res_ids[:n_switch]
        fus_res_ids = host_res_ids[n_switch : n_switch + n_fusion]
        bn_res_ids = host_res_ids[n_switch + n_fusion :]
        face_res_ids = [sw_res_ids[i] for i in mut_face_0idx]

        host_ca, host_seq = get_chain_ca_by_order(host_aa)
        if len(host_ca) != n_host:
            continue

        sw_ca_gen = host_ca[:n_switch]
        fus_ca_gen = host_ca[n_switch : n_switch + n_fusion]
        bn_ca_gen = host_ca[n_switch + n_fusion :]

        r_sw, t_sw, anchor_rmsd = kabsch_rmsd(sx_ca[anchor_0idx], sw_ca_gen[anchor_0idx])
        switch_x_rmsd = float(np.sqrt(np.mean(np.sum((sx_ca @ r_sw.T + t_sw - sw_ca_gen) ** 2, axis=-1))))

        if tgt_aa is not None:
            tgt_ca, _ = get_chain_ca_by_order(tgt_aa)
            bt_ref = np.concatenate([bn_ref_ca, tg_ref_ca], axis=0)
            bt_gen = np.concatenate([bn_ca_gen, tgt_ca], axis=0)
            bt_rmsd = kabsch_rmsd(bt_ref, bt_gen)[2] if len(bt_ref) == len(bt_gen) else float("nan")
            tgt_heavy = tgt_aa.coord.astype(np.float64)
            tgt_bb = tgt_aa.coord[np.isin(tgt_aa.atom_name, ["N", "CA", "C", "O"])].astype(np.float64)
            tgt_bbcb = tgt_aa.coord[np.isin(tgt_aa.atom_name, ["N", "CA", "C", "O", "CB"])].astype(np.float64)
            if len(tgt_bbcb) == 0:
                tgt_bbcb = tgt_heavy
        else:
            r_bt, t_bt, bt_rmsd = kabsch_rmsd(bn_ref_ca, bn_ca_gen)
            tgt_ca = tg_ref_ca @ r_bt.T + t_bt
            tgt_heavy = tg_ref_heavy @ r_bt.T + t_bt
            tgt_bb = tg_ref_bb @ r_bt.T + t_bt
            tgt_bbcb = tg_ref_bbcb @ r_bt.T + t_bt

        sy_mov_heavy_gen = sy_mov_heavy @ r_sw.T + t_sw
        sy_mov_bb_gen = sy_mov_bb @ r_sw.T + t_sw
        sy_mov_bbcb_gen = sy_mov_bbcb @ r_sw.T + t_sw
        sy_mov_ca_gen = sy_mov_ca @ r_sw.T + t_sw

        sw_fus_mask = np.isin(host_aa.res_id, sw_res_ids + fus_res_ids)
        sw_fus_bbcb_mask = sw_fus_mask & np.isin(host_aa.atom_name, ["N", "CA", "C", "O", "CB"])
        fus_mask = np.isin(host_aa.res_id, fus_res_ids)
        bn_mask = np.isin(host_aa.res_id, bn_res_ids)

        state_x_clashes = int((np.linalg.norm(host_aa.coord[sw_fus_mask][:, None, :] - tgt_heavy[None, :, :], axis=-1) < 2.5).sum())
        d_x_bbcb = np.linalg.norm(host_aa.coord[sw_fus_bbcb_mask][:, None, :] - tgt_bbcb[None, :, :], axis=-1)
        x_min_bbcb_A = float(d_x_bbcb.min())
        state_x_bbcb_25 = int((d_x_bbcb < 2.5).sum())
        state_x_bbcb_30 = int((d_x_bbcb < 3.0).sum())
        d_y_heavy = np.linalg.norm(sy_mov_heavy_gen[:, None, :] - tgt_heavy[None, :, :], axis=-1)
        state_y_heavy_30 = int((d_y_heavy < 3.0).sum())
        state_y_heavy_25 = int((d_y_heavy < 2.5).sum())
        d_y_bb = np.linalg.norm(sy_mov_bb_gen[:, None, :] - tgt_bb[None, :, :], axis=-1)
        state_y_bb_30 = int((d_y_bb < 3.0).sum())
        state_y_bb_40 = int((d_y_bb < 4.0).sum())
        d_y_bbcb = np.linalg.norm(sy_mov_bbcb_gen[:, None, :] - tgt_bbcb[None, :, :], axis=-1)
        state_y_bbcb_30 = int((d_y_bbcb < 3.0).sum())
        d_y_ca = np.linalg.norm(sy_mov_ca_gen[:, None, :] - tgt_ca[None, :, :], axis=-1)
        state_y_ca_5 = int((d_y_ca < 5.0).sum())

        if has_eff:
            eff_heavy_gen = eff_al_coords @ r_sw.T + t_sw
            eff_bbcb_gen = eff_al_bbcb @ r_sw.T + t_sw
            state_y_eff_bbcb_30 = int((np.linalg.norm(eff_bbcb_gen[:, None, :] - tgt_bbcb[None, :, :], axis=-1) < 3.0).sum())
            cleft_partner = (
                np.concatenate([host_aa.coord[fus_mask | bn_mask], tgt_heavy], axis=0)
                if penalize_effector_clash
                else host_aa.coord[fus_mask | bn_mask]
            )
            d_eff = np.linalg.norm(cleft_partner[:, None, :] - eff_heavy_gen[None, :, :], axis=-1)
            cleft_min_dist = float(d_eff.min())
            cleft_clashes = int((d_eff < 3.0).sum())
        else:
            state_y_eff_bbcb_30 = 0
            cleft_min_dist, cleft_clashes = 99.0, 0

        fus_sw_contacts = heavy_contacts_nonlocal(host_aa, fus_res_ids, sw_res_ids)
        fus_face_contacts = heavy_contacts_nonlocal(host_aa, fus_res_ids, face_res_ids)
        fus_bn_contacts = heavy_contacts_nonlocal(host_aa, fus_res_ids, bn_res_ids)
        junc_ca = np.concatenate([sw_ca_gen[anchor_0idx], fus_ca_gen, bn_ca_gen], axis=0)
        junc_rg = float(np.sqrt(np.mean(np.sum((junc_ca - junc_ca.mean(axis=0, keepdims=True)) ** 2, axis=-1))))

        core_m = compute_continuous_core_metrics(host_aa, host_ca, host_res_ids, n_switch, n_fusion, anchor_start_0idx=anchor_0idx[0])

        sw_viol = sum(1 for i in switch_fixed_0idx if host_seq[i] != sx_seq[i])
        bn_viol = sum(1 for i in bn_fixed_0idx if host_seq[n_switch + n_fusion + i] != bn_ref_seq[i])

        rows.append({
            "design": cif.name,
            "system": sys_name,
            "fusion_len": n_fusion,
            "anchor_rmsd_A": round(anchor_rmsd, 3),
            "switch_x_rmsd_A": round(switch_x_rmsd, 3),
            "bt_rmsd_A": round(bt_rmsd, 3),
            "state_x_clash_2p5A": state_x_clashes,
            "x_min_bbcb_A": round(x_min_bbcb_A, 2),
            "state_x_bbcb_2p5A": state_x_bbcb_25,
            "state_x_bbcb_3p0A": state_x_bbcb_30,
            "state_y_heavy_3p0A": state_y_heavy_30,
            "state_y_heavy_2p5A": state_y_heavy_25,
            "state_y_bb_3p0A": state_y_bb_30,
            "state_y_bb_4p0A": state_y_bb_40,
            "state_y_bbcb_3p0A": state_y_bbcb_30,
            "state_y_eff_bbcb_3p0A": state_y_eff_bbcb_30,
            "state_y_ca_5A": state_y_ca_5,
            "cleft_min_dist_A": round(cleft_min_dist, 2),
            "cleft_clash_3p0A": cleft_clashes,
            "fusion_helix_frac": round(helix_fraction(fus_ca_gen), 2),
            "fus_sw_contacts": fus_sw_contacts,
            "fus_sw_face_contacts": fus_face_contacts,
            "fus_binder_contacts": fus_bn_contacts,
            "junction_rg_A": round(junc_rg, 2),
            **core_m,
            "seq_violations": sw_viol + bn_viol,
        })

    rows.sort(
        key=lambda r: (
            1 if (r["state_y_bbcb_3p0A"] >= 100 and r["state_x_bbcb_2p5A"] <= 4 and r["cleft_clash_3p0A"] == 0) else 0,
            r["min_cut_H"],
            r["fiedler_l2"],
        ),
        reverse=True,
    )
    out_csv = out_csv or (samples_dir.parent / "evaluation_summary.csv")
    if rows:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        hdr = f"{'design':38s} {'fus':>3s} {'Xcl':>3s} {'Yh3':>4s} {'Ybb':>4s} {'clf':>4s} {'hel':>4s} {'minC':>4s} {'kEnd':>4s} {'l2':>5s} {'dAB':>3s} {'Rg':>4s}"
        print(f"\nWrote {len(rows)} rows to {out_csv}\n{hdr}\n" + "-" * len(hdr))
        for r in rows[:25]:
            print(
                f"{r['design'][:38]:38s} {r['fusion_len']:3d} {r['state_x_clash_2p5A']:3d} "
                f"{r['state_y_heavy_3p0A']:4d} {r['state_y_bb_3p0A']:4d} {r['cleft_min_dist_A']:4.1f} "
                f"{r['fusion_helix_frac']:4.2f} {r['min_cut_H']:4d} {r['cut_kEnd_H']:4d} "
                f"{r['fiedler_l2']:5.3f} {r['dir_ab_H']:3d} {r['junction_rg_A']:4.1f}"
            )
    return rows
