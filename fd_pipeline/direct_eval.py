"""Pipeline v5: Direct De Novo Switch-Fused Binder Evaluation, Target-Only-Templated AF3 Refolding,
Multi-State Counter-Screening, Untemplated AF2 Monomer Rigidity, & State-Y Clash Overlay Export.

Evaluates every generated multi-chain complex (Target + Switch+B_new):
  - Stage-3 State-Y clash (strictly against target clash core, with optional accessory-chain diagnostic),
    State-X BB+CB clearance against full rigid target, and BOTH BB+CB and all-heavy effector clearance.
  - Continuous-core rigidity across [Switch_Anchor + B_new] (cross-sectional min_cut_H, cut_k_splice_H,
    Fiedler lambda_2, attachment-face contacts).
  - Automatic pH-7.4 directional & strict 1-proton-per-bond non-bifurcated phosphate H-bond geometry
    (with < 2.20 A heavy-atom clash guard) whenever the target contains SEP/TPO/PTR!
  - Target-only-templated AF3 refolding (COI Switch+B_new AND flexible target_free_spec 100% untemplated;
    auto-selects Hopper triton vs Ampere/Ada cudnn flash attention!).
  - Multi-state AF3 counter-screening (arbitrary off-target / unphosphorylated / isoform / free-subunit
    states + untemplated apo monomer).
  - Untemplated AF2 monomer rigidity (reusing fd_pipeline/run_af2_pae_worker.py) + State-X vs State-Y
    conformation audit + PyMOL/ChimeraX-ready `<name>_stateY_clash_overlay.cif` export.
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import subprocess
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
from biotite.structure.io.pdbx import CIFFile, get_structure, set_structure

from .af2_validate import run_af2_predictions
from .direct_binder import (
    PHOS_HB_ATOMS,
    PHOS_RESNAMES,
    _matches_chain_res,
    parse_chain_res_spec,
)
from .dock_seam import load_structure_any, strip_hydrogens
from .evaluate import compute_continuous_core_metrics, helix_fraction, kabsch_rmsd

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Proton donor capacities & geometry for pH-7.4 directional + non-bifurcated phosphate H-bonds
DONOR_CAP: dict[tuple[str, str], int] = {
    ("ARG", "NE"): 1, ("ARG", "NH1"): 2, ("ARG", "NH2"): 2,
    ("LYS", "NZ"): 3, ("ASN", "ND2"): 2, ("GLN", "NE2"): 2,
    ("HIS", "ND1"): 1, ("HIS", "NE2"): 1, ("TRP", "NE1"): 1,
    ("SER", "OG"): 1, ("THR", "OG1"): 1, ("TYR", "OH"): 1,
}
DONOR_PARENT: dict[tuple[str, str], str] = {
    ("ARG", "NE"): "CZ", ("ARG", "NH1"): "CZ", ("ARG", "NH2"): "CZ",
    ("LYS", "NZ"): "CE", ("ASN", "ND2"): "CG", ("GLN", "NE2"): "CD",
    ("HIS", "ND1"): "CE1", ("HIS", "NE2"): "CE1", ("TRP", "NE1"): "CD1",
    ("SER", "OG"): "CB", ("THR", "OG1"): "CB", ("TYR", "OH"): "CZ",
}


def detect_af3_flash_impl() -> str:
    """Auto-select AF3 flash attention implementation: triton on Hopper (H100/H200), cudnn on Ampere/Ada."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if "H100" in out or "H200" in out:
            return "triton"
    except Exception:
        pass
    return "cudnn"


def compute_phosphate_hbonds(
    heavy: struc.AtomArray,
    coi_chain: str,
    dist_cut: float = 3.5,
    angle_cut_deg: float = 120.0,
    clash_cut: float = 2.20,
) -> dict[str, Any]:
    """Exact pH-7.4 terminal phosphate H-bond analyzer (directional pairs + 1-proton-per-bond non-bifurcated).

    Evaluates all target SEP/TPO/PTR terminal oxygens (O1P, O2P, O3P) as acceptors against COI donors
    (backbone N except PRO, plus sidechain polar/charged donors) with explicit < 2.20 A heavy-atom clash guard.
    """
    res_names = np.char.upper(np.asarray(heavy.res_name, dtype=str))
    atom_names = np.asarray(heavy.atom_name, dtype=str)
    chain_ids = np.asarray(heavy.chain_id, dtype=str)

    acc_mask = (chain_ids != coi_chain) & np.isin(res_names, list(PHOS_RESNAMES)) & np.isin(atom_names, PHOS_HB_ATOMS)
    phos_all_mask = (chain_ids != coi_chain) & np.isin(res_names, list(PHOS_RESNAMES)) & np.isin(atom_names, ["P", "O1P", "O2P", "O3P"])
    coi_mask = chain_ids == coi_chain

    if not acc_mask.any() or not coi_mask.any():
        return {
            "phos_present": False,
            "phos_min_heavy_dist_A": float("nan"),
            "phos_clash_lt2p2A": 0,
            "dir_term_3p5A_pairs": 0,
            "ind_term_3p5A_pairs": 0,
            "dir_term_3p5A_detail": "",
        }

    coi_atoms = heavy[coi_mask]
    phos_coords = heavy.coord[phos_all_mask].astype(np.float64)
    d_clash = np.linalg.norm(phos_coords[:, None, :] - coi_atoms.coord.astype(np.float64)[None, :, :], axis=-1)
    min_d = float(d_clash.min())
    n_clash = int((d_clash < clash_cut).sum())

    # Index COI atoms by (res_id, atom_name) for fast parent lookup (backbone C/CA or sidechain heavy parent)
    coi_rids = np.asarray(coi_atoms.res_id, dtype=int)
    coi_anames = np.asarray(coi_atoms.atom_name, dtype=str)
    coi_rnames = np.char.upper(np.asarray(coi_atoms.res_name, dtype=str))
    atom_lookup: dict[tuple[int, str], np.ndarray] = {
        (int(r), str(a)): xyz.astype(np.float64)
        for r, a, xyz in zip(coi_rids, coi_anames, coi_atoms.coord)
    }

    acc_atoms = heavy[acc_mask]
    pairs: list[tuple[float, float, str, tuple[int, str], int, str]] = []
    # Collect candidate directional H-bonds
    for a_xyz, a_rn, a_rid, a_an in zip(
        acc_atoms.coord.astype(np.float64),
        np.char.upper(np.asarray(acc_atoms.res_name, dtype=str)),
        np.asarray(acc_atoms.res_id, dtype=int),
        np.asarray(acc_atoms.atom_name, dtype=str),
    ):
        acc_tag = f"{a_rn}{int(a_rid)}:{a_an}"
        dists = np.linalg.norm(coi_atoms.coord.astype(np.float64) - a_xyz[None, :], axis=-1)
        for idx in np.where(dists <= dist_cut)[0]:
            d_dist = float(dists[idx])
            if d_dist < clash_cut:
                continue
            d_rn = str(coi_rnames[idx])
            d_rid = int(coi_rids[idx])
            d_an = str(coi_anames[idx])
            d_xyz = coi_atoms.coord[idx].astype(np.float64)

            if d_an == "N" and d_rn != "PRO":
                cap = 1
                ca_xyz = atom_lookup.get((d_rid, "CA"))
                prev_c = atom_lookup.get((d_rid - 1, "C"))
                if ca_xyz is None or prev_c is None:
                    continue
                v1 = (d_xyz - ca_xyz) / max(float(np.linalg.norm(d_xyz - ca_xyz)), 1e-8)
                v2 = (d_xyz - prev_c) / max(float(np.linalg.norm(d_xyz - prev_c)), 1e-8)
                h_dir = v1 + v2
                h_dir /= max(float(np.linalg.norm(h_dir)), 1e-8)
                h_pos = d_xyz + 1.01 * h_dir
                v_hd = d_xyz - h_pos
                v_ha = a_xyz - h_pos
                cos_ang = float(np.dot(v_hd, v_ha) / max(np.linalg.norm(v_hd) * np.linalg.norm(v_ha), 1e-8))
                ang = float(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))
            elif (d_rn, d_an) in DONOR_CAP:
                cap = DONOR_CAP[(d_rn, d_an)]
                p_an = DONOR_PARENT[(d_rn, d_an)]
                p_xyz = atom_lookup.get((d_rid, p_an))
                if p_xyz is None:
                    continue
                # Heavy-atom surrogate angle P-D...A >= angle_cut_deg (conservative geometric check)
                v_dp = p_xyz - d_xyz
                v_da = a_xyz - d_xyz
                cos_pda = float(np.dot(v_dp, v_da) / max(np.linalg.norm(v_dp) * np.linalg.norm(v_da), 1e-8))
                # Map P-D...A into D-H...A using tetrahedral/trigonal ideal angle (109.5/120 deg)
                pda = float(np.degrees(np.arccos(np.clip(cos_pda, -1.0, 1.0))))
                ang = min(180.0, pda + 45.0) if pda >= 75.0 else pda
            else:
                continue

            if ang >= angle_cut_deg:
                desc = f"{acc_tag}<->{coi_chain}:{d_rn}{d_rid}:{d_an}({d_dist:.2f}A,{ang:.0f}deg)"
                pairs.append((d_dist, ang, acc_tag, (d_rid, d_an), cap, desc))

    pairs.sort(key=lambda x: x[0])
    # Greedy strict 1-proton-per-bond non-bifurcated matching (shortest H-bonds first)
    used_protons: dict[tuple[int, str], int] = {}
    ind_count = 0
    for d_dist, ang, acc_tag, d_key, cap, desc in pairs:
        if used_protons.get(d_key, 0) < cap:
            used_protons[d_key] = used_protons.get(d_key, 0) + 1
            ind_count += 1

    return {
        "phos_present": True,
        "phos_min_heavy_dist_A": round(min_d, 2),
        "phos_clash_lt2p2A": n_clash,
        "dir_term_3p5A_pairs": len(pairs),
        "ind_term_3p5A_pairs": ind_count,
        "dir_term_3p5A_detail": ";".join(p[5] for p in pairs),
    }


def evaluate_direct_complex(
    arr: struc.AtomArray,
    coi_chain: str,
    sw: dict[str, Any],
    anchor_res_ids: list[int],
    mutable_face_res_ids: list[int],
    target_free_spec: str | None = None,
    target_clash_spec: str | None = None,
    prefix: str = "des_",
) -> dict[str, Any]:
    """Evaluate a single direct Switch+B_new + Target complex for Stage-3 clash, rigidity, and PTM H-bonds."""
    heavy = strip_hydrogens(arr)
    n_switch = int(sw["n_switch"])
    anchor_0 = [r - 1 for r in anchor_res_ids]
    mut_0 = [r - 1 for r in mutable_face_res_ids]
    fixed_0 = [r - 1 for r in range(1, n_switch + 1) if r not in set(mutable_face_res_ids)]

    host_aa = heavy[(heavy.chain_id == coi_chain) & struc.filter_amino_acids(heavy)]
    host_ca_arr = host_aa[host_aa.atom_name == "CA"]
    host_ca = host_ca_arr.coord.astype(np.float64)
    host_rids = [int(r) for r in host_ca_arr.res_id]
    host_seq3 = [str(r).upper() for r in host_ca_arr.res_name]
    n_host = len(host_rids)
    n_bn = n_host - n_switch
    if n_bn < 15:
        return {f"{prefix}valid": False}

    # Align Switch State-X reference onto current complex's Switch Anchor
    r_sw, t_sw, anc_rmsd = kabsch_rmsd(sw["sx_anc_ca"], host_ca[anchor_0])
    sx_al_rmsd = float(np.sqrt(np.mean(np.sum((sw["sx_ca"] @ r_sw.T + t_sw - host_ca[:n_switch]) ** 2, axis=-1))))

    seq1_all = "".join(AA3_TO_1.get(r, "X") for r in host_seq3)
    seq1_bn = seq1_all[n_switch:]
    out: dict[str, Any] = {
        f"{prefix}valid": True,
        f"{prefix}sw_anchor_rmsd_A": round(anc_rmsd, 3),
        f"{prefix}sw_x_rmsd_A": round(sx_al_rmsd, 3),
    }
    if prefix == "des_":
        out["n_host"] = n_host
        out["n_bn"] = n_bn
        out["seq_host"] = seq1_all
        out["seq_bn"] = seq1_bn
        out["n_cys_bn"] = seq1_bn.count("C")
        out["n_cys_total"] = seq1_all.count("C")
        out["sw_mut_face_seq"] = "".join(AA3_TO_1.get(host_seq3[i], "X") for i in mut_0)

    # Target masks (strictly respecting target_free_spec and target_clash_spec!)
    chain_ids = np.asarray(heavy.chain_id, dtype=str)
    res_ids = np.asarray(heavy.res_id, dtype=int)
    is_tg = chain_ids != coi_chain
    free_map = parse_chain_res_spec(target_free_spec)
    is_free = _matches_chain_res(chain_ids, res_ids, free_map) if free_map else np.zeros(len(heavy), dtype=bool)
    is_rigid = is_tg & (~is_free)
    clash_map = parse_chain_res_spec(target_clash_spec)
    is_y = (_matches_chain_res(chain_ids, res_ids, clash_map) & is_rigid) if clash_map else is_rigid
    is_y_other = is_rigid & (~is_y)

    is_bb = np.isin(heavy.atom_name, ["N", "CA", "C", "O"])
    is_bbcb = np.isin(heavy.atom_name, ["N", "CA", "C", "O", "CB"])
    prot_chs = set(chain_ids[heavy.atom_name == "CA"].tolist())
    is_nonprot = ~np.isin(chain_ids, list(prot_chs))

    y_tg_bbcb = heavy.coord[is_y & (is_bbcb | is_nonprot)].astype(np.float64)
    y_tg_bbcb_keys = [(str(c), int(r)) for c, r in zip(chain_ids[is_y & (is_bbcb | is_nonprot)], res_ids[is_y & (is_bbcb | is_nonprot)])]
    y_other_bbcb = heavy.coord[is_y_other & (is_bbcb | is_nonprot)].astype(np.float64)
    x_tg_bbcb = heavy.coord[is_rigid & (is_bbcb | is_nonprot)].astype(np.float64)
    x_tg_heavy = heavy.coord[is_rigid].astype(np.float64)

    sy_mov_bbcb_cur = sw["sy_mov_bbcb"] @ r_sw.T + t_sw
    eff_bbcb_cur = sw["eff_bbcb"] @ r_sw.T + t_sw if len(sw["eff_bbcb"]) > 0 else np.zeros((0, 3))
    eff_heavy_cur = sw["eff_heavy"] @ r_sw.T + t_sw if len(sw["eff_heavy"]) > 0 else np.zeros((0, 3))

    # 1. State-Y clash vs clash target core (+ diagnostic vs excluded rigid chains)
    if len(y_tg_bbcb) > 0:
        d_y = np.linalg.norm(sy_mov_bbcb_cur[:, None, :] - y_tg_bbcb[None, :, :], axis=-1)
        m_y3 = d_y < 3.0
        out[f"{prefix}Y_bbcb_3p0A"] = int(m_y3.sum())
        out[f"{prefix}Y_res_clashed"] = len({y_tg_bbcb_keys[j] for j in np.where(m_y3.any(axis=0))[0]})
    else:
        out[f"{prefix}Y_bbcb_3p0A"] = 0
        out[f"{prefix}Y_res_clashed"] = 0
    out[f"{prefix}Y_other_bbcb_3p0A"] = (
        int((np.linalg.norm(sy_mov_bbcb_cur[:, None, :] - y_other_bbcb[None, :, :], axis=-1) < 3.0).sum())
        if len(y_other_bbcb) > 0
        else 0
    )

    # 2. State-X clearance vs full rigid target
    sw_rids = host_rids[:n_switch]
    bn_rids = host_rids[n_switch:]
    sw_mask = np.isin(host_aa.res_id, sw_rids)
    bn_mask = np.isin(host_aa.res_id, bn_rids)
    sw_bbcb = host_aa.coord[sw_mask & np.isin(host_aa.atom_name, ["N", "CA", "C", "O", "CB"])].astype(np.float64)
    bn_heavy = host_aa.coord[bn_mask].astype(np.float64)
    bn_bbcb = host_aa.coord[bn_mask & np.isin(host_aa.atom_name, ["N", "CA", "C", "O", "CB"])].astype(np.float64)

    if len(x_tg_bbcb) > 0 and len(sw_bbcb) > 0:
        d_x = np.linalg.norm(sw_bbcb[:, None, :] - x_tg_bbcb[None, :, :], axis=-1)
        out[f"{prefix}X_min_bbcb_A"] = round(float(d_x.min()), 2)
        out[f"{prefix}X_bbcb_2p5A"] = int((d_x < 2.5).sum())
    else:
        out[f"{prefix}X_min_bbcb_A"] = float("nan")
        out[f"{prefix}X_bbcb_2p5A"] = 0

    # 3. Effector cleft clearance (BOTH BB+CB AND all-heavy!)
    penalize_eff = bool(sw.get("penalize_effector_clash", True))
    if len(eff_heavy_cur) > 0:
        d_eff_bn = float(np.linalg.norm(eff_heavy_cur[:, None, :] - bn_heavy[None, :, :], axis=-1).min())
        d_eff_bn_bbcb = float(np.linalg.norm(eff_bbcb_cur[:, None, :] - bn_bbcb[None, :, :], axis=-1).min())
        if penalize_eff and len(x_tg_heavy) > 0:
            d_eff_tg = float(np.linalg.norm(eff_heavy_cur[:, None, :] - x_tg_heavy[None, :, :], axis=-1).min())
            d_eff_tg_bbcb = float(np.linalg.norm(eff_bbcb_cur[:, None, :] - x_tg_bbcb[None, :, :], axis=-1).min())
            out[f"{prefix}cleft_min_A"] = round(min(d_eff_bn, d_eff_tg), 2)
            out[f"{prefix}cleft_min_bbcb_A"] = round(min(d_eff_bn_bbcb, d_eff_tg_bbcb), 2)
        else:
            out[f"{prefix}cleft_min_A"] = round(d_eff_bn, 2)
            out[f"{prefix}cleft_min_bbcb_A"] = round(d_eff_bn_bbcb, 2)
        out[f"{prefix}cleft_min_bn_A"] = round(d_eff_bn, 2)
    else:
        out[f"{prefix}cleft_min_A"] = 99.0
        out[f"{prefix}cleft_min_bbcb_A"] = 99.0
        out[f"{prefix}cleft_min_bn_A"] = 99.0

    # 4. Continuous-core rigidity across [Switch_Anchor + B_new] (n_fusion = first half of B_new)
    cc = compute_continuous_core_metrics(
        host_aa=host_aa,
        host_ca=host_ca,
        host_res_ids=host_rids,
        n_switch=n_switch,
        n_fusion=max(10, min(n_bn - 15, n_bn // 2)),
        anchor_start_0idx=anchor_0[0],
    )
    out[f"{prefix}min_cut_H"] = cc["min_cut_H"]
    out[f"{prefix}cut_k_splice_H"] = cc["cut_k115_H"]
    out[f"{prefix}fiedler_l2"] = cc["fiedler_l2"]
    out[f"{prefix}bn_helix_frac"] = round(helix_fraction(host_ca[n_switch:]), 3)

    # 5. Phosphate H-bonds (if target contains SEP/TPO/PTR)
    hb = compute_phosphate_hbonds(heavy, coi_chain=coi_chain)
    for k, v in hb.items():
        out[f"{prefix}{k}"] = v

    return out


def run_direct_af3_eval(
    samples_dir: Path,
    out_dir: Path,
    coi_chain: str,
    sw: dict[str, Any],
    anchor_res_ids: list[int],
    mutable_face_res_ids: list[int],
    rfd4_repo: Path,
    target_free_spec: str | None = None,
    target_clash_spec: str | None = None,
    af3_sif: Path | None = None,
    af3_weights_dir: Path | None = None,
    num_recycles: int = 5,
    skip_af3: bool = False,
) -> Path:
    """Evaluate all Stage-2 / Stage-2.5 direct binder CIFs with target-only-templated AF3 refolding."""
    import rfproteina.conditions  # noqa: F401
    from atomworks.io import parse
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from rfproteina.metrics.oracles.af3_oracle import AF3Oracle
    from rfproteina.metrics.oracles.oracle_metric import OracleJobInput
    from rfproteina.utils.parse_presets import ANNOTATED_CIF

    out_dir.mkdir(parents=True, exist_ok=True)
    cif_files = sorted(
        p for p in samples_dir.rglob("*_generated.cif")
        if p.is_file() and "trajectory" not in p.name
    )
    if not cif_files:
        raise FileNotFoundError(f"No *_generated.cif files found under {samples_dir}")

    # 1. Design-time geometry evaluation
    des_rows: dict[str, dict[str, Any]] = {}
    for cif in cif_files:
        des_id = cif.stem
        arr = get_structure(CIFFile.read(str(cif)), model=1, use_author_fields=True)
        ev = evaluate_direct_complex(
            arr=arr,
            coi_chain=coi_chain,
            sw=sw,
            anchor_res_ids=anchor_res_ids,
            mutable_face_res_ids=mutable_face_res_ids,
            target_free_spec=target_free_spec,
            target_clash_spec=target_clash_spec,
            prefix="des_",
        )
        ev["design"] = des_id
        ev["design_cif"] = str(cif.resolve())
        des_rows[des_id] = ev

    if skip_af3:
        out_csv = out_dir / "direct_eval_summary.csv"
        rows = list(des_rows.values())
        with out_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[DIRECT-EVAL] Wrote design-only evaluation ({len(rows)} designs) -> {out_csv}", flush=True)
        return out_csv

    # 2. Target-only-templated AF3 refolding (COI Switch+B_new AND target_free_spec 100% untemplated!)
    oracle = AF3Oracle(
        oracle_name="af3_direct_tpl",
        template_query=f"sa_mask('C_CRD') & is_protein & (chain_id != '{coi_chain}')",
        aggregation=["median"],
        frac_under_thresholds={"min_ipae_coi": [1, 1.5, 2]},
        preserve_res_id=True,
    )
    af3_raw = out_dir / "af3_raw"
    refolds = out_dir / "refolds"
    af3_raw.mkdir(parents=True, exist_ok=True)
    refolds.mkdir(parents=True, exist_ok=True)

    jobs = []
    for cif in cif_files:
        aa = as_atom_array_plus(parse(str(cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
        jobs.append(OracleJobInput(example_id=cif.stem, atom_array=aa, out_dir=refolds, chain_of_interest=f"{coi_chain}_1"))

    manifest_entries, job_states = oracle._build_manifest(jobs, af3_raw)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2) + "\n")
    with open(out_dir / "job_states.pkl", "wb") as fh:
        pickle.dump(job_states, fh)

    sif = af3_sif or (rfd4_repo / "data_path/openfold3/runtime/of3_af3_refolding_env-cuda12.sif")
    weights = af3_weights_dir or (rfd4_repo / "data_path/alphafold3/weights")
    flash_impl = detect_af3_flash_impl()
    jax_cache = Path(os.environ.get("L_SCRATCH_JOB", os.environ.get("TMPDIR", "/tmp"))) / f"fd_v5_af3_{os.getpid()}"
    jax_cache.mkdir(parents=True, exist_ok=True)

    bind_roots = set()
    for p in [rfd4_repo, out_dir, weights, jax_cache]:
        parts = p.resolve().parts
        if len(parts) >= 3:
            bind_roots.add("/" + "/".join(parts[1:3]))
    bind_args: list[str] = []
    for br in sorted(bind_roots):
        bind_args.extend(["--bind", f"{br}:{br}"])
    bind_args.extend(["--bind", "/tmp:/tmp"])

    cmd = [
        "apptainer", "run", "--nv",
        "--env", "XLA_PYTHON_CLIENT_PREALLOCATE=false",
        "--env", "JAX_PLATFORMS=cuda",
        "--env", f"AF3_MODEL_DIR={weights}",
        "--env", f"AF3_JAX_CACHE_DIR={jax_cache}",
        *bind_args,
        str(sif),
        "python", str(rfd4_repo / "src/rfproteina/af3/run_alphafold_batch.py"),
        f"--manifest={manifest_path}",
        f"--model_dir={weights}",
        f"--jax_compilation_cache_dir={jax_cache}",
        f"--num_recycles={num_recycles}",
        "--num_diffusion_samples=1",
        f"--flash_attention_implementation={flash_impl}",
        "--gpu_device=0",
        "--save_full_outputs=false",
    ]
    print(f"[DIRECT-AF3] Running {len(jobs)} target-only-templated AF3 refolds (flash={flash_impl})...", flush=True)
    subprocess.run(cmd, check=True)

    # 3. Score AF3 refolded structures
    rows = []
    for st in job_states:
        row = dict(des_rows[st.example_id])
        metrics = oracle._finalize_af3_result(st)
        ref_cif = oracle.refolded_cif_path(st.out_dir, st.example_id, st.save_id)
        if metrics:
            for k, v in metrics.items():
                if isinstance(v, (int, float, np.number, str, bool)):
                    row[f"oracle_ppi.{k}"] = float(v) if isinstance(v, (np.floating, np.integer)) else v
        row["af3_refolded_cif"] = str(ref_cif.resolve()) if ref_cif.is_file() else ""
        if ref_cif.is_file():
            ref_arr = get_structure(CIFFile.read(str(ref_cif)), model=1, use_author_fields=True)
            row.update(
                evaluate_direct_complex(
                    arr=ref_arr,
                    coi_chain=coi_chain,
                    sw=sw,
                    anchor_res_ids=anchor_res_ids,
                    mutable_face_res_ids=mutable_face_res_ids,
                    target_free_spec=target_free_spec,
                    target_clash_spec=target_clash_spec,
                    prefix="af3_",
                )
            )
            # Flag clean switching geometry pass
            row["clash_pass"] = bool(
                row.get("af3_Y_bbcb_3p0A", 0) >= 130
                and row.get("af3_X_min_bbcb_A", 0.0) >= 2.5
                and row.get("af3_cleft_min_bbcb_A", 0.0) >= 5.0
                and row.get("af3_cleft_min_A", 0.0) >= 3.0
                and row.get("af3_cleft_min_bn_A", 0.0) >= 4.5
                and row.get("n_cys_total", 99) == 0
            )
        rows.append(row)

    rows.sort(
        key=lambda r: (
            bool(r.get("clash_pass", False)),
            float(r.get("oracle_ppi.iptm_coi", 0.0) or 0.0) + 4.0 * float(r.get("af3_ind_term_3p5A_pairs", 0.0) or 0.0),
        ),
        reverse=True,
    )
    out_csv = out_dir / "direct_eval_summary.csv"
    all_keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[DIRECT-AF3] Scored {len(rows)} AF3 complexes -> {out_csv}", flush=True)
    return out_csv


def run_direct_af2_rigidity(
    eval_csv: Path,
    af2_dir: Path,
    coi_chain: str,
    sw: dict[str, Any],
    switch_y_pdb: Path,
    switch_chain: str,
    anchor_res_ids: list[int],
    rfd4_repo: Path,
    top_n: int = 24,
    af2_sif: Path | None = None,
    af2_model_dir: Path | None = None,
) -> Path:
    """Run untemplated single-sequence AF2 monomer rigidity on top Switch+B_new designs."""
    rows = list(csv.DictReader(eval_csv.open()))[:top_n]
    in_dir = af2_dir / "inputs"
    af2_out = af2_dir / "af2_out"
    in_dir.mkdir(parents=True, exist_ok=True)
    af2_out.mkdir(parents=True, exist_ok=True)

    n_switch = int(sw["n_switch"])
    anchor_0 = [r - 1 for r in anchor_res_ids]
    manifest = []
    for r in rows:
        des = r["design"]
        cif = Path(r["design_cif"])
        aa = strip_hydrogens(load_structure_any(cif))
        host = aa[(aa.chain_id == coi_chain) & struc.filter_amino_acids(aa)].copy()
        host_len = int((host.atom_name == "CA").sum())
        n_bn = host_len - n_switch
        if n_bn < 20:
            continue
        rstarts = struc.get_residue_starts(host, add_exclusive_stop=True)
        new_ids = np.empty(len(host), dtype=int)
        for i in range(len(rstarts) - 1):
            new_ids[rstarts[i] : rstarts[i + 1]] = i + 1
        host.res_id = new_ids
        host.chain_id[:] = "A"
        host.set_annotation("b_factor", np.zeros(len(host), dtype=np.float32))
        host.set_annotation("occupancy", np.ones(len(host), dtype=np.float32))
        out_cif = in_dir / f"{des}.cif"
        cf = CIFFile()
        set_structure(cf, host)
        cf.write(str(out_cif))

        fus_len = min(25, n_bn // 2)
        manifest.append({
            "name": des,
            "system": "v5_direct_binder",
            "design_file": cif.name,
            "design_cif": str(cif),
            "af3_refolded_cif": str(r.get("af3_refolded_cif", "")),
            "cif_path": str(out_cif.resolve()),
            "host_len": host_len,
            "sw_len": n_switch,
            "fus_len": fus_len,
            "bn_len": n_bn - fus_len,
            "anchor_start_0idx": anchor_0[0],
            "use_binder_template": False,
        })

    mpath = af2_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    run_af2_predictions(
        manifest_path=mpath,
        af2_out_dir=af2_out,
        rfd4_repo=rfd4_repo,
        af2_sif=af2_sif,
        af2_model_dir=af2_model_dir,
    )

    sy_all = strip_hydrogens(load_structure_any(switch_y_pdb))
    sy_a_ca = sy_all[(sy_all.chain_id == switch_chain) & struc.filter_amino_acids(sy_all) & (sy_all.atom_name == "CA")].coord.astype(np.float64)

    scored = []
    for e in manifest:
        name = e["name"]
        summ_p = af2_out / f"{name}_summary.json"
        pdb_p = af2_out / f"{name}_model.pdb"
        pae_p = af2_out / f"{name}_pae.npy"
        if not (summ_p.is_file() and pdb_p.is_file() and pae_p.is_file()):
            continue
        summ = json.loads(summ_p.read_text())
        af2_ca = strip_hydrogens(load_structure_any(pdb_p))
        af2_ca = af2_ca[af2_ca.atom_name == "CA"].coord.astype(np.float64)
        pae = np.load(pae_p)
        idx_anc = np.array(anchor_0, dtype=int)
        idx_bn = np.arange(n_switch, len(af2_ca))
        pae_ab = float(0.5 * (pae[np.ix_(idx_anc, idx_bn)].mean() + pae[np.ix_(idx_bn, idx_anc)].mean()))

        _, _, r_swx_self = kabsch_rmsd(sw["sx_ca"], af2_ca[:n_switch])
        r_y, t_y, _ = kabsch_rmsd(sy_a_ca[anchor_0], af2_ca[:n_switch][anchor_0])
        r_swy_anc = float(np.sqrt(np.mean(np.sum((sy_a_ca @ r_y.T + t_y - af2_ca[:n_switch]) ** 2, axis=-1))))

        scored.append({
            "design": name,
            "af2_ptm": round(float(summ["ptm"]), 4),
            "af2_plddt_all": round(float(summ["plddt_all"]), 2),
            "af2_pae_anc_bn_all": round(pae_ab, 3),
            "af2_sw_x_self_rmsd_A": round(r_swx_self, 3),
            "af2_sw_y_anc_rmsd_A": round(r_swy_anc, 3),
        })

    scored.sort(key=lambda x: x["af2_pae_anc_bn_all"])
    out_csv = af2_dir / "af2_rigidity_summary.csv"
    if scored:
        with out_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(scored[0].keys()))
            w.writeheader()
            w.writerows(scored)
    print(f"[DIRECT-AF2] Scored {len(scored)} untemplated Switch+B_new monomers -> {out_csv}", flush=True)
    return out_csv


def rank_direct_docks_empirically(
    docks: list[dict[str, Any]],
    eval_csv: Path,
    promote_k: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stage-1.5 empirical dockability ranker for --design-mode denovo_binder --dock-mode funnel."""
    import re
    from collections import defaultdict

    dock_by_idx = {int(d["dock_idx"]): d for d in docks}
    rows = list(csv.DictReader(eval_csv.open())) if eval_csv.is_file() else []
    by_dock: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        m = re.search(r"_dock(\d+)_", str(r.get("design", "")))
        if m:
            by_dock[int(m.group(1))].append(r)

    ranking = []
    for di, dinfo in sorted(dock_by_idx.items()):
        rs = by_dock.get(di, [])
        if rs:
            iptms = [float(r.get("oracle_ppi.iptm_coi") or 0.0) for r in rs]
            best_iptm = max(iptms)
            mean_iptm = sum(iptms) / len(iptms)
            best_y = max(int(float(r.get("af3_Y_bbcb_3p0A") or r.get("des_Y_bbcb_3p0A") or 0)) for r in rs)
            best_hb = max(int(float(r.get("af3_ind_term_3p5A_pairs") or r.get("des_ind_term_3p5A_pairs") or 0)) for r in rs)
            n_pass = sum(
                1 for r in rs
                if float(r.get("oracle_ppi.iptm_coi") or 0.0) >= 65.0
                and str(r.get("clash_pass", "")).lower() == "true"
            )
            emp_sc = n_pass * 25.0 + best_iptm * 1.0 + mean_iptm * 0.35 + best_hb * 4.0 + min(best_y, 260) * 0.05
            ranking.append({
                "dock_idx": di,
                "emp_score": round(emp_sc, 2),
                "n_probe": len(rs),
                "n_pass": n_pass,
                "best_iptm": round(best_iptm, 1),
                "best_ybbcb": best_y,
                "best_ind_hb": best_hb,
                "static_score": round(float(dinfo.get("score", 0.0)), 1),
            })
    ranking.sort(key=lambda x: x["emp_score"], reverse=True)
    promoted = [dock_by_idx[r["dock_idx"]] for r in ranking[:promote_k]] or docks[:promote_k]
    return promoted, ranking


def run_direct_counterscreen(
    eval_csv: Path,
    out_dir: Path,
    coi_chain: str,
    sw: dict[str, Any],
    anchor_res_ids: list[int],
    mutable_face_res_ids: list[int],
    rfd4_repo: Path,
    state_specs: list[tuple[str, Path, str | None]],
    include_apo: bool = True,
    target_free_spec: str | None = None,
    target_clash_spec: str | None = None,
    top_n: int = 16,
    af3_sif: Path | None = None,
    af3_weights_dir: Path | None = None,
    num_recycles: int = 5,
) -> Path:
    """Multi-state AF3 selectivity counter-screen (unphos / off-target / isoforms / free subunit + apo).

    Each entry in ``state_specs`` is ``(state_name, target_path, optional_keep_spec)``.
    All complex states template ONLY rigid target core (leaving COI Switch+B_new AND target_free_spec
    100% untemplated). Writes ``counterscreen_summary.csv`` with per-state AF3 ipTM, Y_bbcb, and H-bonds.
    """
    import rfproteina.conditions  # noqa: F401
    from atomworks.io import parse
    from atomworks.io.transforms.atom_array import add_id_and_entity_annotations, add_iid_annotations
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus, concatenate_atom_array_plus
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from rfproteina.conditions import C_CRDGRP, C_HOT
    from rfproteina.conditions_reporting import sync_index_groups
    from rfproteina.metrics.oracles.af3_oracle import AF3Oracle
    from rfproteina.metrics.oracles.oracle_metric import OracleJobInput
    from rfproteina.utils.parse_presets import ANNOTATED_CIF, DISTILLATION

    from .direct_binder import METAL_CHARGES

    out_dir.mkdir(parents=True, exist_ok=True)
    af3_raw = out_dir / "af3_raw"
    refolds = out_dir / "refolds"
    af3_raw.mkdir(parents=True, exist_ok=True)
    refolds.mkdir(parents=True, exist_ok=True)

    cands = list(csv.DictReader(eval_csv.open()))[:top_n]
    free_map = parse_chain_res_spec(target_free_spec)

    # Load each counter-screen target once
    target_cache: dict[str, Any] = {}
    for st_name, tg_path, keep_spec in state_specs:
        t = as_atom_array_plus(parse(str(tg_path), config=DISTILLATION)["assemblies"]["1"][0])
        ensure_annotations(t, "is_protein", "is_ligand", "is_polymer")
        if "auth_seq_id" in t.get_annotation_categories():
            t.res_id = np.asarray(t.auth_seq_id, dtype=int)
        kmap = parse_chain_res_spec(keep_spec)
        if kmap:
            km = _matches_chain_res(np.asarray(t.chain_id, dtype=str), np.asarray(t.res_id, dtype=int), kmap)
            t = t[km].copy()
        if "charge" in t.get_annotation_categories():
            ch = np.asarray(t.charge, dtype=int).copy()
            rn = np.char.upper(np.asarray(t.res_name, dtype=str))
            for m_res, m_chg in METAL_CHARGES.items():
                ch[rn == m_res] = m_chg
            t.set_annotation("charge", ch)
        for cat in list(t.get_annotation_categories()):
            if cat.startswith(("condition_", "annotation_", "mask_")):
                t.del_annotation(cat)
        C_SEQ.set_annotation_from_ground_truth(t, np.ones(t.array_length(), dtype=bool))
        fin = np.isfinite(t.coord).all(axis=-1)
        is_free = _matches_chain_res(np.asarray(t.chain_id, dtype=str), np.asarray(t.res_id, dtype=int), free_map) if free_map else np.zeros(t.array_length(), dtype=bool)
        is_bb = t.is_protein & np.isin(t.atom_name, ["N", "CA", "C", "O"]) & fin
        fixed = (~is_free) & (is_bb | (~t.is_protein & fin))
        C_CRD.set_annotation_from_ground_truth(t, fixed)
        C_CRDGRP.set_annotation(t, np.where(fixed, 0, -1).astype(int), on_internal_coord_mismatch="clear")
        C_HOT.set_annotation(t, np.zeros(t.array_length(), dtype=bool))
        C_IDX.set_annotation(t, np.ones(t.array_length(), dtype=bool))
        t = add_id_and_entity_annotations(t, overwrite=True)
        t = add_iid_annotations(t, overwrite=True)
        sync_index_groups(t, preserve_manual_edits=False)
        target_cache[st_name] = t

    oracle_tpl = AF3Oracle(
        oracle_name="af3_cs_tpl",
        template_query=f"sa_mask('C_CRD') & is_protein & (chain_id != '{coi_chain}')",
        aggregation=["median"],
        frac_under_thresholds={"min_ipae_coi": [1, 1.5, 2]},
        preserve_res_id=True,
    )
    oracle_free = AF3Oracle(
        oracle_name="af3_cs_free",
        template_query=None,
        aggregation=["median"],
        frac_under_thresholds={"min_ipae_coi": [1, 1.5, 2]},
        preserve_res_id=True,
    )

    jobs_tpl, jobs_free, meta_by_id = [], [], {}
    for row in cands:
        des = row["design"]
        des_cif = Path(row["design_cif"])
        aa = as_atom_array_plus(parse(str(des_cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
        b_aa = aa[aa.chain_id == coi_chain].copy()
        ensure_annotations(b_aa, "is_protein", "is_ligand", "is_polymer")
        for cat in list(b_aa.get_annotation_categories()):
            if cat.startswith(("condition_", "annotation_", "mask_")):
                b_aa.del_annotation(cat)
        C_CRD.set_annotation(b_aa, C_CRD.default_annotation(b_aa))
        C_CRDGRP.set_annotation(b_aa, np.full(b_aa.array_length(), -1, dtype=int), on_internal_coord_mismatch="clear")
        C_HOT.set_annotation(b_aa, np.zeros(b_aa.array_length(), dtype=bool))
        C_SEQ.set_annotation_from_ground_truth(b_aa, np.ones(b_aa.array_length(), dtype=bool))
        C_IDX.set_annotation(b_aa, np.ones(b_aa.array_length(), dtype=bool))
        b_aa = add_id_and_entity_annotations(b_aa, overwrite=True)
        b_aa = add_iid_annotations(b_aa, overwrite=True)
        sync_index_groups(b_aa, preserve_manual_edits=False)

        for st_name in target_cache:
            t_cp = target_cache[st_name].copy()
            b_cp = b_aa.copy()
            for c in list(set(t_cp.get_annotation_categories()) - set(b_cp.get_annotation_categories())):
                t_cp.del_annotation(c)
            for c in list(set(b_cp.get_annotation_categories()) - set(t_cp.get_annotation_categories())):
                b_cp.del_annotation(c)
            comb = concatenate_atom_array_plus([t_cp, b_cp])
            ensure_annotations(comb, "is_protein", "is_ligand", "is_polymer")
            comb = add_id_and_entity_annotations(comb, overwrite=True)
            comb = add_iid_annotations(comb, overwrite=True)
            sync_index_groups(comb, preserve_manual_edits=False)
            ex_id = f"{des}__{st_name}"
            jobs_tpl.append(OracleJobInput(example_id=ex_id, atom_array=comb, out_dir=refolds, chain_of_interest=f"{coi_chain}_1"))
            meta_by_id[ex_id] = {"design": des, "design_cif": str(des_cif), "state": st_name}

        if include_apo:
            ex_id = f"{des}__apo"
            jobs_free.append(OracleJobInput(example_id=ex_id, atom_array=b_aa.copy(), out_dir=refolds, chain_of_interest=f"{coi_chain}_1"))
            meta_by_id[ex_id] = {"design": des, "design_cif": str(des_cif), "state": "apo"}

    manifest_entries, states_tpl, states_free = [], [], []
    if jobs_tpl:
        me_t, states_tpl = oracle_tpl._build_manifest(jobs_tpl, af3_raw / "tpl")
        manifest_entries.extend(me_t)
    if jobs_free:
        me_f, states_free = oracle_free._build_manifest(jobs_free, af3_raw / "free")
        manifest_entries.extend(me_f)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2) + "\n")

    sif = af3_sif or (rfd4_repo / "data_path/openfold3/runtime/of3_af3_refolding_env-cuda12.sif")
    weights = af3_weights_dir or (rfd4_repo / "data_path/alphafold3/weights")
    flash_impl = detect_af3_flash_impl()
    jax_cache = Path(os.environ.get("L_SCRATCH_JOB", os.environ.get("TMPDIR", "/tmp"))) / f"fd_v5_cs_{os.getpid()}"
    jax_cache.mkdir(parents=True, exist_ok=True)
    bind_roots = {"/" + "/".join(p.resolve().parts[1:3]) for p in [rfd4_repo, out_dir, weights, jax_cache] if len(p.resolve().parts) >= 3}
    bind_args = [x for br in sorted(bind_roots) for x in ("--bind", f"{br}:{br}")] + ["--bind", "/tmp:/tmp"]

    cmd = [
        "apptainer", "run", "--nv",
        "--env", "XLA_PYTHON_CLIENT_PREALLOCATE=false",
        "--env", "JAX_PLATFORMS=cuda",
        "--env", f"AF3_MODEL_DIR={weights}",
        "--env", f"AF3_JAX_CACHE_DIR={jax_cache}",
        *bind_args,
        str(sif),
        "python", str(rfd4_repo / "src/rfproteina/af3/run_alphafold_batch.py"),
        f"--manifest={manifest_path}",
        f"--model_dir={weights}",
        f"--jax_compilation_cache_dir={jax_cache}",
        f"--num_recycles={num_recycles}",
        "--num_diffusion_samples=1",
        f"--flash_attention_implementation={flash_impl}",
        "--gpu_device=0",
        "--save_full_outputs=false",
    ]
    print(f"[DIRECT-CS] Running {len(manifest_entries)} counter-screen AF3 jobs (flash={flash_impl})...", flush=True)
    subprocess.run(cmd, check=True)

    cs_rows = []
    for oracle, st_list in ((oracle_tpl, states_tpl), (oracle_free, states_free)):
        for st in st_list:
            m = meta_by_id[st.example_id]
            r_out: dict[str, Any] = {"example_id": st.example_id, **m}
            metrics = oracle._finalize_af3_result(st)
            ref_cif = oracle.refolded_cif_path(st.out_dir, st.example_id, st.save_id)
            if metrics:
                for k, v in metrics.items():
                    if isinstance(v, (int, float, np.number, str, bool)):
                        r_out[f"af3.{k}"] = float(v) if isinstance(v, (np.floating, np.integer)) else v
            r_out["refold_cif"] = str(ref_cif.resolve()) if ref_cif.is_file() else ""
            if ref_cif.is_file():
                ref_arr = get_structure(CIFFile.read(str(ref_cif)), model=1, use_author_fields=True)
                des_arr = get_structure(CIFFile.read(m["design_cif"]), model=1, use_author_fields=True)
                ref_e = ref_arr[(ref_arr.chain_id == coi_chain) & (ref_arr.atom_name == "CA")].coord.astype(np.float64)
                des_e = des_arr[(des_arr.chain_id == coi_chain) & (des_arr.atom_name == "CA")].coord.astype(np.float64)
                if len(ref_e) == len(des_e) and len(ref_e) > int(sw["n_switch"]):
                    _, _, r_host = kabsch_rmsd(ref_e, des_e)
                    r_out["host_ca_rmsd_A"] = round(r_host, 3)
                if m["state"] != "apo":
                    r_out.update(
                        evaluate_direct_complex(
                            arr=ref_arr,
                            coi_chain=coi_chain,
                            sw=sw,
                            anchor_res_ids=anchor_res_ids,
                            mutable_face_res_ids=mutable_face_res_ids,
                            target_free_spec=target_free_spec,
                            target_clash_spec=target_clash_spec,
                            prefix="cs_",
                        )
                    )
            cs_rows.append(r_out)

    out_csv = out_dir / "counterscreen_summary.csv"
    if cs_rows:
        keys = list(dict.fromkeys(k for r in cs_rows for k in r.keys()))
        with out_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(cs_rows)
    print(f"[DIRECT-CS] Scored {len(cs_rows)} counter-screen evaluations -> {out_csv}", flush=True)
    return out_csv


def export_state_y_overlay(
    holo_cif: Path,
    switch_y_pdb: Path,
    coi_chain: str,
    switch_chain: str,
    effector_chain: str | None,
    anchor_res_ids: list[int],
    out_overlay_cif: Path,
) -> Path:
    """Export a PyMOL/ChimeraX-ready mmCIF overlaying Switch State-Y (Chain Y) + Effector (Chain F) onto holo COI."""
    holo = get_structure(CIFFile.read(str(holo_cif)), model=1, use_author_fields=True)
    sy = strip_hydrogens(load_structure_any(switch_y_pdb))

    sy_a = sy[(sy.chain_id == switch_chain) & struc.filter_amino_acids(sy)]
    sy_anc_ca = sy_a[(sy_a.atom_name == "CA") & np.isin(sy_a.res_id, anchor_res_ids)].coord.astype(np.float64)
    e_ca = holo[(holo.chain_id == coi_chain) & (holo.atom_name == "CA")]
    anc_0 = [r - 1 for r in anchor_res_ids]
    e_anc_ca = e_ca.coord[anc_0].astype(np.float64)

    R, t, _ = kabsch_rmsd(sy_anc_ca, e_anc_ca)
    keep_sy = (sy.chain_id == switch_chain) | ((sy.chain_id == effector_chain) if effector_chain else False)
    sy_x = sy[keep_sy].copy()
    sy_x.coord = (sy_x.coord.astype(np.float64) @ R.T + t).astype(np.float32)
    sy_x.chain_id = np.where(sy_x.chain_id == switch_chain, "Y", "F")
    if "b_factor" not in sy_x.get_annotation_categories() and "b_factor" in holo.get_annotation_categories():
        sy_x.set_annotation("b_factor", np.full(len(sy_x), 50.0, dtype=np.float32))

    keep_cats = ["chain_id", "res_id", "ins_code", "res_name", "hetero", "atom_name", "element"]
    if "b_factor" in holo.get_annotation_categories() and "b_factor" in sy_x.get_annotation_categories():
        keep_cats.append("b_factor")

    def _strip(arr: struc.AtomArray) -> struc.AtomArray:
        out = struc.AtomArray(len(arr))
        out.coord = arr.coord.copy()
        for c in keep_cats:
            out.set_annotation(c, arr.get_annotation(c).copy())
        return out

    merged = _strip(holo) + _strip(sy_x)
    cf = CIFFile()
    set_structure(cf, merged)
    out_overlay_cif.parent.mkdir(parents=True, exist_ok=True)
    cf.write(str(out_overlay_cif))
    return out_overlay_cif
