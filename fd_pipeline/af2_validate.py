"""Portable AF2 validation prep & post-AF2 clash/rigidity scoring for any switch + binder-target pair."""
from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

import biotite.structure as struc
import numpy as np
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFFile, get_structure, set_structure

from .dock_seam import load_structure_any, strip_hydrogens
from .evaluate import kabsch_rmsd


def _ca_xyz(a: struc.AtomArray) -> np.ndarray:
    return a[a.atom_name == "CA"].coord.astype(np.float64)


def _heavy_xyz(a: struc.AtomArray) -> np.ndarray:
    return strip_hydrogens(a).coord.astype(np.float64)


def _bb_xyz(a: struc.AtomArray) -> np.ndarray:
    return a[np.isin(a.atom_name, ["N", "CA", "C", "O"])].coord.astype(np.float64)


def _bbcb_xyz(a: struc.AtomArray) -> np.ndarray:
    pts = a[np.isin(a.atom_name, ["N", "CA", "C", "O", "CB"])].coord.astype(np.float64)
    return pts if len(pts) > 0 else _heavy_xyz(a)


def _pair_cnts(a: np.ndarray, b: np.ndarray, cutoffs=(2.5, 3.0)):
    d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
    return float(np.sqrt(np.min(d2))), {c: int(np.sum(d2 < c * c)) for c in cutoffs}


def prepare_af2_manifest(
    samples_dir: Path,
    eval_csv: Path,
    af2_dir: Path,
    scfg: dict,
    anchor_start_0idx: int = 80,
    top_n: int = 24,
    use_binder_template: bool = False,
) -> Path:
    rows = list(csv.DictReader(eval_csv.open()))
    rows.sort(
        key=lambda r: (
            int(r["min_cut_H"]) + (10 if (int(r.get("state_y_bbcb_3p0A", r.get("state_y_bb_3p0A", 0))) >= 80 and int(r.get("state_x_bbcb_2p5A", r["state_x_clash_2p5A"])) <= 4 and int(r.get("cleft_clash_3p0A", 0)) == 0) else 0),
            float(r["fiedler_l2"]),
        ),
        reverse=True,
    )
    selected = rows[:top_n]
    in_dir = af2_dir / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    (af2_dir / "af2_out").mkdir(parents=True, exist_ok=True)

    n_switch = int(scfg["n_switch"])
    n_binder = int(scfg["n_binder"])
    manifest = []
    for r in selected:
        fname = r["design"]
        stem = fname.replace("_generated.cif", "")
        matches = list(samples_dir.rglob(fname))
        if not matches:
            continue
        atoms = load_structure_any(matches[0])
        host = atoms[(atoms.chain_id == "A") & struc.filter_amino_acids(atoms)].copy()
        host_len = int((host.atom_name == "CA").sum())
        fus_len = host_len - n_switch - n_binder

        res_starts = struc.get_residue_starts(host, add_exclusive_stop=True)
        new_ids = np.empty(len(host), dtype=int)
        for i in range(len(res_starts) - 1):
            new_ids[res_starts[i] : res_starts[i + 1]] = i + 1
        host.res_id = new_ids
        host.chain_id[:] = "A"
        host.set_annotation("b_factor", np.zeros(len(host), dtype=np.float32))
        host.set_annotation("occupancy", np.ones(len(host), dtype=np.float32))

        out_cif = in_dir / f"{stem}.cif"
        cf = CIFFile()
        set_structure(cf, host)
        cf.write(str(out_cif))

        manifest.append({
            "name": stem,
            "system": scfg["sys_name"],
            "design_file": fname,
            "cif_path": str(out_cif.resolve()),
            "host_len": host_len,
            "sw_len": n_switch,
            "fus_len": fus_len,
            "bn_len": n_binder,
            "anchor_start_0idx": anchor_start_0idx,
            "use_binder_template": use_binder_template,
            "des_row": r,
        })

    manifest_path = af2_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[AF2 PREP] Prepared {len(manifest)} monomers -> {manifest_path}", flush=True)
    return manifest_path


def run_af2_predictions(
    manifest_path: Path,
    af2_out_dir: Path,
    rfd4_repo: Path,
    af2_sif: Path | None = None,
    af2_model_dir: Path | None = None,
    af2_jax_cache: Path | None = None,
) -> None:
    """Invoke the AF2 worker either inside the RFD4-Proteina AF2 Apptainer image or directly."""
    worker = Path(__file__).resolve().parent / "run_af2_pae_worker.py"
    model_dir = af2_model_dir or (rfd4_repo / "data_path/af2/model_dir")
    jax_cache = af2_jax_cache or (rfd4_repo / "data_path/af2/jax_cache")
    sif = af2_sif or (rfd4_repo / "data_path/alphafold2/runtime/alphafold2-pallas-cuda12-amd64.sif")

    if sif.exists():
        # Collect unique parent bind mounts needed inside Apptainer
        bind_roots = set()
        for p in [rfd4_repo, manifest_path.parent, af2_out_dir, worker.parent, model_dir, jax_cache]:
            parts = p.resolve().parts
            if len(parts) >= 3:
                bind_roots.add("/" + "/".join(parts[1:3]))
        bind_args: list[str] = []
        for br in sorted(bind_roots):
            bind_args.extend(["--bind", f"{br}:{br}"])
        bind_args.extend(["--bind", "/tmp:/tmp"])

        cmd = [
            "apptainer", "exec", "--nv",
            "--env", "XLA_PYTHON_CLIENT_PREALLOCATE=false",
            "--env", "JAX_PLATFORMS=cuda,cpu",
            "--env", f"TRITON_CACHE_DIR={os.environ.get('TMPDIR', '/tmp')}/af2_triton",
            "--env", f"XDG_CACHE_HOME={os.environ.get('TMPDIR', '/tmp')}/af2_xdg",
            "--env", "LD_LIBRARY_PATH=/.singularity.d/libs",
            "--env", f"PYTHONPATH=/app/alphafold:{rfd4_repo}/src/rfproteina/af2",
            "--env", f"RFD4_REPO={rfd4_repo}",
            "--env", f"AF2_MODEL_DIR={model_dir}",
            "--env", f"AF2_JAX_CACHE_DIR={jax_cache}",
            *bind_args,
            str(sif), "/opt/conda/bin/python",
            str(worker), str(manifest_path), str(af2_out_dir),
        ]
    else:
        env = os.environ.copy()
        env["RFD4_REPO"] = str(rfd4_repo)
        env["AF2_MODEL_DIR"] = str(model_dir)
        env["AF2_JAX_CACHE_DIR"] = str(jax_cache)
        cmd = ["python", str(worker), str(manifest_path), str(af2_out_dir)]
        subprocess.run(cmd, env=env, check=True)
        return

    print(f"[AF2 RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def score_af2_outputs(
    af2_dir: Path,
    scfg: dict,
    switch_x_pdb: Path,
    switch_y_pdb: Path,
    anchor_res_ids: list[int],
    moving_res_range: tuple[int, int] = (1, 80),
    switch_chain: str = "A",
    effector_chain: str | None = "B",
    binder_chain: str = "A",
    target_chain: str = "B",
    penalize_effector_clash: bool = True,
) -> Path:
    manifest = json.loads((af2_dir / "manifest.json").read_text())
    af2_out = af2_dir / "af2_out"
    anchor_0idx = np.array([r - 1 for r in anchor_res_ids], dtype=int)
    lo_m, hi_m = moving_res_range

    sw_x_all = load_structure_any(switch_x_pdb)
    sw_x = sw_x_all[(sw_x_all.chain_id == switch_chain) & struc.filter_amino_acids(sw_x_all)]
    sw_x_anc_ca = _ca_xyz(sw_x)[anchor_0idx]
    sw_x_heavy = _heavy_xyz(sw_x)
    sw_x_bbcb = _bbcb_xyz(sw_x)

    sw_y_all = load_structure_any(switch_y_pdb)
    sw_y_a = sw_y_all[(sw_y_all.chain_id == switch_chain) & struc.filter_amino_acids(sw_y_all)]
    sw_y_ca = _ca_xyz(sw_y_a)
    r_yx, t_yx, _ = kabsch_rmsd(sw_y_ca[anchor_0idx], sw_x_anc_ca)
    sw_y_mov = sw_y_a[(sw_y_a.res_id >= lo_m) & (sw_y_a.res_id <= hi_m)]
    sw_y_mov_heavy = _heavy_xyz(sw_y_mov) @ r_yx.T + t_yx
    sw_y_mov_bb = _bb_xyz(sw_y_mov) @ r_yx.T + t_yx
    sw_y_mov_bbcb = _bbcb_xyz(sw_y_mov) @ r_yx.T + t_yx
    has_eff = bool(effector_chain) and (sw_y_all.chain_id == effector_chain).any()
    if has_eff:
        sw_y_eff_atoms = sw_y_all[sw_y_all.chain_id == effector_chain]
        sw_y_eff_heavy = _heavy_xyz(sw_y_eff_atoms) @ r_yx.T + t_yx
        eff_bb_raw = _bb_xyz(sw_y_eff_atoms)
        sw_y_eff_bb = (eff_bb_raw @ r_yx.T + t_yx) if len(eff_bb_raw) > 0 else sw_y_eff_heavy
        sw_y_eff_bbcb = _bbcb_xyz(sw_y_eff_atoms) @ r_yx.T + t_yx
        if not penalize_effector_clash:
            sw_y_mov_heavy = np.vstack([sw_y_mov_heavy, sw_y_eff_heavy]) if len(sw_y_mov_heavy) > 0 else sw_y_eff_heavy
            sw_y_mov_bb = np.vstack([sw_y_mov_bb, sw_y_eff_bb]) if len(sw_y_mov_bb) > 0 else sw_y_eff_bb
            sw_y_mov_bbcb = np.vstack([sw_y_mov_bbcb, sw_y_eff_bbcb]) if len(sw_y_mov_bbcb) > 0 else sw_y_eff_bbcb
    else:
        sw_y_eff_heavy = None
        sw_y_eff_bbcb = None

    bt = load_structure_any(Path(scfg["bt_pdb"]))
    bn_ref = bt[(bt.chain_id == binder_chain) & struc.filter_amino_acids(bt)]
    tg_ref = bt[bt.chain_id == target_chain]
    ref_bn_ca = _ca_xyz(bn_ref)
    ref_tg_heavy = _heavy_xyz(tg_ref)
    ref_tg_bb = _bb_xyz(tg_ref)
    tg_bbcb_m = np.isin(tg_ref.atom_name, ["N", "CA", "C", "O", "CB"])
    ref_tg_bbcb = tg_ref.coord[tg_bbcb_m].astype(np.float64) if tg_bbcb_m.any() else ref_tg_heavy
    ref_tg_bbcb_rids = tg_ref.res_id[tg_bbcb_m].astype(int) if tg_bbcb_m.any() else tg_ref.res_id.astype(int)
    if len(ref_tg_bb) == 0:
        ref_tg_bb = ref_tg_heavy

    rows = []
    for entry in manifest:
        name = entry["name"]
        sw_len, fus_len, bn_len = int(entry["sw_len"]), int(entry["fus_len"]), int(entry["bn_len"])
        summ = json.loads((af2_out / f"{name}_summary.json").read_text())
        af2_atoms = load_structure_any(af2_out / f"{name}_model.pdb")
        af2_ca = _ca_xyz(af2_atoms)
        des_ca = _ca_xyz(load_structure_any(Path(entry["cif_path"])))

        idx_anc = anchor_0idx
        idx_fus = np.arange(sw_len, sw_len + fus_len)
        idx_bn = np.arange(sw_len + fus_len, sw_len + fus_len + bn_len)
        idx_anc_bn = np.concatenate([idx_anc, idx_bn])

        _, _, r_host = kabsch_rmsd(af2_ca, des_ca)
        _, _, r_fus = kabsch_rmsd(af2_ca[idx_fus], des_ca[idx_fus])
        _, _, r_ab = kabsch_rmsd(af2_ca[idx_anc_bn], des_ca[idx_anc_bn])

        R_sw, t_sw, _ = kabsch_rmsd(sw_x_anc_ca, af2_ca[idx_anc])
        R_bn, t_bn, _ = kabsch_rmsd(ref_bn_ca, af2_ca[idx_bn])
        tg_h_in = ref_tg_heavy @ R_bn.T + t_bn
        tg_bb_in = ref_tg_bb @ R_bn.T + t_bn
        tg_bbcb_in = ref_tg_bbcb @ R_bn.T + t_bn

        _, x_cnts = _pair_cnts(tg_h_in, sw_x_heavy @ R_sw.T + t_sw, cutoffs=(2.5,))
        x_bbcb_min, x_bbcb_cnts = _pair_cnts(tg_bbcb_in, sw_x_bbcb @ R_sw.T + t_sw, cutoffs=(2.5, 3.0))
        _, y_h_cnts = _pair_cnts(tg_h_in, sw_y_mov_heavy @ R_sw.T + t_sw, cutoffs=(3.0,))
        _, y_bb_cnts = _pair_cnts(tg_bb_in, sw_y_mov_bb @ R_sw.T + t_sw, cutoffs=(3.0,))
        dy_bbcb = np.sum((tg_bbcb_in[:, None, :] - (sw_y_mov_bbcb @ R_sw.T + t_sw)[None, :, :]) ** 2, axis=-1)
        y_bbcb_30 = int(np.sum(dy_bbcb < 9.0))
        y_bbcb_res = len(set(int(ref_tg_bbcb_rids[i]) for i in np.where((dy_bbcb < 9.0).any(axis=1))[0]))
        if sw_y_eff_heavy is not None:
            _, y_eff_cnts = _pair_cnts(tg_bbcb_in, sw_y_eff_bbcb @ R_sw.T + t_sw, cutoffs=(3.0,))
            y_eff_bbcb_30 = y_eff_cnts[3.0]
            host_non_sw = _heavy_xyz(af2_atoms[af2_atoms.res_id > sw_len])
            cleft_partner = np.vstack([host_non_sw, tg_h_in]) if penalize_effector_clash else host_non_sw
            cleft_min, _ = _pair_cnts(cleft_partner, sw_y_eff_heavy @ R_sw.T + t_sw, cutoffs=(3.0,))
        else:
            y_eff_bbcb_30 = 0
            cleft_min = 99.0

        dr = entry["des_row"]
        rows.append({
            "name": name,
            "system": entry["system"],
            "fus_len": fus_len,
            "tpl_bn": int(entry["use_binder_template"]),
            "des_minC": int(dr["min_cut_H"]),
            "des_l2": float(dr["fiedler_l2"]),
            "des_hel": float(dr["fusion_helix_frac"]),
            "des_Yh3": int(dr["state_y_heavy_3p0A"]),
            "des_Ybb": int(dr.get("state_y_bb_3p0A", 0)),
            "af2_ptm": summ["ptm"],
            "af2_plddt": summ["plddt_all"],
            "af2_plddt_fus": summ["plddt_fus"],
            "af2_pae_anc_bn": summ["pae_anc_bn"],
            "af2_pae_fus_anc": summ["pae_fus_anc"],
            "af2_pae_fus_bn": summ["pae_fus_bn"],
            "af2_host_rmsd_A": round(r_host, 2),
            "af2_anc_bn_rmsd_A": round(r_ab, 2),
            "af2_fus_rmsd_A": round(r_fus, 2),
            "af2_Xcl": x_cnts[2.5],
            "af2_Xmin_bbcb": round(x_bbcb_min, 2),
            "af2_X_bbcb25": x_bbcb_cnts[2.5],
            "af2_X_bbcb30": x_bbcb_cnts[3.0],
            "af2_Yh3": y_h_cnts[3.0],
            "af2_Ybb": y_bb_cnts[3.0],
            "af2_Ybbcb": y_bbcb_30,
            "af2_Yeff_bbcb": y_eff_bbcb_30,
            "af2_Yres": y_bbcb_res,
            "af2_cleft_A": round(cleft_min, 1),
        })

    rows.sort(
        key=lambda r: (
            r["af2_Ybbcb"] < 140 or r["af2_X_bbcb25"] > 5 or r["af2_Xmin_bbcb"] < 1.2 or r["af2_cleft_A"] < 4.5,
            r["af2_pae_anc_bn"] - 0.03 * min(r["des_minC"], 55) - 0.008 * min(r["af2_Ybbcb"], 280) + 0.4 * r["af2_anc_bn_rmsd_A"],
        )
    )
    csv_out = af2_dir / "af2_summary.csv"
    if rows:
        with csv_out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        hdr = f"{'name':34s} {'minC':>4s} {'pLDDT':>5s} {'fPL':>5s} {'pTM':>5s} {'PAE_AB':>6s} {'rFus':>4s} {'abRMS':>5s} {'Ybbcb':>5s} {'aYbb':>4s} {'Xmin':>4s} {'X25':>3s} {'clf':>4s}"
        print(f"\n[AF2 SCORE] Wrote {csv_out}\n{hdr}\n" + "-" * len(hdr))
        for r in rows:
            print(
                f"{r['name'][:34]:34s} {r['des_minC']:4d} {r['af2_plddt']:5.1f} {r['af2_plddt_fus']:5.1f} "
                f"{r['af2_ptm']:5.3f} {r['af2_pae_anc_bn']:6.2f} {r['af2_fus_rmsd_A']:4.2f} "
                f"{r['af2_anc_bn_rmsd_A']:5.2f} {r['af2_Ybbcb']:5d} {r['af2_Ybb']:4d} {r['af2_Xmin_bbcb']:4.2f} {r['af2_X_bbcb25']:3d} {r['af2_cleft_A']:4.1f}"
            )
    return csv_out
