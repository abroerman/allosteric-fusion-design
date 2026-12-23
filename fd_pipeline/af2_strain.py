"""Stage 5 (Default): AF2 Model 1 (model_1_ptm + initial_guess) Strained Ternary Complex (THE) Stress Test.

Prepares geometry-accurate initial-guess TH (State-X Host + aligned Target), HE (State-Y grafted Host + aligned
Effector), and THE (State-Y grafted Host + aligned Target + aligned Effector) complexes for top AF2-validated
designs, predicts them using AF2 ``model_1_ptm`` (+200 chain breaks, ``initial_guess=True`` — avoiding AF3's
spontaneous State-Y folding of TH complexes and requiring zero AF3 weights), and audits:
  - Switch conformational state in TH, HE, and THE (explicitly flagging any State-Y TH confound or unswitched THE)
  - Fusion internal folding integrity (the_rFus)
  - Unconfounded rigid-body hinge bending Δθ & Binder COM shift (THE vs State-X TH AND THE vs Design)
  - Target displacement (th_rBT -> the_rBT, th_pae_BnTgt -> the_pae_BnTgt) & Effector locking (the_rSE, the_pae_SwEff)
  - Exact 7-residue sliding-window peak deformation site
"""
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

from .dock_seam import kabsch

STD20_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def _load_any(p: Path) -> struc.AtomArray:
    if p.suffix.lower() in (".cif", ".mmcif"):
        return get_structure(CIFFile.read(str(p)), model=1)
    return PDBFile.read(str(p)).get_structure(model=1)


def _clean_chain_aa(arr: struc.AtomArray, new_chain_id: str) -> struc.AtomArray:
    """Keep canonical 20-AA heavy atoms only (100% consistent with AF2 restype_3to1), renumbered 1..N."""
    el = np.char.upper(arr.element.astype(str))
    sub = arr[(el != "H") & (el != "D")].copy()
    sub = sub[struc.filter_amino_acids(sub)]
    sub = sub[np.isin(np.char.upper(sub.res_name.astype(str)), list(STD20_AA))]
    starts = struc.get_residue_starts(sub, add_exclusive_stop=True)
    new_rids = np.empty(len(sub), dtype=int)
    for i in range(len(starts) - 1):
        new_rids[starts[i] : starts[i + 1]] = i + 1
    sub.res_id = new_rids
    sub.chain_id[:] = new_chain_id
    for ann, val in [("b_factor", 0.0), ("occupancy", 1.0)]:
        if ann not in sub.get_annotation_categories():
            sub.set_annotation(ann, np.full(len(sub), val, dtype=np.float32))
    return sub


def _write_cif(arr: struc.AtomArray, path: Path) -> str:
    keep_cats = ["chain_id", "res_id", "ins_code", "res_name", "hetero", "atom_name", "element", "b_factor", "occupancy"]
    out = struc.AtomArray(len(arr))
    out.coord = arr.coord.astype(np.float32)
    for cat in keep_cats:
        if cat in arr.get_annotation_categories():
            out.set_annotation(cat, arr.get_annotation(cat))
        elif cat == "ins_code":
            out.set_annotation(cat, np.full(len(arr), "", dtype="<U1"))
        elif cat == "hetero":
            out.set_annotation(cat, np.zeros(len(arr), dtype=bool))
        elif cat == "b_factor":
            out.set_annotation(cat, np.zeros(len(arr), dtype=np.float32))
        elif cat == "occupancy":
            out.set_annotation(cat, np.ones(len(arr), dtype=np.float32))
    cf = CIFFile()
    set_structure(cf, out)
    cf.write(str(path))
    return str(path.resolve())


def _rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def _ca_of(arr: struc.AtomArray, chain_id: str | None = None) -> np.ndarray:
    m = arr.atom_name == "CA"
    if chain_id is not None:
        m = m & (arr.chain_id == chain_id)
    return arr[m].coord.astype(np.float64)


def _transform_arr(arr: struc.AtomArray, R: np.ndarray, t: np.ndarray) -> struc.AtomArray:
    out = arr.copy()
    out.coord = (out.coord.astype(np.float64) @ R.T + t).astype(np.float32)
    return out


def _graft_state_y_host(
    host_x: struc.AtomArray,
    sw_y_a: struc.AtomArray,
    sw_y_eff: struc.AtomArray,
    anchor_res_ids: list[int],
    moving_res_range: tuple[int, int],
) -> tuple[struc.AtomArray, struc.AtomArray]:
    """Align State-Y Switch + Effector onto Host Anchor and graft the moving domain onto Host Chain A."""
    lo_m, hi_m = int(moving_res_range[0]), int(moving_res_range[1])
    anc_arr = np.array(anchor_res_ids, dtype=int)
    h_anc_ca = host_x[np.isin(host_x.res_id, anc_arr) & (host_x.atom_name == "CA")].coord.astype(np.float64)
    y_anc_ca = sw_y_a[np.isin(sw_y_a.res_id, anc_arr) & (sw_y_a.atom_name == "CA")].coord.astype(np.float64)
    R, t = kabsch(y_anc_ca, h_anc_ca)
    eff_al = _transform_arr(sw_y_eff, R, t)

    # Graft State-Y coordinates for moving residues (lo_m..hi_m), preserving all remaining Host residues verbatim
    sw_y_mov = _transform_arr(sw_y_a[(sw_y_a.res_id >= lo_m) & (sw_y_a.res_id <= hi_m)], R, t)
    sw_y_mov.chain_id[:] = "A"
    host_pre = host_x[host_x.res_id < lo_m].copy()
    host_post = host_x[host_x.res_id > hi_m].copy()
    parts = [p for p in (host_pre, sw_y_mov, host_post) if len(p) > 0]
    host_y = parts[0]
    for p in parts[1:]:
        host_y = host_y + p
    return host_y, eff_al


def prepare_af2_strain_manifest(
    samples_dir: Path,
    af2_summary_csv: Path,
    strain_dir: Path,
    scfg: dict,
    switch_y_pdb: Path,
    anchor_res_ids: list[int],
    moving_res_range: tuple[int, int] = (1, 80),
    switch_chain: str = "A",
    effector_chain: str | None = "B",
    binder_chain: str = "A",
    target_chain: str = "B",
    top_n: int = 5,
    use_monomer_templates: bool = False,
) -> Path:
    """Select top-N well-folded AF2 monomers (rFus <= 0.8 A, Ybb >= 25) and write AF2 Model 1 IG manifest."""
    if not effector_chain:
        raise ValueError("Strained ternary (THE) stress test requires an effector chain in switch_y_pdb.")

    in_dir = strain_dir / "inputs"
    pred_dir = strain_dir / "af2_m1_out"
    in_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    sw_y_raw = _load_any(switch_y_pdb)
    sw_y_a = _clean_chain_aa(sw_y_raw[sw_y_raw.chain_id == switch_chain], "A")
    sw_y_eff_b = _clean_chain_aa(sw_y_raw[sw_y_raw.chain_id == effector_chain], "B")

    bt_raw = _load_any(Path(scfg["bt_pdb"]))
    bn_ref = _clean_chain_aa(bt_raw[bt_raw.chain_id == binder_chain], "A")
    tg_ref = _clean_chain_aa(bt_raw[bt_raw.chain_id == target_chain], "B")
    n_sw = int(scfg["n_switch"])
    n_bn = int((bn_ref.atom_name == "CA").sum())
    bn_ref_ca = _ca_of(bn_ref)

    bn_tpl_cif = _write_cif(bn_ref, in_dir / "tpl_binder_monomer.cif") if use_monomer_templates else None
    tg_tpl_cif = _write_cif(tg_ref, in_dir / "tpl_target_monomer.cif") if use_monomer_templates else None

    with open(af2_summary_csv) as fh:
        af2_rows = list(csv.DictReader(fh))
    good = [
        r for r in af2_rows
        if float(r["af2_fus_rmsd_A"]) <= 0.8 and int(float(r["af2_Ybb"])) >= 25
    ]
    if not good:
        good = af2_rows
    good.sort(key=lambda r: float(r["af2_pae_anc_bn"]))
    picks = good[:top_n]

    anc_start_0idx = min(int(r) for r in anchor_res_ids) - 1
    manifest = []
    for r in picks:
        dname = r["name"]
        cif_candidates = [
            samples_dir / dname / f"{dname}_generated.cif",
            samples_dir / f"{dname}_generated.cif",
        ]
        des_cif = next((c for c in cif_candidates if c.exists()), None)
        if des_cif is None:
            continue
        raw = _load_any(des_cif)
        host_x = _clean_chain_aa(raw[raw.chain_id == "A"], "A")
        n_host = int((host_x.atom_name == "CA").sum())
        fus_len = n_host - n_sw - n_bn
        if fus_len <= 0:
            continue

        # Geometry-accurate alignment of Target to Host Binder & State-Y Switch+Effector to Host Anchor
        h_bn_ca = _ca_of(host_x, "A")[n_sw + fus_len : n_sw + fus_len + n_bn]
        R_bt, t_bt = kabsch(bn_ref_ca, h_bn_ca)
        tg_al = _transform_arr(tg_ref, R_bt, t_bt)

        host_y, eff_b_al = _graft_state_y_host(host_x, sw_y_a, sw_y_eff_b, anchor_res_ids, moving_res_range)
        eff_c_al = eff_b_al.copy()
        eff_c_al.chain_id[:] = "C"

        q_idx = list(range(n_sw + fus_len, n_host))
        t_idx = list(range(0, n_bn))
        tpl_th = (
            {"A": {"mmcif": bn_tpl_cif, "query_indices": q_idx, "template_indices": t_idx}, "B": {"mmcif": tg_tpl_cif}}
            if use_monomer_templates
            else None
        )
        tpl_he = (
            {"A": {"mmcif": bn_tpl_cif, "query_indices": q_idx, "template_indices": t_idx}}
            if use_monomer_templates
            else None
        )

        for state, arr, tpl in [
            ("TH",  host_x + tg_al, tpl_th),
            ("HE",  host_y + eff_b_al, tpl_he),
            ("THE", host_y + tg_al + eff_c_al, tpl_th),
        ]:
            jname = f"{dname}_{state}"
            cif_p = _write_cif(arr, in_dir / f"{jname}.cif")
            manifest.append({
                "name": jname,
                "system": dname,
                "state": state,
                "sw_len": n_sw,
                "fus_len": fus_len,
                "bn_len": n_bn,
                "anchor_start_0idx": anc_start_0idx,
                "design_cif": str(des_cif.resolve()),
                "input_cif": cif_p,
                "initial_guess": True,
                "template": tpl,
            })

    man_p = strain_dir / "manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2))
    print(f"[AF2-STRAIN PREP] Prepared {len(manifest)} AF2 Model 1 IG complex jobs ({len(manifest)//3} designs x TH/HE/THE) -> {man_p}", flush=True)
    return man_p


def run_af2_strain_predictions(
    manifest_path: Path,
    strain_out_dir: Path,
    rfd4_repo: Path,
    af2_sif: Path | None = None,
    af2_model_dir: Path | None = None,
    af2_jax_cache: Path | None = None,
    af2_model_name: str = "model_1_ptm",
) -> None:
    """Run AF2 Model 1 IG worker inside RFD4-Proteina's AF2 Apptainer container (or local env)."""
    worker = Path(__file__).resolve().parent / "run_af2_strain_worker.py"
    model_dir = af2_model_dir or (rfd4_repo / "data_path/af2/model_dir")
    jax_cache = af2_jax_cache or (rfd4_repo / "data_path/af2/jax_cache")
    sif = af2_sif or (rfd4_repo / "data_path/alphafold2/runtime/alphafold2-pallas-cuda12-amd64.sif")
    jax_cache.mkdir(parents=True, exist_ok=True)
    strain_out_dir.mkdir(parents=True, exist_ok=True)

    if sif.exists():
        bind_roots = set()
        for p in [rfd4_repo, manifest_path.parent, strain_out_dir, worker.parent, model_dir, jax_cache]:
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
            "--env", f"TRITON_CACHE_DIR={os.environ.get('TMPDIR', '/tmp')}/af2_strain_triton",
            "--env", f"XDG_CACHE_HOME={os.environ.get('TMPDIR', '/tmp')}/af2_strain_xdg",
            "--env", "LD_LIBRARY_PATH=/.singularity.d/libs",
            "--env", f"PYTHONPATH=/app/alphafold:{rfd4_repo}/src/rfproteina/af2",
            "--env", f"RFD4_REPO={rfd4_repo}",
            "--env", f"AF2_MODEL_DIR={model_dir}",
            "--env", f"AF2_JAX_CACHE_DIR={jax_cache}",
            "--env", f"AF2_STRAIN_MODEL={af2_model_name}",
            *bind_args,
            str(sif), "/opt/conda/bin/python",
            str(worker), str(manifest_path), str(strain_out_dir),
        ]
        print(f"[AF2-STRAIN RUN] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    else:
        env = os.environ.copy()
        env["RFD4_REPO"] = str(rfd4_repo)
        env["AF2_MODEL_DIR"] = str(model_dir)
        env["AF2_JAX_CACHE_DIR"] = str(jax_cache)
        env["AF2_STRAIN_MODEL"] = str(af2_model_name)
        cmd = ["python", str(worker), str(manifest_path), str(strain_out_dir)]
        print(f"[AF2-STRAIN RUN] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, env=env, check=True)


def analyze_af2_strain(
    strain_dir: Path,
    scfg: dict,
    switch_x_pdb: Path,
    switch_y_pdb: Path,
    anchor_res_ids: list[int],
    switch_chain: str = "A",
    effector_chain: str = "B",
    binder_chain: str = "A",
    target_chain: str = "B",
    pred_subdir: str = "af2_m1_out",
) -> Path:
    """Compute unconfounded AF2 Model 1 TH/HE/THE mechanical strain decomposition and Switch X/Y state audit."""
    manifest = json.loads((strain_dir / "manifest.json").read_text())
    pred_dir = strain_dir / pred_subdir

    sw_x_raw = _load_any(switch_x_pdb)
    sw_x_ca = _ca_of(_clean_chain_aa(sw_x_raw[sw_x_raw.chain_id == switch_chain], "A"))
    sw_y_raw = _load_any(switch_y_pdb)
    sw_y_a_ca = _ca_of(_clean_chain_aa(sw_y_raw[sw_y_raw.chain_id == switch_chain], "A"))
    sw_y_e_ca = _ca_of(_clean_chain_aa(sw_y_raw[sw_y_raw.chain_id == effector_chain], "B"))
    sw_y_ae_ca = np.vstack([sw_y_a_ca, sw_y_e_ca])

    bt_raw = _load_any(Path(scfg["bt_pdb"]))
    bt_ref = np.vstack([
        _ca_of(_clean_chain_aa(bt_raw[bt_raw.chain_id == binder_chain], "A")),
        _ca_of(_clean_chain_aa(bt_raw[bt_raw.chain_id == target_chain], "B")),
    ])

    by_sys: dict[str, dict[str, dict]] = {}
    for m in manifest:
        by_sys.setdefault(m["system"], {})[m["state"]] = m

    def _krmsd(P: np.ndarray, Q: np.ndarray) -> float:
        R, t = kabsch(P, Q)
        return float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=-1))))

    anc_0idx = np.array([int(r) - 1 for r in anchor_res_ids], dtype=int)
    anc_lo = int(anc_0idx[0])

    hdr = (
        f"{'system':30s} | {'TH:rX':>5s} {'rY':>5s} {'st':>2s} {'rBT':>4s} {'pBT':>4s} | "
        f"{'HE:rY':>5s} {'pSE':>4s} | "
        f"{'THE:rY':>6s} {'rFus':>4s} {'rAB':>4s} {'bTH':>5s} {'dBn':>4s} {'bDes':>5s} {'rBT':>4s} {'pBT':>5s} {'pSE':>4s} | peak_site"
    )
    print(f"\n[AF2-M1-IG STRAIN ANALYSIS]\n{hdr}\n" + "-" * len(hdr))

    rows = []
    for sys_name, states in by_sys.items():
        if not all(k in states for k in ("TH", "HE", "THE")):
            continue
        m_th, m_he, m_the = states["TH"], states["HE"], states["THE"]
        paths = [(pred_dir / f"{m['name']}_model.pdb", pred_dir / f"{m['name']}_summary.json") for m in (m_th, m_he, m_the)]
        if not all(p.exists() and s.exists() for p, s in paths):
            continue

        th_arr, th_sum = _load_any(paths[0][0]), json.loads(paths[0][1].read_text())
        he_arr, he_sum = _load_any(paths[1][0]), json.loads(paths[1][1].read_text())
        the_arr, the_sum = _load_any(paths[2][0]), json.loads(paths[2][1].read_text())

        sw_len, fus_len, bn_len = int(m_th["sw_len"]), int(m_th["fus_len"]), int(m_th["bn_len"])
        raw_des = _load_any(Path(m_th["design_cif"]))
        des_ca = _ca_of(_clean_chain_aa(raw_des[raw_des.chain_id == "A"], "A"))

        i_sw = np.arange(0, sw_len)
        i_fus = np.arange(sw_len, sw_len + fus_len)
        i_bn = np.arange(sw_len + fus_len, sw_len + fus_len + bn_len)
        i_ab = np.concatenate([anc_0idx, i_bn])

        th_a, th_b = _ca_of(th_arr, "A"), _ca_of(th_arr, "B")
        he_a = _ca_of(he_arr, "A")
        the_a, the_b, the_c = _ca_of(the_arr, "A"), _ca_of(the_arr, "B"), _ca_of(the_arr, "C")

        th_rSwX = _krmsd(th_a[i_sw], sw_x_ca)
        th_rSwY = _krmsd(th_a[i_sw], sw_y_a_ca)
        th_state = "Y!" if th_rSwY < th_rSwX else "X"
        th_rAB = _krmsd(th_a[i_ab], des_ca[i_ab])
        th_rBT = _krmsd(np.vstack([th_a[i_bn], th_b]), bt_ref) if len(th_b) + bn_len == len(bt_ref) else float("nan")
        th_pBT = float(th_sum.get("pae_bn_tgt") or float("nan"))

        he_rSwY = _krmsd(he_a[i_sw], sw_y_a_ca)
        he_rAB = _krmsd(he_a[i_ab], des_ca[i_ab])
        he_pSE = float(he_sum.get("pae_sw_eff") or float("nan"))

        the_rSwX = _krmsd(the_a[i_sw], sw_x_ca)
        the_rSwY = _krmsd(the_a[i_sw], sw_y_a_ca)
        the_rFus = _krmsd(the_a[i_fus], th_a[i_fus])
        the_rAB = _krmsd(the_a[i_ab], th_a[i_ab])
        the_rBT = _krmsd(np.vstack([the_a[i_bn], the_b]), bt_ref) if len(the_b) + bn_len == len(bt_ref) else float("nan")
        the_rSE = _krmsd(np.vstack([the_a[i_sw], the_c]), sw_y_ae_ca) if len(the_c) + sw_len == len(sw_y_ae_ca) else float("nan")
        the_pBT = float(the_sum.get("pae_bn_tgt") or float("nan"))
        the_pSE = float(the_sum.get("pae_sw_eff") or float("nan"))

        def _bend_vs(ref_a: np.ndarray) -> tuple[float, float]:
            R_a, t_a = kabsch(the_a[anc_0idx], ref_a[anc_0idx])
            al = the_a @ R_a.T + t_a
            R_rel, _ = kabsch(al[i_bn], ref_a[i_bn])
            dcom = float(np.linalg.norm(al[i_bn].mean(0) - ref_a[i_bn].mean(0)))
            return _rot_angle_deg(R_rel), dcom

        bend_th, dcom_th = _bend_vs(th_a)
        bend_des, dcom_des = _bend_vs(des_ca)

        sub_the, sub_th = the_a[anc_lo:], th_a[anc_lo:]
        win_rmsd = [(anc_lo + idx + 4, _krmsd(sub_the[idx : idx + 7], sub_th[idx : idx + 7])) for idx in range(len(sub_the) - 6)]
        peak_res, peak_wr = max(win_rmsd, key=lambda x: x[1])
        if peak_res <= sw_len:
            reg = f"Anc:{peak_res}"
        elif peak_res <= sw_len + fus_len:
            reg = f"Fus:{peak_res}({peak_res - sw_len}/{fus_len})"
        else:
            reg = f"Bn:{peak_res}(+{peak_res - sw_len - fus_len})"

        flag = ""
        if th_state == "Y!":
            flag = " [WARN:TH=StateY]"
        elif the_rSwY > 1.5:
            flag = " [WARN:THE_not_Y]"

        print(
            f"{sys_name[:30]:30s} | {th_rSwX:5.2f} {th_rSwY:5.2f} {th_state:>2s} {th_rBT:4.2f} {th_pBT:4.1f} | "
            f"{he_rSwY:5.2f} {he_pSE:4.1f} | "
            f"{the_rSwY:6.2f} {the_rFus:4.2f} {the_rAB:4.2f} {bend_th:4.1f}° {dcom_th:4.1f} {bend_des:4.1f}° "
            f"{the_rBT:4.2f} {the_pBT:5.2f} {the_pSE:4.1f} | {reg} (w7={peak_wr:.2f}){flag}"
        )
        rows.append({
            "system": sys_name, "fus_len": fus_len,
            "th_rSwX": round(th_rSwX, 2), "th_rSwY": round(th_rSwY, 2), "th_state": th_state,
            "th_rAB": round(th_rAB, 2), "th_rBT": round(th_rBT, 2), "th_pae_BnTgt": round(th_pBT, 2),
            "he_rSwY": round(he_rSwY, 2), "he_rAB": round(he_rAB, 2), "he_pae_SwEff": round(he_pSE, 2),
            "the_rSwX": round(the_rSwX, 2), "the_rSwY": round(the_rSwY, 2),
            "the_rFus": round(the_rFus, 2), "the_rAB_vs_TH": round(the_rAB, 2),
            "the_bend_vs_TH_deg": round(bend_th, 1), "the_dBnCOM_vs_TH_A": round(dcom_th, 2),
            "the_bend_vs_des_deg": round(bend_des, 1), "the_dBnCOM_vs_des_A": round(dcom_des, 2),
            "the_rBT": round(the_rBT, 2), "the_pae_BnTgt": round(the_pBT, 2),
            "the_rSE": round(the_rSE, 2), "the_pae_SwEff": round(the_pSE, 2),
            "peak_bend_site": reg, "peak_w7_rmsd": round(peak_wr, 2),
        })

    csv_p = strain_dir / "the_strain_summary.csv"
    if rows:
        with csv_p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        n_x = sum(1 for r in rows if r["th_state"] == "X" and r["th_rSwX"] <= 1.5)
        n_y = sum(1 for r in rows if r["th_state"] == "Y!")
        print(f"\n[AF2-STRAIN ANALYZE] TH clean State X: {n_x}/{len(rows)} | TH State Y!: {n_y}/{len(rows)} -> {csv_p}")
    return csv_p
