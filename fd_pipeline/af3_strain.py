"""Stage 5 (Optional): AlphaFold3 Strained Ternary Complex (THE = Target + Host + Effector) Mechanical Stress Test.

Prepares TH (Target+Host), HE (Host+Effector), and THE (Target+Host+Effector) AF3 complex predictions
for top-ranked designs, runs batch AF3 via RFD4-Proteina's AF3 Apptainer container, and computes the
4-way mechanical strain decomposition:
  - Fusion internal folding integrity (rFus_int)
  - Switch-Anchor <-> Binder rigid-body deformation (rAB vs TH), hinge bending angle Δθ (deg),
    Binder COM displacement (dBnCOM), and exact 7-residue sliding-window peak bend site
  - Target binding & displacement (r(Bn+Tgt), PAE(Bn<->Tgt), ipTM(Host<->Tgt))
  - Effector locking & Switch state (rSw_vs_X, rSw_vs_Y, r(Sw+Eff), PAE(Sw<->Eff))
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

from .evaluate import kabsch_rmsd as kabsch


def _load_any(p: Path) -> struc.AtomArray:
    if p.suffix.lower() in (".cif", ".mmcif"):
        return get_structure(CIFFile.read(str(p)), model=1)
    return PDBFile.read(str(p)).get_structure(model=1)


def _clean_chain(arr: struc.AtomArray, new_chain_id: str, keep_non_aa: bool = False) -> struc.AtomArray:
    el = np.char.upper(arr.element.astype(str))
    sub = arr[(el != "H") & (el != "D")].copy()
    if not keep_non_aa:
        sub = sub[struc.filter_amino_acids(sub)]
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


def _write_af3_cif(arr: struc.AtomArray, path: Path) -> str:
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
    with open(path, "a") as fh:
        fh.write(
            "\n#\n"
            "_pdbx_audit_revision_history.ordinal 1\n"
            "_pdbx_audit_revision_history.data_content_type 'Structure model'\n"
            "_pdbx_audit_revision_history.revision_date 2020-01-01\n"
            "#\n"
        )
    return str(path.resolve())


def _rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def _ca_of(arr: struc.AtomArray, chain_id: str) -> np.ndarray:
    return arr[(arr.chain_id == chain_id) & (arr.atom_name == "CA")].coord.astype(np.float64)


def prepare_af3_strain_manifest(
    samples_dir: Path,
    af2_summary_csv: Path,
    af3_dir: Path,
    scfg: dict,
    switch_y_pdb: Path,
    switch_chain: str = "A",
    effector_chain: str | None = "B",
    binder_chain: str = "A",
    target_chain: str = "B",
    top_n: int = 5,
    use_monomer_templates: bool = False,
) -> Path:
    """Select top-N designs (filtered by monomer AF2 rFus <= 0.8 A and PAE_AB) and write AF3 TH/HE/THE manifest."""
    if not effector_chain:
        raise ValueError("AF3 strained ternary (THE) stress test requires an effector chain in switch_y_pdb.")

    in_dir = af3_dir / "inputs"
    pred_dir = af3_dir / "af3_out"
    in_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    sw_y_raw = _load_any(switch_y_pdb)
    eff_c = _clean_chain(sw_y_raw[sw_y_raw.chain_id == effector_chain], "C")
    eff_b = _clean_chain(sw_y_raw[sw_y_raw.chain_id == effector_chain], "B")

    bt_raw = _load_any(Path(scfg["bt_pdb"]))
    bn_tpl_arr = _clean_chain(bt_raw[bt_raw.chain_id == binder_chain], "A")
    tg_arr = _clean_chain(bt_raw[bt_raw.chain_id == target_chain], "B", keep_non_aa=True)
    n_sw = int(scfg["n_switch"])
    n_bn = int((bn_tpl_arr.atom_name == "CA").sum())

    bn_tpl_cif = _write_af3_cif(bn_tpl_arr, in_dir / "tpl_binder_monomer.cif") if use_monomer_templates else None
    tg_tpl_cif = _write_af3_cif(tg_arr, in_dir / "tpl_target_monomer.cif") if use_monomer_templates else None

    with open(af2_summary_csv) as fh:
        af2_rows = list(csv.DictReader(fh))
    # Filter to well-folded monomers (rFus <= 0.8 A, Ybb >= 25) and sort by PAE_AB
    good = [
        r for r in af2_rows
        if float(r["af2_fus_rmsd_A"]) <= 0.8 and int(float(r["af2_Ybb"])) >= 25
    ]
    if not good:
        good = af2_rows
    good.sort(key=lambda r: float(r["af2_pae_anc_bn"]))
    picks = good[:top_n]

    manifest, meta = [], []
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
        host = _clean_chain(raw[raw.chain_id == "A"], "A")
        n_host = int((host.atom_name == "CA").sum())
        fus_len = n_host - n_sw - n_bn
        if fus_len <= 0:
            continue

        q_idx = list(range(n_sw + fus_len, n_host))
        t_idx = list(range(0, n_bn))
        tpl_th = (
            {"A": {"mmcif": bn_tpl_cif, "query_indices": q_idx, "template_indices": t_idx}, "B": tg_tpl_cif}
            if use_monomer_templates
            else None
        )
        tpl_he = (
            {"A": {"mmcif": bn_tpl_cif, "query_indices": q_idx, "template_indices": t_idx}}
            if use_monomer_templates
            else None
        )

        for state, arr, tpl in [
            ("TH", host + tg_arr, tpl_th),
            ("HE", host + eff_b, tpl_he),
            ("THE", host + tg_arr + eff_c, tpl_th),
        ]:
            jname = f"{dname}_{state}"
            cif_p = _write_af3_cif(arr, in_dir / f"{jname}.cif")
            payload = {"name": jname, "output_dir": str((pred_dir / jname).resolve()), "cif": cif_p}
            if tpl:
                payload["template"] = tpl
            manifest.append(payload)
            meta.append({
                "name": jname,
                "system": dname,
                "state": state,
                "sw_len": n_sw,
                "fus_len": fus_len,
                "bn_len": n_bn,
                "design_cif": str(des_cif.resolve()),
                "input_cif": cif_p,
            })

    man_p = af3_dir / "manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2))
    (af3_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[STAGE 5] Prepared {len(manifest)} AF3 strain complexes ({len(picks)} designs x TH/HE/THE) -> {man_p}")
    return man_p


def run_af3_strain_predictions(
    manifest_path: Path,
    rfd4_repo: Path,
    af3_sif: Path | None = None,
    af3_weights_dir: Path | None = None,
    num_recycles: int = 5,
) -> None:
    """Execute AF3 batch inference via Apptainer with cuDNN flash attention."""
    af3_sif = af3_sif or (rfd4_repo / "data_path/openfold3/runtime/of3_af3_refolding_env-cuda12.sif")
    af3_weights_dir = af3_weights_dir or (rfd4_repo / "data_path/alphafold3/weights")
    jax_cache = rfd4_repo / "data_path/alphafold3/jax_cache"
    jax_cache.mkdir(parents=True, exist_ok=True)
    if not af3_sif.exists():
        raise FileNotFoundError(f"AF3 container not found: {af3_sif} (pass --af3-sif)")

    env = os.environ.copy()
    binds = {str(rfd4_repo.resolve()), str(manifest_path.parent.resolve()), "/tmp"}
    bind_args = []
    for b in sorted(binds):
        bind_args.extend(["--bind", f"{b}:{b}"])

    cmd = [
        "apptainer", "run", "--nv",
        "--env", "XLA_PYTHON_CLIENT_PREALLOCATE=false",
        "--env", "JAX_PLATFORMS=cuda",
        "--env", f"AF3_MODEL_DIR={af3_weights_dir.resolve()}",
        "--env", f"AF3_JAX_CACHE_DIR={jax_cache.resolve()}",
        *bind_args,
        str(af3_sif.resolve()),
        "python", str((rfd4_repo / "src/rfproteina/af3/run_alphafold_batch.py").resolve()),
        f"--manifest={manifest_path.resolve()}",
        f"--model_dir={af3_weights_dir.resolve()}",
        f"--jax_compilation_cache_dir={jax_cache.resolve()}",
        f"--num_recycles={num_recycles}",
        "--num_diffusion_samples=1",
        "--flash_attention_implementation=cudnn",
        "--gpu_device=0",
        "--save_full_outputs=true",
    ]
    print(f"[STAGE 5] Running AF3 strained ternary batch inference ({num_recycles} recycles)...", flush=True)
    subprocess.run(cmd, env=env, check=True)


def analyze_af3_strain(
    af3_dir: Path,
    scfg: dict,
    switch_x_pdb: Path,
    switch_y_pdb: Path,
    anchor_res_ids: list[int],
    switch_chain: str = "A",
    effector_chain: str = "B",
    binder_chain: str = "A",
    target_chain: str = "B",
) -> Path:
    """Compute 4-way AF3 strained ternary (THE vs TH/HE) mechanical deformation decomposition."""
    meta = json.loads((af3_dir / "meta.json").read_text())
    pred_dir = af3_dir / "af3_out"
    anc0 = anchor_res_ids[0] - 1

    sw_x_ca = _ca_of(_load_any(switch_x_pdb), switch_chain)
    sw_y = _load_any(switch_y_pdb)
    sw_y_a_ca = _ca_of(sw_y, switch_chain)
    sw_y_e_ca = _ca_of(sw_y, effector_chain)
    sw_y_ae_ca = np.vstack([sw_y_a_ca, sw_y_e_ca])

    bt_ref = _load_any(Path(scfg["bt_pdb"]))
    bt_ref_ca = np.vstack([_ca_of(bt_ref, binder_chain), _ca_of(bt_ref, target_chain)])

    preds = {}
    for m in meta:
        name = m["name"]
        mdir = pred_dir / name
        cif_p = mdir / f"{name}_model.cif"
        sum_p = mdir / f"{name}_summary_confidences.json"
        if not cif_p.exists() or not sum_p.exists():
            continue
        preds[name] = {
            "meta": m,
            "arr": _load_any(cif_p),
            "sum": json.loads(sum_p.read_text()),
        }

    systems = []
    for m in meta:
        if m["system"] not in systems:
            systems.append(m["system"])

    print(
        f"\n{'design':36s} | {'TH:rX':>5s} {'rY':>5s} {'st':>2s} {'rBT':>4s} {'ipBT':>5s} | "
        f"{'HE:rSwY':>7s} {'rAB':>4s} | "
        f"{'THE:rSwY':>8s} {'rFus':>4s} {'rAB_T':>5s} {'bend':>6s} {'dBnC':>5s} {'rBT':>5s} {'pBT':>5s} | crack_res"
    )
    print("-" * 150)

    rows = []
    for sys_id in systems:
        p_th = preds.get(f"{sys_id}_TH")
        p_he = preds.get(f"{sys_id}_HE")
        p_the = preds.get(f"{sys_id}_THE")
        if not (p_th and p_he and p_the):
            continue
        m = p_the["meta"]
        n_sw, n_fus, n_bn = m["sw_len"], m["fus_len"], m["bn_len"]
        f_end = n_sw + n_fus

        des_a = _ca_of(_load_any(Path(m["design_cif"])), "A")
        th_a, th_b = _ca_of(p_th["arr"], "A"), _ca_of(p_th["arr"], "B")
        he_a = _ca_of(p_he["arr"], "A")
        the_a, the_b, the_c = _ca_of(p_the["arr"], "A"), _ca_of(p_the["arr"], "B"), _ca_of(p_the["arr"], "C")

        des_ab = np.vstack([des_a[anc0:n_sw], des_a[f_end:]])
        th_ab = np.vstack([th_a[anc0:n_sw], th_a[f_end:]])
        he_ab = np.vstack([he_a[anc0:n_sw], he_a[f_end:]])
        the_ab = np.vstack([the_a[anc0:n_sw], the_a[f_end:]])

        _, _, th_rSwX = kabsch(th_a[:n_sw], sw_x_ca)
        _, _, th_rSwY = kabsch(th_a[:n_sw], sw_y_a_ca)
        th_state = "Y!" if th_rSwY < th_rSwX else "X"
        _, _, th_rAB = kabsch(th_ab, des_ab)
        _, _, th_rBT = kabsch(np.vstack([th_a[f_end:], th_b]), bt_ref_ca)
        th_ipBT = float(p_th["sum"]["chain_pair_iptm"][0][1])

        _, _, he_rSwY = kabsch(he_a[:n_sw], sw_y_a_ca)
        _, _, he_rAB = kabsch(he_ab, des_ab)

        _, _, the_rSwX = kabsch(the_a[:n_sw], sw_x_ca)
        _, _, the_rSwY = kabsch(the_a[:n_sw], sw_y_a_ca)
        _, _, the_rFus = kabsch(the_a[n_sw:f_end], th_a[n_sw:f_end])
        _, _, the_rAB_th = kabsch(the_ab, th_ab)

        # Align Anchor(THE -> TH) to measure Binder rigid-body hinge angle Δθ and COM shift
        R_anc, t_anc, _ = kabsch(the_a[anc0:n_sw], th_a[anc0:n_sw])
        the_bn_al = the_a[f_end:] @ R_anc.T + t_anc
        R_bn, _, _ = kabsch(the_bn_al, th_a[f_end:])
        bend_deg = _rot_angle_deg(R_bn)
        dBn_com = float(np.linalg.norm(the_bn_al.mean(0) - th_a[f_end:].mean(0)))

        # 7-residue sliding-window local bend peak across Anchor + Fusion + Binder
        the_sub, th_sub = the_a[anc0:], th_a[anc0:]
        best_w, best_i = -1.0, anc0
        for i in range(0, len(the_sub) - 6):
            _, _, rw = kabsch(the_sub[i : i + 7], th_sub[i : i + 7])
            if rw > best_w:
                best_w, best_i = rw, anc0 + i + 3
        if best_i < n_sw:
            site = f"Anc:{best_i + 1}"
        elif best_i < f_end:
            site = f"Fus:{best_i + 1}({best_i - n_sw + 1}/{n_fus})"
        else:
            site = f"Bn:{best_i + 1}"

        _, _, the_rBT = kabsch(np.vstack([the_a[f_end:], the_b]), bt_ref_ca)
        _, _, the_rSE = kabsch(np.vstack([the_a[:n_sw], the_c]), sw_y_ae_ca)
        the_pBT = float(p_the["sum"]["chain_pair_pae_min"][0][1])

        flag = " [WARN:TH=StateY]" if th_state == "Y!" else (" [WARN:THE_not_Y]" if the_rSwY > 1.5 else "")
        print(
            f"{sys_id:36s} | {th_rSwX:5.2f} {th_rSwY:5.2f} {th_state:>2s} {th_rBT:4.2f} {th_ipBT:5.3f} | "
            f"{he_rSwY:7.2f} {he_rAB:4.2f} | "
            f"{the_rSwY:8.2f} {the_rFus:4.2f} {the_rAB_th:5.2f} {bend_deg:5.1f}° {dBn_com:4.1f}A {the_rBT:5.2f} {the_pBT:5.1f} | "
            f"{site} (w7={best_w:.2f}A){flag}"
        )
        rows.append({
            "design": sys_id,
            "th_rSwX": round(th_rSwX, 3), "th_rSwY": round(th_rSwY, 3), "th_state": th_state,
            "th_rAB": round(th_rAB, 3), "th_rBT": round(th_rBT, 3), "th_ipBT": round(th_ipBT, 3),
            "he_rSwY": round(he_rSwY, 3), "he_rAB": round(he_rAB, 3),
            "the_rSwX": round(the_rSwX, 3), "the_rSwY": round(the_rSwY, 3),
            "the_rFus": round(the_rFus, 3), "the_rAB_vs_TH": round(the_rAB_th, 3),
            "the_bend_deg": round(bend_deg, 2), "the_dBnCOM_A": round(dBn_com, 2),
            "the_rBT": round(the_rBT, 3), "the_pBT_min": round(the_pBT, 2),
            "the_rSE": round(the_rSE, 3), "crack_site": site, "crack_w7_A": round(best_w, 3),
        })

    out_csv = af3_dir / "the_strain_summary.csv"
    if rows:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[STAGE 5] Wrote AF3 strained ternary summary -> {out_csv}")
    return out_csv
