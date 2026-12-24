"""One-command CLI for automated allosteric fusion design (Pipeline v5)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from .af2_strain import analyze_af2_strain, prepare_af2_strain_manifest, run_af2_strain_predictions
from .af2_validate import prepare_af2_manifest, run_af2_predictions, score_af2_outputs
from .af3_strain import analyze_af3_strain, prepare_af3_strain_manifest, run_af3_strain_predictions
from .direct_binder import (
    build_denovo_annotated_cifs,
    build_partial_diffusion_cifs,
    dock_switch_for_denovo_binder,
    load_canonical_target_biotite,
    load_target_clouds,
)
from .direct_eval import (
    export_state_y_overlay,
    rank_direct_docks_empirically,
    run_direct_af2_rigidity,
    run_direct_af3_eval,
    run_direct_counterscreen,
)
from .dock_seam import (
    compress_ranges,
    compute_broad_binder_wall,
    dock_seam_aligned,
    load_switch_data,
    parse_res_spec,
    prepare_dropin_complex,
)
from .evaluate import evaluate_run_directory


def build_monomer_stage2_yaml(
    sys_name: str,
    scfg: dict,
    sw: dict,
    docks: list[dict],
    lengths: list[str],
    out_yaml: Path,
    anchor_res_ids: list[int],
    stage2_mode: str = "se3_moving_crd",
    bn_buried_k: int = 18,
) -> Path:
    n_switch = int(scfg["n_switch"])
    n_binder = int(scfg["n_binder"])
    mut_sw = set(int(r) for r in sw["mutable_face_res_ids"])
    sw_fixed = [r for r in range(1, n_switch + 1) if r not in mut_sw]
    base_bn_fixed = [r + n_switch for r in scfg["binder_fixed_renum"]]
    sw_face_str = compress_ranges(sw["mutable_face_res_ids"])
    clean_cleft = sw["cleft_exposed_rids"]
    bn_if_all = [r + n_switch for r in scfg["binder_if_exposed_renum"]]

    bn_start, bn_end = n_switch + 1, n_switch + n_binder
    use_broad = stage2_mode in ("se3_moving_crd", "broad_fixed")
    blocks = []
    for dinfo in docks:
        d_idx = int(dinfo["dock_idx"])
        cif_abs = Path(dinfo["cif_path"]).resolve()
        if use_broad:
            broad = compute_broad_binder_wall(
                cif_path=cif_abs,
                n_switch=n_switch,
                anchor_res_ids=anchor_res_ids,
                k_buried=bn_buried_k,
            )
            bn_wall_rids = broad["broad_wall"]
            unlock_set = set(broad["unlock_seq"])
            bn_fixed_this = [r for r in base_bn_fixed if r not in unlock_set]
            bn_if_clean = broad["bn_if_exposed"]
        else:
            bn_wall_rids = dinfo["bn_wall_rids"]
            bn_fixed_this = base_bn_fixed
            bn_if_clean = [r for r in bn_if_all if r not in set(bn_wall_rids)]

        a_fixed_str = compress_ranges(sw_fixed + bn_fixed_this)
        all_exposed = compress_ranges(clean_cleft + bn_if_clean)
        bn_wall_str = compress_ranges(bn_wall_rids)

        for rng_str in lengths:
            lbl = "len" + rng_str.replace("-", "_")
            spec_name = f"{sys_name}_dock{d_idx:02d}_{lbl}"
            lines = [
                f"{spec_name}:",
                f"  input: {cif_abs}",
                f'  contig: "A1-{n_switch}, FUS:{rng_str}, A{bn_start}-{bn_end}"',
                "  conditions:",
                "    C_CRD:",
                "      true:",
                f'        - select: "sel(\'A/*/[1-{n_switch - 1}, {bn_start + 1}-{bn_end}]/[N,CA,C,O]\')"',
                "    C_SEQ:",
                "      true:",
                f'        - select: "sel(\'A/*/{a_fixed_str}\')"',
                "    C_SEQ_PROB_CYS:",
                "      0.0:",
                '        - select: "sel(\'*/FUS\')"',
                "    C_RAS:",
                "      EXPOSED:",
                f'        - select: "sel(\'A/*/{all_exposed}\')"',
                "      BURIED:",
                f'        - select: "sel(\'A/*/{sw_face_str}/[N,CA,C,O]\')"',
                f'        - select: "sel(\'A/*/{bn_wall_str}/[N,CA,C,O]\')"',
            ]
            blocks.append("\n".join(lines) + "\n")

    out_yaml.write_text("\n".join(blocks))
    return out_yaml


def _extract_dock_idx(name: str) -> int | None:
    m = re.search(r"_dock(\d+)_", name)
    return int(m.group(1)) if m else None


def rank_docks_empirically(
    docks: list[dict],
    eval_csv: Path,
    af2_summary_csv: Path | None = None,
    promote_k: int = 3,
) -> tuple[list[dict], list[dict]]:
    """Stage-1.5 empirical dockability scorer.

    Ranks Stage-1 docks by how well RFD4-Proteina actually fuses them (using AF2 monomer PAE_AB,
    fusion RMSD, post-AF2 State-Y/State-X clash, and continuous-core minC when AF2 is available,
    falling back to Stage-3 backbone minC / cut_kEnd / clash geometry when AF2 is skipped).
    """
    dock_by_idx = {int(d["dock_idx"]): d for d in docks}
    eval_rows = list(csv.DictReader(eval_csv.open())) if eval_csv.exists() else []
    eval_by_dock: dict[int, list[dict]] = defaultdict(list)
    for r in eval_rows:
        di = _extract_dock_idx(r["design"])
        if di is not None:
            eval_by_dock[di].append(r)

    af2_by_dock: dict[int, list[dict]] = defaultdict(list)
    if af2_summary_csv is not None and af2_summary_csv.exists():
        for r in csv.DictReader(af2_summary_csv.open()):
            di = _extract_dock_idx(r["name"])
            if di is not None:
                af2_by_dock[di].append(r)

    ranking = []
    for di, dinfo in sorted(dock_by_idx.items()):
        erows = eval_by_dock.get(di, [])
        arows = af2_by_dock.get(di, [])
        if arows:
            best_pae = min(float(r["af2_pae_anc_bn"]) for r in arows)
            mean_pae = sum(float(r["af2_pae_anc_bn"]) for r in arows) / len(arows)
            best_rfus = min(float(r["af2_fus_rmsd_A"]) for r in arows)
            best_minc = max(int(r["des_minC"]) for r in arows)
            best_ybb = max(int(r.get("af2_Ybbcb", r["af2_Ybb"])) for r in arows)
            def _pass_x_y(r):
                if "af2_X_bbcb25" in r and "af2_Ybbcb" in r:
                    return int(r["af2_Ybbcb"]) >= 80 and int(r["af2_X_bbcb25"]) <= 4
                return int(r["af2_Ybb"]) >= 35 and int(r["af2_Xcl"]) <= 15
            n_pass = sum(
                1
                for r in arows
                if _pass_x_y(r)
                and float(r["af2_pae_anc_bn"]) <= 8.0
                and int(r["des_minC"]) >= 25
                and float(r["af2_fus_rmsd_A"]) <= 0.8
            )
            n_p5 = sum(
                1
                for r in arows
                if _pass_x_y(r)
                and float(r["af2_pae_anc_bn"]) <= 5.0
                and float(r["af2_fus_rmsd_A"]) <= 0.8
            )
            # Composite empirical dockability score (higher is better)
            emp_score = (
                n_pass * 20.0
                + n_p5 * 15.0
                + max(0.0, 14.0 - best_pae) * 4.0
                + max(0.0, 14.0 - mean_pae) * 1.5
                + min(best_minc, 55) * 0.45
                + min(best_ybb, 280) * 0.06
                - (8.0 if best_rfus > 0.8 else 0.0)
            )
            ranking.append({
                "dock_idx": di,
                "mode": "af2",
                "emp_score": round(emp_score, 2),
                "n_probe": len(arows),
                "n_pass": n_pass,
                "n_p5": n_p5,
                "best_pae": round(best_pae, 2),
                "mean_pae": round(mean_pae, 2),
                "best_rfus": round(best_rfus, 2),
                "best_minc": best_minc,
                "best_ybb": best_ybb,
                "static_score": round(float(dinfo.get("score", 0.0)), 1),
            })
        elif erows:
            best_minc = max(int(r["min_cut_H"]) for r in erows)
            best_kend = max(int(r["cut_kEnd_H"]) for r in erows)
            best_ybb = max(int(r["state_y_bb_3p0A"]) for r in erows)
            n_geom = sum(
                1
                for r in erows
                if int(r["state_y_bb_3p0A"]) >= 35
                and int(r["state_x_clash_2p5A"]) <= 15
                and int(r["cleft_clash_3p0A"]) == 0
                and int(r["min_cut_H"]) >= 25
            )
            emp_score = n_geom * 20.0 + min(best_minc, 55) * 1.2 + min(best_kend, 80) * 0.4 + min(best_ybb, 140) * 0.1
            ranking.append({
                "dock_idx": di,
                "mode": "backbone",
                "emp_score": round(emp_score, 2),
                "n_probe": len(erows),
                "n_pass": n_geom,
                "n_p5": 0,
                "best_pae": None,
                "mean_pae": None,
                "best_rfus": None,
                "best_minc": best_minc,
                "best_ybb": best_ybb,
                "static_score": round(float(dinfo.get("score", 0.0)), 1),
            })

    ranking.sort(key=lambda x: x["emp_score"], reverse=True)
    promoted = [dock_by_idx[r["dock_idx"]] for r in ranking[:promote_k]]
    if not promoted:
        promoted = docks[:promote_k]
    return promoted, ranking


def _run_rfd4_stage2(
    rfd4_bin: str,
    rfd4_repo: Path,
    spec_yaml: Path,
    gen_dir: Path,
    num_replicates: int,
    seed: int,
    args: argparse.Namespace,
    sw: dict,
    anchor_res: list[int],
    mutable_res: list[int],
    moving_range: tuple[int, int],
    eff_chain: str | None,
) -> None:
    gen_dir.mkdir(parents=True, exist_ok=True)
    anc_list = "[" + ",".join(str(r) for r in anchor_res) + "]"
    mut_list = "[" + ",".join(str(r) for r in mutable_res) + "]"
    mov_list = f"[{moving_range[0]},{moving_range[1]}]"

    guid_map = {
        "se3_moving_crd": "state_y_clash_v4_bbcb",
        "broad_fixed": "state_y_clash_v2_broad_fixed",
        "v1_fixed": "state_y_clash_fusion_monomer",
    }
    guid_name = guid_map[args.stage2_mode]

    cmd = [
        rfd4_bin,
        f"inputs={spec_yaml}",
        f"out_dir={gen_dir}",
        f"num_replicates={num_replicates}",
        "batch_size=1",
        f"recycle_strategy={args.recycle_strategy}",
        f"+guidance={guid_name}",
        f"guidance.metrics.state_y_clash.switch_x_pdb={args.switch_x.resolve()}",
        f"guidance.metrics.state_y_clash.switch_y_pdb={args.switch_y.resolve()}",
        f"guidance.metrics.state_y_clash.switch_chain={args.switch_chain}",
        f"guidance.metrics.state_y_clash.effector_chain={'null' if eff_chain is None else eff_chain}",
        f"guidance.metrics.state_y_clash.n_switch_residues={sw['n_switch']}",
        f"guidance.metrics.state_y_clash.anchor_res_ids={anc_list}",
        f"guidance.metrics.state_y_clash.mutable_face_res_ids={mut_list}",
        f"guidance.metrics.state_y_clash.moving_res_range={mov_list}",
        f"guidance.metrics.state_y_clash.binder_target_pdbs=[{args.binder_target.resolve()}]",
        f"guidance.metrics.state_y_clash.penalize_effector_clash={'true' if args.penalize_effector_clash else 'false'}",
        f"guidance.metrics.state_y_clash.bn_patch_top_k={args.bn_buried_k if args.stage2_mode != 'v1_fixed' else 10}",
        "~metrics",
        "compile_lengths=null",
        "compress_outputs=false",
        "prevalidate_inputs=true",
        f"seed={seed}",
    ]
    if args.stage2_mode == "se3_moving_crd":
        cmd.extend([
            f"guidance.metrics.state_y_clash.se3_min_y_bbcb={args.se3_min_y_bbcb}",
            f"guidance.metrics.state_y_clash.se3_x_tg_min_A={args.se3_x_tg_min}",
            f"guidance.metrics.state_y_clash.se3_t_start={args.se3_t_start}",
            f"guidance.metrics.state_y_clash.se3_t_end={args.se3_t_end}",
        ])

    print(f"  CMD: {' '.join(cmd)}\n", flush=True)
    subprocess.run(cmd, cwd=str(rfd4_repo), check=True)


def _hydra_str(val: str | None) -> str:
    if val is None or val == "":
        return "null"
    return f'"{val}"'


def _run_rfd4_direct_stage(
    rfd4_bin: str,
    rfd4_repo: Path,
    inputs_yaml: Path,
    gen_dir: Path,
    num_replicates: int,
    seed: int,
    args: argparse.Namespace,
    sw: dict,
    anchor_res: list[int],
    mutable_res: list[int],
    moving_range: tuple[int, int],
    eff_chain: str | None,
    partial_diffusion: bool = False,
) -> None:
    gen_dir.mkdir(parents=True, exist_ok=True)
    anc_list = "[" + ",".join(str(r) for r in anchor_res) + "]"
    mut_list = "[" + ",".join(str(r) for r in mutable_res) + "]"
    mov_list = f"[{moving_range[0]},{moving_range[1]}]"

    guid_name = "direct_binder_v5_pd" if partial_diffusion else "direct_binder_v5_gentle"
    cmd = [
        rfd4_bin,
        f"inputs={inputs_yaml}",
        f"out_dir={gen_dir}",
        f"num_replicates={num_replicates}",
        "batch_size=1",
        f"recycle_strategy={args.recycle_strategy}",
        f"+guidance={guid_name}",
        f"guidance.metrics.direct_switch_binder.switch_x_pdb={args.switch_x.resolve()}",
        f"guidance.metrics.direct_switch_binder.switch_y_pdb={args.switch_y.resolve()}",
        f"guidance.metrics.direct_switch_binder.target_cif={args.target.resolve()}",
        f"guidance.metrics.direct_switch_binder.switch_chain={args.switch_chain}",
        f"guidance.metrics.direct_switch_binder.effector_chain={'null' if eff_chain is None else eff_chain}",
        f"guidance.metrics.direct_switch_binder.n_switch_residues={sw['n_switch']}",
        f"guidance.metrics.direct_switch_binder.anchor_res_ids={anc_list}",
        f"guidance.metrics.direct_switch_binder.mutable_face_res_ids={mut_list}",
        f"guidance.metrics.direct_switch_binder.moving_res_range={mov_list}",
        f"guidance.metrics.direct_switch_binder.target_keep_spec={_hydra_str(args.target_keep)}",
        f"guidance.metrics.direct_switch_binder.target_free_spec={_hydra_str(args.target_free_res)}",
        f"guidance.metrics.direct_switch_binder.target_clash_spec={_hydra_str(args.target_clash_spec)}",
        f"guidance.metrics.direct_switch_binder.penalize_effector_clash={'true' if args.penalize_effector_clash else 'false'}",
        f"guidance.metrics.direct_switch_binder.se3_min_y_bbcb={args.se3_min_y_bbcb}",
        f"guidance.metrics.direct_switch_binder.se3_x_tg_min_A={args.se3_x_tg_min}",
        "~metrics",
        "compile_lengths=null",
        "compress_outputs=false",
        "prevalidate_inputs=true",
        f"seed={seed}",
    ]
    if partial_diffusion:
        cmd.extend([
            f"partial_t_backbone={args.pd_t_bb}",
            f"partial_t_latent={args.pd_t_ll}",
            f"guidance.metrics.direct_switch_binder.se3_t_start={args.pd_t_bb}",
        ])
    else:
        cmd.extend([
            f"guidance.metrics.direct_switch_binder.se3_t_start={args.se3_t_start}",
            f"guidance.metrics.direct_switch_binder.se3_t_end={args.se3_t_end}",
        ])

    print(f"  CMD: {' '.join(cmd)}\n", flush=True)
    subprocess.run(cmd, cwd=str(rfd4_repo), check=True)


def _parse_counterscreen_arg(raw_items: list[str] | None) -> list[tuple[str, Path, str | None]]:
    """Parse --counterscreen-states items of form 'name=/path/to/target.cif' or 'name=/path/to/target.cif|A:803-850,C:1-171'."""
    out: list[tuple[str, Path, str | None]] = []
    for item in raw_items or []:
        if "=" not in item:
            raise ValueError(f"Expected 'state_name=/path/to/target.cif[|keep_spec]', got '{item}'")
        name, rest = item.split("=", 1)
        if "|" in rest:
            p_str, keep = rest.split("|", 1)
            out.append((name.strip(), Path(p_str.strip()).resolve(), keep.strip() or None))
        else:
            out.append((name.strip(), Path(rest.strip()).resolve(), None))
    return out


def _run_denovo_binder_pipeline(
    args: argparse.Namespace,
    out_dir: Path,
    sw: dict,
    anchor_res: list[int],
    mutable_res: list[int],
    moving_range: tuple[int, int],
    eff_chain: str | None,
) -> None:
    """Pipeline v5 direct de novo switch-fused binder generation workflow (Stages 1 -> 1.5 -> 2 -> 2.5 PD -> 3 AF3/CS -> 4 AF2)."""
    if args.target is None:
        raise ValueError("--design-mode denovo_binder requires --target /path/to/target.cif|pdb")

    n_docks = args.n_docks if args.n_docks is not None else (3 if args.dock_mode == "top3" else 12)
    if args.num_replicates is not None:
        num_reps = args.num_replicates
    elif args.dock_mode == "wide":
        num_reps = 4
    elif args.dock_mode == "funnel":
        num_reps = args.funnel_reps
    else:
        num_reps = 8

    binder_lengths = args.binder_lengths or ["105-130"]

    print(
        f"[STAGE 0: v5 DENOVO BINDER] Target={args.target} | Switch={sw['n_switch']} aa "
        f"| dock_mode={args.dock_mode} n_docks={n_docks} binder_lengths={binder_lengths} "
        f"| hotspots={args.hotspots} free_res={args.target_free_res} clash_spec={args.target_clash_spec}"
    )
    canon_aa = load_canonical_target_biotite(args.target, target_keep_spec=args.target_keep)
    tg_clouds = load_target_clouds(
        canon_aa=canon_aa,
        target_free_spec=args.target_free_res,
        target_clash_spec=args.target_clash_spec,
        hotspot_spec=args.hotspots,
    )

    print(
        f"\n[STAGE 1: v5 DIRECT DOCK] Docking Switch against {'seed binder(s)' if args.seed_binders else 'bare target+hotspots'} "
        f"({args.dock_rotations} SO(3), {args.dock_workers} workers -> top {n_docks} diverse poses)..."
    )
    docks = dock_switch_for_denovo_binder(
        sys_name=args.name,
        canon_aa=canon_aa,
        tg_clouds=tg_clouds,
        sw=sw,
        out_dir=out_dir,
        seed_binders=args.seed_binders,
        seed_binder_chain=args.seed_binder_chain,
        n_top=n_docks,
        n_rotations=args.dock_rotations,
        n_workers=args.dock_workers,
        seed=args.seed + 735,
    )

    inputs_yaml, coi_chain = build_denovo_annotated_cifs(
        sys_name=args.name,
        target_path=args.target,
        switch_x_pdb=args.switch_x,
        switch_chain=args.switch_chain,
        sw=sw,
        docks=docks,
        binder_lengths=binder_lengths,
        out_dir=out_dir / "stage1_inputs",
        target_keep_spec=args.target_keep,
        target_free_spec=args.target_free_res,
        hotspot_spec=args.hotspots,
        hb_acceptor_spec=args.hb_acceptors,
        hb_donor_spec=args.hb_donors,
        target_buried_spec=args.target_buried,
        dianionic_phos=args.dianionic_phos,
        switch_face_rasa_mode=args.switch_face_rasa_mode,
        no_cys=args.no_cys,
    )

    if args.stage1_only:
        print(f"[DONE] --stage1-only set; validated direct de novo CIFs written -> {inputs_yaml}")
        return

    rfd4_repo = args.rfd4_repo.resolve()
    rfd4_bin = shutil.which("rfd4-generate") or str(rfd4_repo / ".venv/bin/rfd4-generate")
    if not Path(rfd4_bin).exists():
        raise FileNotFoundError(
            f"Could not find rfd4-generate at '{rfd4_bin}'. Activate RFD4-Proteina's venv or pass --rfd4-repo /path/to/RFD4-Proteina."
        )

    # Optional Stage-1.5 Empirical Dockability Probe (AF3-ranked!)
    stage2_yaml = inputs_yaml
    stage2_seed = args.seed
    if args.dock_mode == "funnel":
        probe_dir = out_dir / "stage1_5_probe"
        print(f"\n[STAGE 1.5] Probing all {len(docks)} Switch docks ({args.funnel_probe_reps} reps/spec) + AF3 ranking...")
        _run_rfd4_direct_stage(
            rfd4_bin=rfd4_bin,
            rfd4_repo=rfd4_repo,
            inputs_yaml=inputs_yaml,
            gen_dir=probe_dir / "gen",
            num_replicates=args.funnel_probe_reps,
            seed=args.seed,
            args=args,
            sw=sw,
            anchor_res=anchor_res,
            mutable_res=mutable_res,
            moving_range=moving_range,
            eff_chain=eff_chain,
            partial_diffusion=False,
        )
        probe_eval_csv = run_direct_af3_eval(
            samples_dir=probe_dir / "gen" / "inference_samples",
            out_dir=probe_dir / "af3_eval",
            coi_chain=coi_chain,
            sw=sw,
            anchor_res_ids=anchor_res,
            mutable_face_res_ids=mutable_res,
            rfd4_repo=rfd4_repo,
            target_free_spec=args.target_free_res,
            target_clash_spec=args.target_clash_spec,
            af3_sif=args.af3_sif,
            af3_weights_dir=args.af3_weights_dir,
            skip_af3=args.skip_af3,
        )
        promoted_docks, dock_ranking = rank_direct_docks_empirically(
            docks=docks,
            eval_csv=probe_eval_csv,
            promote_k=min(args.funnel_promote, len(docks)),
        )
        (out_dir / "stage1_5_dock_ranking.json").write_text(json.dumps(dock_ranking, indent=2) + "\n")
        print(f"[STAGE 1.5] Promoted top {len(promoted_docks)} docks: {[d['dock_id'] for d in promoted_docks]}", flush=True)
        stage2_yaml, _ = build_denovo_annotated_cifs(
            sys_name=args.name,
            target_path=args.target,
            switch_x_pdb=args.switch_x,
            switch_chain=args.switch_chain,
            sw=sw,
            docks=promoted_docks,
            binder_lengths=binder_lengths,
            out_dir=out_dir / "stage2_inputs",
            target_keep_spec=args.target_keep,
            target_free_spec=args.target_free_res,
            hotspot_spec=args.hotspots,
            hb_acceptor_spec=args.hb_acceptors,
            hb_donor_spec=args.hb_donors,
            target_buried_spec=args.target_buried,
            dianionic_phos=args.dianionic_phos,
            switch_face_rasa_mode=args.switch_face_rasa_mode,
            no_cys=args.no_cys,
        )
        stage2_seed = args.seed + 100

    # Stage 2: Deep Direct De Novo Generation
    gen_dir = out_dir / "stage2_gen"
    print(f"\n[STAGE 2] Launching RFD4-Proteina Direct De Novo Switch-Fused Binder generation ({num_reps} reps/spec)...")
    _run_rfd4_direct_stage(
        rfd4_bin=rfd4_bin,
        rfd4_repo=rfd4_repo,
        inputs_yaml=stage2_yaml,
        gen_dir=gen_dir,
        num_replicates=num_reps,
        seed=stage2_seed,
        args=args,
        sw=sw,
        anchor_res=anchor_res,
        mutable_res=mutable_res,
        moving_range=moving_range,
        eff_chain=eff_chain,
        partial_diffusion=False,
    )

    # Stage 3: Target-Only-Templated AF3 Refolding + Stage-3 Clash + PTM H-Bond Evaluation
    print("\n[STAGE 3] Evaluating generated de novo switch-binders (target-only-templated AF3 + clash + H-bonds)...")
    final_eval_csv = run_direct_af3_eval(
        samples_dir=gen_dir / "inference_samples",
        out_dir=out_dir / "stage2_af3_eval",
        coi_chain=coi_chain,
        sw=sw,
        anchor_res_ids=anchor_res,
        mutable_face_res_ids=mutable_res,
        rfd4_repo=rfd4_repo,
        target_free_spec=args.target_free_res,
        target_clash_spec=args.target_clash_spec,
        af3_sif=args.af3_sif,
        af3_weights_dir=args.af3_weights_dir,
        skip_af3=args.skip_af3,
    )

    # Optional Stage 2.5: Decoupled Partial Diffusion Refinement (two-stage hotspot tightening!)
    if args.run_partial_diffusion:
        if args.skip_af3:
            raise RuntimeError("--run-partial-diffusion requires AF3 refolding (cannot combine with --skip-af3).")
        s2_rows = [r for r in csv.DictReader(final_eval_csv.open()) if r.get("af3_refolded_cif")]
        pd_parents = s2_rows[: args.pd_top_n]
        if not pd_parents:
            raise RuntimeError("No AF3-refolded Stage-2 hits available for Stage-2.5 partial diffusion.")
        pd_dir = out_dir / "stage2_5_pd"
        pd_hotspots = args.pd_hotspots if args.pd_hotspots is not None else args.hotspots
        print(
            f"\n[STAGE 2.5: PARTIAL DIFFUSION] Refining top {len(pd_parents)} Stage-2 hits "
            f"(pt=({args.pd_t_bb},{args.pd_t_ll}), hotspots={pd_hotspots}, {args.pd_replicates} reps/parent)..."
        )
        pd_yaml = build_partial_diffusion_cifs(
            parents=pd_parents,
            coi_chain=coi_chain,
            n_switch=sw["n_switch"],
            sw=sw,
            out_dir=pd_dir,
            target_free_spec=args.target_free_res,
            pd_hotspot_spec=pd_hotspots,
            hb_acceptor_spec=args.hb_acceptors,
            hb_donor_spec=args.hb_donors,
            target_buried_spec=args.target_buried,
            dianionic_phos=args.dianionic_phos,
            switch_face_rasa_mode=args.switch_face_rasa_mode,
            no_cys=args.no_cys,
        )
        _run_rfd4_direct_stage(
            rfd4_bin=rfd4_bin,
            rfd4_repo=rfd4_repo,
            inputs_yaml=pd_yaml,
            gen_dir=pd_dir / "gen",
            num_replicates=args.pd_replicates,
            seed=args.seed + 250,
            args=args,
            sw=sw,
            anchor_res=anchor_res,
            mutable_res=mutable_res,
            moving_range=moving_range,
            eff_chain=eff_chain,
            partial_diffusion=True,
        )
        final_eval_csv = run_direct_af3_eval(
            samples_dir=pd_dir / "gen" / "inference_samples",
            out_dir=pd_dir / "af3_eval",
            coi_chain=coi_chain,
            sw=sw,
            anchor_res_ids=anchor_res,
            mutable_face_res_ids=mutable_res,
            rfd4_repo=rfd4_repo,
            target_free_spec=args.target_free_res,
            target_clash_spec=args.target_clash_spec,
            af3_sif=args.af3_sif,
            af3_weights_dir=args.af3_weights_dir,
            skip_af3=False,
        )

    # Optional Multi-State AF3 Counter-Screen
    cs_states = _parse_counterscreen_arg(args.counterscreen_states)
    if cs_states or args.include_apo:
        if args.skip_af3:
            raise RuntimeError("Counter-screening requires AF3 (cannot combine with --skip-af3).")
        print(f"\n[STAGE 3B: COUNTER-SCREEN] Screening top {args.cs_top_n} hits across {[s[0] for s in cs_states]} (apo={args.include_apo})...")
        run_direct_counterscreen(
            eval_csv=final_eval_csv,
            out_dir=out_dir / "counterscreen_af3",
            coi_chain=coi_chain,
            sw=sw,
            anchor_res_ids=anchor_res,
            mutable_face_res_ids=mutable_res,
            rfd4_repo=rfd4_repo,
            state_specs=cs_states,
            include_apo=args.include_apo,
            target_free_spec=args.target_free_res,
            target_clash_spec=args.target_clash_spec,
            top_n=args.cs_top_n,
            af3_sif=args.af3_sif,
            af3_weights_dir=args.af3_weights_dir,
        )

    # Optional Stage-4 Untemplated AF2 Monomer Rigidity
    if args.run_af2:
        print(f"\n[STAGE 4: AF2 RIGIDITY] Running untemplated AF2 monomer rigidity on top {args.af2_top_n} designs...")
        run_direct_af2_rigidity(
            eval_csv=final_eval_csv,
            af2_dir=out_dir / "af2_rigidity",
            coi_chain=coi_chain,
            sw=sw,
            switch_y_pdb=args.switch_y,
            switch_chain=args.switch_chain,
            anchor_res_ids=anchor_res,
            rfd4_repo=rfd4_repo,
            top_n=args.af2_top_n,
            af2_sif=args.af2_sif,
            af2_model_dir=args.af2_model_dir,
        )

    # Export PyMOL/ChimeraX State-Y clash overlay CIFs for top hits
    overlay_dir = out_dir / "stateY_overlays"
    top_rows = [r for r in csv.DictReader(final_eval_csv.open()) if r.get("af3_refolded_cif")][:12]
    for r in top_rows:
        export_state_y_overlay(
            holo_cif=Path(r["af3_refolded_cif"]),
            switch_y_pdb=args.switch_y,
            coi_chain=coi_chain,
            switch_chain=args.switch_chain,
            effector_chain=eff_chain,
            anchor_res_ids=anchor_res,
            out_overlay_cif=overlay_dir / f"{r['design']}_stateY_clash_overlay.cif",
        )
    if top_rows:
        print(f"[OVERLAYS] Exported {len(top_rows)} State-Y clash overlay CIFs -> {overlay_dir}", flush=True)
    print(f"\n[DONE: Pipeline v5 denovo_binder] All outputs saved to {out_dir}")


def main(argv: list[str] | None = None) -> None:
    pkg_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(
        description=(
            "Automated allosteric fusion design pipeline 0.5.0: "
            "supports BOTH '--design-mode fusion' (v4: fuse Switch onto a pre-existing binder) AND "
            "'--design-mode denovo_binder' (v5: generate a brand-new de novo binder directly off Switch's C-terminus "
            "along the SE(3) State-Y clash manifold, with optional Stage-2.5 partial diffusion, target-only-templated "
            "AF3 refolding, multi-state counter-screening, and untemplated AF2 monomer rigidity)."
        )
    )
    ap.add_argument(
        "--design-mode",
        choices=["fusion", "denovo_binder"],
        default="fusion",
        help=(
            "Design architecture: 'fusion' (v4 default: fuse Switch onto an existing Binder+Target complex) or "
            "'denovo_binder' (v5: co-generate a brand-new de novo binder directly fused to Switch's C-terminus "
            "along the State-Y clash SE(3) manifold)."
        ),
    )
    ap.add_argument("--binder-target", type=Path, default=None, help="Input (Binder + Target) PDB/CIF (required in --design-mode fusion)")
    ap.add_argument("--target", type=Path, default=None, help="Target PDB/CIF for --design-mode denovo_binder (single- or multi-chain, canonical or PTM/ligand)")
    ap.add_argument("--name", type=str, required=True, help="Short identifier for this run (e.g. lhd101 or as0_phospho_myl12b)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    ap.add_argument("--rfd4-repo", type=Path, default=Path(os.environ.get("RFD4_REPO", ".")), help="Path to RFD4-Proteina repository (or set $RFD4_REPO)")

    # Switch configuration (defaults to AS1)
    ap.add_argument("--switch-x", type=Path, default=pkg_root / "examples/AS1_switch_X.pdb", help="Switch State-X PDB/CIF (target-permissive conformation)")
    ap.add_argument("--switch-y", type=Path, default=pkg_root / "examples/AS1_switch_Y.pdb", help="Switch State-Y PDB/CIF (effector-bound clashing conformation)")
    ap.add_argument("--switch-chain", type=str, default="A")
    ap.add_argument("--effector-chain", type=str, default="B", help="Chain ID of effector in State-Y PDB (set 'none' if absent)")
    ap.add_argument("--anchor-res", type=str, default="81-115", help="1-based residue range/list for stationary Switch anchor")
    ap.add_argument("--switch-mutable", type=str, default="82,86,89,93,101,102,105,106,109,112,113", help="1-based mutable Switch attachment-face residues")
    ap.add_argument("--moving-range", type=str, default="1-80", help="1-based State-Y moving domain residue range lo-hi")
    ap.add_argument(
        "--penalize-effector-clash",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Penalize direct Target <-> Effector clashes in State Y (default: --penalize-effector-clash). "
            "Pass --no-penalize-effector-clash when the effector is large so Target may clash directly with "
            "the Effector (and Effector-Target clashes count toward State-Y clash depth), while still keeping "
            "Host (Fusion + Binder) clear of the Effector so HE binds effector cleanly."
        ),
    )

    # Binder-target chain IDs
    ap.add_argument("--binder-chain", type=str, default="A")
    ap.add_argument("--target-chain", type=str, default="B")

    # Stage-1 & Stage-1.5 Docking Strategy (Pipeline v4 defaults)
    ap.add_argument(
        "--dock-mode",
        choices=["wide", "funnel", "top3"],
        default="wide",
        help=(
            "Dock screening strategy (v4): "
            "'wide' (default, fast single-pass): screen 12 diverse v4 BB+CB docks x 1 rep x 2 lengths (=24 designs/binder); "
            "'funnel' (maximum yield): Stage-1.5 probe on 12 diverse v4 BB+CB docks -> empirically promote top 3 docks -> "
            "deep Stage-2 production (4 reps x 2 lengths = 24 deep designs on empirically best-fusing docks); "
            "'top3' (legacy v2): 3 geometric-top docks x 4 reps."
        ),
    )
    ap.add_argument("--n-docks", type=int, default=None, help="Number of diverse Stage-1 docks (default: 12 for wide/funnel, 3 for top3)")
    ap.add_argument("--dock-rotations", type=int, default=8000, help="Hopf-Fibonacci SO(3) global rotation samples for Stage 1 (default: 8000)")
    ap.add_argument("--dock-workers", type=int, default=4, help="CPU worker processes for parallel Stage-1 coarse SO(3) scan (default: 4)")
    ap.add_argument("--funnel-promote", type=int, default=3, help="Number of empirically top-ranked docks promoted in --dock-mode funnel (default: 3)")
    ap.add_argument("--funnel-probe-reps", type=int, default=1, help="Replicates per (dock x length) in Stage-1.5 empirical probe (default: 1)")
    ap.add_argument("--funnel-reps", type=int, default=4, help="Replicates per (promoted dock x length) in Stage-2 deep production for funnel mode (default: 4)")

    # Stage-2 Generation & SE(3) Co-Refinement parameters
    ap.add_argument(
        "--stage2-mode",
        choices=["se3_moving_crd", "broad_fixed", "v1_fixed"],
        default="se3_moving_crd",
        help=(
            "Stage-2 mode: 'se3_moving_crd' (default: 18-res Binder C_RAS:BURIED + exact 6-DOF SE(3) rigid-body "
            "Switch co-refinement in C_CRD with zero internal denoising), 'broad_fixed' (18-res Binder burial on "
            "fixed Stage-1 docks), or 'v1_fixed' (legacy v1 10-res Binder burial on fixed docks)."
        ),
    )
    ap.add_argument("--bn-buried-k", type=int, default=18, help="Number of surface-exposed non-interface Binder residues in C_RAS: BURIED (default: 18)")
    ap.add_argument("--se3-min-y-bbcb", type=int, default=160, help="Hard minimum State-Y BB+CB clashes (<3.0 A) preserved during SE(3) co-refinement (AS117=262)")
    ap.add_argument("--se3-x-tg-min", type=float, default=2.1, help="Hard minimum State-X Switch-Target BB+CB clearance (A) during SE(3) co-refinement (AS117_TH_1=2.52 A)")
    ap.add_argument("--se3-t-start", type=float, default=0.08, help="Start time t for SE(3) rigid-body Switch refinement")
    ap.add_argument("--se3-t-end", type=float, default=0.65, help="Stop time t for SE(3) rigid-body Switch refinement (must freeze by ~0.65 for clean packing)")
    ap.add_argument("--lengths", nargs="+", default=["40-60", "60-80"], help="Fusion length ranges for Stage 2")
    ap.add_argument("--num-replicates", type=int, default=None, help="Designs per (dock x length) spec (default: 1 for wide, 4 for top3/funnel production)")
    ap.add_argument("--recycle-strategy", type=str, default="low/flat", help="RFD4 recycle preset (low/flat is default: ~3x faster and higher AF2 pass rate)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage1-only", action="store_true", help="Stop after Stage-1 docking and YAML generation")

    # Optional Stage-4 AF2 monomer validation
    ap.add_argument("--run-af2", action="store_true", help="Run AF2 monomer rigidity & post-AF2 clash validation after Stage 2 (and Stage 1.5 in funnel mode)")
    ap.add_argument("--af2-top-n", type=int, default=24, help="Number of top designs to validate in AF2")
    ap.add_argument("--use-binder-template", action="store_true", help="Use binder-only AF2 partial template (recommended for natural nanobodies/antibodies; Switch & Fusion 100%% untemplated)")
    ap.add_argument("--af2-sif", type=Path, default=None, help="Path to AF2 Apptainer .sif (defaults to $RFD4_REPO/data_path/alphafold2/runtime/alphafold2-pallas-cuda12-amd64.sif)")
    ap.add_argument("--af2-model-dir", type=Path, default=None, help="Path to AF2 weights (defaults to $RFD4_REPO/data_path/af2/model_dir)")

    # Optional Stage-5 Strained Ternary Complex (THE) mechanical stress test (default: AF2 model_1_ptm + initial_guess)
    ap.add_argument(
        "--run-strain",
        action="store_true",
        help="Run Stage-5 strained ternary (TH/HE/THE) mechanical stress test on top AF2 hits (default engine: af2_m1_ig).",
    )
    ap.add_argument(
        "--strain-engine",
        choices=["af2_m1_ig", "af3"],
        default="af2_m1_ig",
        help=(
            "Stage-5 mechanical stress-test engine: 'af2_m1_ig' (default: AF2 model_1_ptm + 200-res chain breaks + "
            "geometry-aligned initial_guess; keeps TH in State X without AF3's State-Y confound and requires no AF3 weights), "
            "or 'af3' (AlphaFold3 TH/HE/THE)."
        ),
    )
    ap.add_argument("--strain-af2-model", type=str, default="model_1_ptm", help="AF2 PTM model name for Stage-5 af2_m1_ig stress test (e.g. model_1_ptm for AS1, model_5_ptm for AS0)")
    ap.add_argument("--strain-top-n", type=int, default=5, help="Number of top AF2-validated designs (rFus <= 0.8 A) to stress-test in TH/HE/THE (default: 5)")
    # Legacy AF3 aliases (retained for backward compatibility)
    ap.add_argument("--run-af3-strain", action="store_true", help="Alias for --run-strain --strain-engine af3")
    ap.add_argument("--af3-top-n", type=int, default=None, help="Alias for --strain-top-n")
    ap.add_argument("--af3-sif", type=Path, default=None, help="Path to AF3 Apptainer .sif (used with --strain-engine af3 or --design-mode denovo_binder)")
    ap.add_argument("--af3-weights-dir", type=Path, default=None, help="Path to AF3 weights dir (used with --strain-engine af3 or --design-mode denovo_binder)")

    # Pipeline v5 Direct De Novo Binder Generation flags (--design-mode denovo_binder)
    v5_grp = ap.add_argument_group("Pipeline v5 Direct De Novo Binder Mode (--design-mode denovo_binder)")
    v5_grp.add_argument("--seed-binders", type=Path, nargs="+", default=None, help="Optional prior (Binder+Target) PDB/CIFs for seed-guided Stage-1 Switch docking (omit for target-only docking)")
    v5_grp.add_argument("--seed-binder-chain", type=str, default=None, help="Chain ID of seed binder in --seed-binders (auto-detected if omitted)")
    v5_grp.add_argument("--target-keep", type=str, default=None, help="Optional target trim spec, e.g. 'A:827-874,C:1-171,D:1'")
    v5_grp.add_argument("--target-free-res", type=str, default=None, help="Optional flexible target residues with C_CRD=False, C_SEQ=True (e.g. 'C:1-25' for disordered loops/phosphopeptides)")
    v5_grp.add_argument("--target-clash-spec", type=str, default=None, help="Optional subset of rigid target for State-Y clash ONLY (e.g. 'C:26-171'); State-X still clears full rigid target")
    v5_grp.add_argument("--hotspots", type=str, default=None, help="Stage-1/2 target hotspot spec (e.g. 'C:18,C:19,C:22,C:47,C:82' or 'C:18:P+O1P+O2P+O3P')")
    v5_grp.add_argument("--hb-acceptors", type=str, default=None, help="Optional target H-bond acceptor spec for C_HB (e.g. 'C:18,C:19' -> terminal phosphate O1P/O2P/O3P)")
    v5_grp.add_argument("--hb-donors", type=str, default=None, help="Optional target H-bond donor spec for C_HB")
    v5_grp.add_argument("--target-buried", type=str, default=None, help="Optional target C_RAS:BURIED spec (e.g. 'C:18,C:19')")
    v5_grp.add_argument("--dianionic-phos", action=argparse.BooleanOptionalAction, default=True, help="Set physiological pH 7.4 dianion formal charges (O2P/O3P=-1) on SEP/TPO/PTR (default: True)")
    v5_grp.add_argument("--switch-face-rasa-mode", choices=["light5_ca", "full_bb", "none"], default="light5_ca", help="Switch attachment-face C_RAS:BURIED mode in denovo_binder (default: light5_ca)")
    v5_grp.add_argument("--binder-lengths", nargs="+", default=["105-130"], help="De novo C-terminal binder length brackets (default: 105-130)")
    v5_grp.add_argument("--no-cys", action=argparse.BooleanOptionalAction, default=True, help="Forbid Cys (C_SEQ_PROB_CYS=0.0) in B_new & Switch mutable face (default: True)")
    v5_grp.add_argument("--skip-af3", action="store_true", help="Skip AF3 refolding in denovo_binder mode (run backbone/clash/H-bond scoring only)")
    v5_grp.add_argument("--run-partial-diffusion", action="store_true", help="Run Stage-2.5 decoupled partial diffusion on top AF3-refolded Stage-2 hits")
    v5_grp.add_argument("--pd-hotspots", type=str, default=None, help="Focused hotspots for Stage-2.5 partial diffusion (e.g. tighten 'C:18,19,22,47,82' -> 'C:18,C:19,C:22')")
    v5_grp.add_argument("--pd-top-n", type=int, default=6, help="Number of top Stage-2 AF3 hits refined in Stage-2.5 partial diffusion (default: 6)")
    v5_grp.add_argument("--pd-replicates", type=int, default=16, help="Replicates per parent in Stage-2.5 partial diffusion (default: 16)")
    v5_grp.add_argument("--pd-t-bb", type=float, default=0.62, help="Decoupled partial_t_backbone for Stage-2.5 PD (default: 0.62)")
    v5_grp.add_argument("--pd-t-ll", type=float, default=0.22, help="Decoupled partial_t_latent for Stage-2.5 PD (default: 0.22)")
    v5_grp.add_argument("--counterscreen-states", nargs="+", default=None, help="Multi-state AF3 counter-screen targets: 'name=/path/target.cif[|keep_spec]' ...")
    v5_grp.add_argument("--include-apo", action="store_true", help="Include untemplated apo monomer refold in counter-screen")
    v5_grp.add_argument("--cs-top-n", type=int, default=16, help="Number of top designs to counter-screen (default: 16)")
    args = ap.parse_args(argv)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_chain = None if args.effector_chain.lower() in ("none", "", "null") else args.effector_chain
    anchor_res = parse_res_spec(args.anchor_res)
    mutable_res = parse_res_spec(args.switch_mutable)
    mov_parts = args.moving_range.split("-")
    moving_range = (int(mov_parts[0]), int(mov_parts[1]))

    if args.design_mode == "denovo_binder":
        sw = load_switch_data(
            switch_x_pdb=args.switch_x,
            switch_y_pdb=args.switch_y,
            anchor_res_ids=anchor_res,
            mutable_face_res_ids=mutable_res,
            moving_res_range=moving_range,
            switch_chain=args.switch_chain,
            effector_chain=eff_chain,
            penalize_effector_clash=args.penalize_effector_clash,
        )
        _run_denovo_binder_pipeline(
            args=args,
            out_dir=out_dir,
            sw=sw,
            anchor_res=anchor_res,
            mutable_res=mutable_res,
            moving_range=moving_range,
            eff_chain=eff_chain,
        )
        return

    if args.binder_target is None:
        raise ValueError("--design-mode fusion requires --binder-target /path/to/binder_target.pdb|cif")

    # Resolve mode-aware defaults (fusion v4)
    n_docks = args.n_docks if args.n_docks is not None else (3 if args.dock_mode == "top3" else 12)
    if args.num_replicates is not None:
        num_reps = args.num_replicates
    elif args.dock_mode == "wide":
        num_reps = 1
    elif args.dock_mode == "funnel":
        num_reps = args.funnel_reps
    else:
        num_reps = 4

    print(
        f"[STAGE 0] Preparing complex '{args.name}' from {args.binder_target} "
        f"(Pipeline v4 | dock_mode={args.dock_mode}, n_docks={n_docks}, stage2_mode={args.stage2_mode}) ..."
    )
    scfg = prepare_dropin_complex(
        bt_pdb=args.binder_target,
        switch_x_pdb=args.switch_x,
        out_dir=out_dir,
        sys_name=args.name,
        switch_chain=args.switch_chain,
        binder_chain=args.binder_chain,
        target_chain=args.target_chain,
    )
    sw = load_switch_data(
        switch_x_pdb=args.switch_x,
        switch_y_pdb=args.switch_y,
        anchor_res_ids=anchor_res,
        mutable_face_res_ids=mutable_res,
        moving_res_range=moving_range,
        switch_chain=args.switch_chain,
        effector_chain=eff_chain,
        penalize_effector_clash=args.penalize_effector_clash,
    )
    print(
        f"  Switch={sw['n_switch']} aa (cleft_EXPOSED={len(sw['cleft_exposed_rids'])}, V_Y_core={len(sw['vy_core_rids'])}) | "
        f"Binder={scfg['n_binder']} aa (fixed={len(scfg['binder_fixed_renum'])}, if_EXPOSED={len(scfg['binder_if_exposed_renum'])}) | "
        f"Target={scfg['n_target']} aa"
    )

    print(
        f"\n[STAGE 1] Running Pipeline v4 BB+CB fusion-aware seam docking "
        f"({args.dock_rotations} SO(3), {args.dock_workers} workers -> top {n_docks} diverse basins)..."
    )
    docks = dock_seam_aligned(
        sys_name=args.name,
        scfg=scfg,
        sw=sw,
        dock_cif_dir=out_dir / "docked_cifs",
        n_top=n_docks,
        n_rotations=args.dock_rotations,
        n_workers=args.dock_workers,
        seed=args.seed + 735,
    )
    (out_dir / "stage1_docks.json").write_text(json.dumps({"scfg": scfg, "docks": docks}, indent=2))

    spec_yaml = build_monomer_stage2_yaml(
        sys_name=args.name,
        scfg=scfg,
        sw=sw,
        docks=docks,
        lengths=args.lengths,
        out_yaml=out_dir / f"{args.name}_stage2_monomer.yaml",
        anchor_res_ids=anchor_res,
        stage2_mode=args.stage2_mode,
        bn_buried_k=args.bn_buried_k,
    )
    print(f"[STAGE 1] Wrote monomer-host Stage-2 spec ({len(docks)} docks x {len(args.lengths)} lengths, {args.stage2_mode}) -> {spec_yaml}")

    if args.stage1_only:
        print("[DONE] --stage1-only set; stopping before Stage-2 GPU generation.")
        return

    rfd4_repo = args.rfd4_repo.resolve()
    rfd4_bin = shutil.which("rfd4-generate") or str(rfd4_repo / ".venv/bin/rfd4-generate")
    if not Path(rfd4_bin).exists():
        raise FileNotFoundError(
            f"Could not find rfd4-generate at '{rfd4_bin}'. Activate RFD4-Proteina's venv or pass --rfd4-repo /path/to/RFD4-Proteina."
        )

    # Optional Stage-1.5 Empirical Dockability Funnel
    stage2_yaml = spec_yaml
    stage2_seed = args.seed
    if args.dock_mode == "funnel":
        probe_dir = out_dir / "stage1_5_probe"
        probe_gen_dir = probe_dir / "gen"
        print(
            f"\n[STAGE 1.5] Running Empirical Dockability Probe on all {len(docks)} docks "
            f"({args.funnel_probe_reps} rep x {len(args.lengths)} lengths)..."
        )
        _run_rfd4_stage2(
            rfd4_bin=rfd4_bin,
            rfd4_repo=rfd4_repo,
            spec_yaml=spec_yaml,
            gen_dir=probe_gen_dir,
            num_replicates=args.funnel_probe_reps,
            seed=args.seed,
            args=args,
            sw=sw,
            anchor_res=anchor_res,
            mutable_res=mutable_res,
            moving_range=moving_range,
            eff_chain=eff_chain,
        )
        probe_eval_csv = probe_dir / "evaluation_summary.csv"
        evaluate_run_directory(
            samples_dir=probe_gen_dir / "inference_samples",
            scfg=scfg,
            switch_x_pdb=args.switch_x,
            switch_y_pdb=args.switch_y,
            anchor_res_ids=anchor_res,
            mutable_face_res_ids=mutable_res,
            moving_res_range=moving_range,
            switch_chain=args.switch_chain,
            effector_chain=eff_chain,
            out_csv=probe_eval_csv,
            penalize_effector_clash=args.penalize_effector_clash,
        )
        probe_af2_csv = None
        if args.run_af2:
            probe_af2_dir = probe_dir / "af2_validation"
            probe_manifest = prepare_af2_manifest(
                samples_dir=probe_gen_dir / "inference_samples",
                eval_csv=probe_eval_csv,
                af2_dir=probe_af2_dir,
                scfg=scfg,
                anchor_start_0idx=anchor_res[0] - 1,
                top_n=len(docks) * len(args.lengths) * args.funnel_probe_reps,
                use_binder_template=args.use_binder_template,
            )
            run_af2_predictions(
                manifest_path=probe_manifest,
                af2_out_dir=probe_af2_dir / "af2_out",
                rfd4_repo=rfd4_repo,
                af2_sif=args.af2_sif,
                af2_model_dir=args.af2_model_dir,
            )
            probe_af2_csv = score_af2_outputs(
                af2_dir=probe_af2_dir,
                scfg=scfg,
                switch_x_pdb=args.switch_x,
                switch_y_pdb=args.switch_y,
                anchor_res_ids=anchor_res,
                moving_res_range=moving_range,
                switch_chain=args.switch_chain,
                effector_chain=eff_chain,
                binder_chain=args.binder_chain,
                target_chain=args.target_chain,
                penalize_effector_clash=args.penalize_effector_clash,
            )

        promoted_docks, dock_ranking = rank_docks_empirically(
            docks=docks,
            eval_csv=probe_eval_csv,
            af2_summary_csv=probe_af2_csv,
            promote_k=min(args.funnel_promote, len(docks)),
        )
        (out_dir / "stage1_5_dock_ranking.json").write_text(json.dumps(dock_ranking, indent=2))
        print(f"\n[STAGE 1.5] Empirical Dockability Ranking (promoting top {len(promoted_docks)} docks):")
        for rk in dock_ranking:
            mark = " <-- PROMOTED" if rk["dock_idx"] in {int(d["dock_idx"]) for d in promoted_docks} else ""
            pae_s = f"bestPAE={rk['best_pae']:5.2f} meanPAE={rk['mean_pae']:5.2f}" if rk["best_pae"] is not None else "backbone-only"
            print(
                f"  dock{rk['dock_idx']:02d}: emp={rk['emp_score']:6.1f} | pass={rk['n_pass']}/{rk['n_probe']} (P<=5:{rk['n_p5']}) "
                f"| {pae_s} | minC={rk['best_minc']:2d} Ybb={rk['best_ybb']:3d} (static={rk['static_score']:5.1f}){mark}"
            )

        stage2_yaml = build_monomer_stage2_yaml(
            sys_name=args.name,
            scfg=scfg,
            sw=sw,
            docks=promoted_docks,
            lengths=args.lengths,
            out_yaml=out_dir / f"{args.name}_stage2_promoted.yaml",
            anchor_res_ids=anchor_res,
            stage2_mode=args.stage2_mode,
            bn_buried_k=args.bn_buried_k,
        )
        stage2_seed = args.seed + 100

    gen_dir = out_dir / "stage2_gen"
    print(f"\n[STAGE 2] Launching RFD4-Proteina Monomer-Host generation ({args.stage2_mode}, {num_reps} reps/spec)...")
    _run_rfd4_stage2(
        rfd4_bin=rfd4_bin,
        rfd4_repo=rfd4_repo,
        spec_yaml=stage2_yaml,
        gen_dir=gen_dir,
        num_replicates=num_reps,
        seed=stage2_seed,
        args=args,
        sw=sw,
        anchor_res=anchor_res,
        mutable_res=mutable_res,
        moving_range=moving_range,
        eff_chain=eff_chain,
    )

    print("\n[STAGE 3] Evaluating generated structures (continuous-core + AS117-calibrated clashes)...")
    eval_csv = out_dir / "evaluation_summary.csv"
    evaluate_run_directory(
        samples_dir=gen_dir / "inference_samples",
        scfg=scfg,
        switch_x_pdb=args.switch_x,
        switch_y_pdb=args.switch_y,
        anchor_res_ids=anchor_res,
        mutable_face_res_ids=mutable_res,
        moving_res_range=moving_range,
        switch_chain=args.switch_chain,
        effector_chain=eff_chain,
        out_csv=eval_csv,
        penalize_effector_clash=args.penalize_effector_clash,
    )

    af2_summary_csv = None
    if args.run_af2:
        print("\n[STAGE 4] Running AF2 monomer rigidity & post-AF2 clash validation...")
        af2_dir = out_dir / "af2_validation"
        manifest_path = prepare_af2_manifest(
            samples_dir=gen_dir / "inference_samples",
            eval_csv=eval_csv,
            af2_dir=af2_dir,
            scfg=scfg,
            anchor_start_0idx=anchor_res[0] - 1,
            top_n=args.af2_top_n,
            use_binder_template=args.use_binder_template,
        )
        run_af2_predictions(
            manifest_path=manifest_path,
            af2_out_dir=af2_dir / "af2_out",
            rfd4_repo=rfd4_repo,
            af2_sif=args.af2_sif,
            af2_model_dir=args.af2_model_dir,
        )
        score_af2_outputs(
            af2_dir=af2_dir,
            scfg=scfg,
            switch_x_pdb=args.switch_x,
            switch_y_pdb=args.switch_y,
            anchor_res_ids=anchor_res,
            moving_res_range=moving_range,
            switch_chain=args.switch_chain,
            effector_chain=eff_chain,
            binder_chain=args.binder_chain,
            target_chain=args.target_chain,
            penalize_effector_clash=args.penalize_effector_clash,
        )
        af2_summary_csv = af2_dir / "af2_summary.csv"

    run_strain = bool(args.run_strain or args.run_af3_strain)
    strain_engine = "af3" if (args.run_af3_strain and not args.run_strain) else args.strain_engine
    strain_top_n = args.af3_top_n if args.af3_top_n is not None else args.strain_top_n

    if run_strain:
        if af2_summary_csv is None or not af2_summary_csv.exists():
            raise RuntimeError("--run-strain requires --run-af2 (to rank well-folded rFus<=0.8 A candidates).")
        if strain_engine == "af2_m1_ig":
            print(f"\n[STAGE 5] Running AF2-IG ({args.strain_af2_model} + initial_guess) Strained Ternary (TH/HE/THE) stress test...")
            strain_dir = out_dir / "af2_m1_strain_validation"
            strain_man = prepare_af2_strain_manifest(
                samples_dir=gen_dir / "inference_samples",
                af2_summary_csv=af2_summary_csv,
                strain_dir=strain_dir,
                scfg=scfg,
                switch_y_pdb=args.switch_y,
                anchor_res_ids=anchor_res,
                moving_res_range=moving_range,
                switch_chain=args.switch_chain,
                effector_chain=eff_chain,
                binder_chain=args.binder_chain,
                target_chain=args.target_chain,
                top_n=strain_top_n,
                use_monomer_templates=args.use_binder_template,
            )
            run_af2_strain_predictions(
                manifest_path=strain_man,
                strain_out_dir=strain_dir / "af2_m1_out",
                rfd4_repo=rfd4_repo,
                af2_sif=args.af2_sif,
                af2_model_dir=args.af2_model_dir,
                af2_model_name=args.strain_af2_model,
            )
            analyze_af2_strain(
                strain_dir=strain_dir,
                scfg=scfg,
                switch_x_pdb=args.switch_x,
                switch_y_pdb=args.switch_y,
                anchor_res_ids=anchor_res,
                switch_chain=args.switch_chain,
                effector_chain=eff_chain or "B",
                binder_chain=args.binder_chain,
                target_chain=args.target_chain,
                penalize_effector_clash=args.penalize_effector_clash,
            )
        else:
            print("\n[STAGE 5] Running AF3 Strained Ternary Complex (TH/HE/THE) mechanical stress test...")
            af3_dir = out_dir / "af3_strain_validation"
            af3_man = prepare_af3_strain_manifest(
                samples_dir=gen_dir / "inference_samples",
                af2_summary_csv=af2_summary_csv,
                af3_dir=af3_dir,
                scfg=scfg,
                switch_y_pdb=args.switch_y,
                switch_chain=args.switch_chain,
                effector_chain=eff_chain,
                binder_chain=args.binder_chain,
                target_chain=args.target_chain,
                top_n=strain_top_n,
                use_monomer_templates=args.use_binder_template,
            )
            run_af3_strain_predictions(
                manifest_path=af3_man,
                rfd4_repo=rfd4_repo,
                af3_sif=args.af3_sif,
                af3_weights_dir=args.af3_weights_dir,
            )
            analyze_af3_strain(
                af3_dir=af3_dir,
                scfg=scfg,
                switch_x_pdb=args.switch_x,
                switch_y_pdb=args.switch_y,
                anchor_res_ids=anchor_res,
                switch_chain=args.switch_chain,
                effector_chain=eff_chain or "B",
                binder_chain=args.binder_chain,
                target_chain=args.target_chain,
                penalize_effector_clash=args.penalize_effector_clash,
            )

    print(f"\n[DONE] All outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
