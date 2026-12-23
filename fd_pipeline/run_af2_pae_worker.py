#!/usr/bin/env python3
"""Portable AF2 monomer prediction worker (model_1_ptm) with optional binder-only partial template.

Runs inside RFD4-Proteina's AlphaFold2 Apptainer container (or local AF2 environment).
Environment variables:
  AF2_MODEL_DIR      Path to AF2 weights directory (e.g. $RFD4_REPO/data_path/af2/model_dir)
  AF2_JAX_CACHE_DIR  Optional JAX compilation cache directory
  RFD4_REPO          Path to RFD4-Proteina repo (so rfproteina/af2/af2_runtime.py is importable)
"""
import copy
import json
import os
import pathlib
import sys
import time
import numpy as np

if os.path.isdir("/app/alphafold"):
    sys.path.insert(0, "/app/alphafold")
rfd4_repo = os.environ.get("RFD4_REPO", "")
if rfd4_repo:
    sys.path.insert(0, os.path.join(rfd4_repo, "src/rfproteina/af2"))

import af2_runtime as rt
from alphafold.common import protein


def sym_block_mean(mat: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    return float(0.5 * (np.mean(mat[np.ix_(idx_a, idx_b)]) + np.mean(mat[np.ix_(idx_b, idx_a)])))


def main() -> None:
    manifest_path = pathlib.Path(sys.argv[1])
    out_dir = pathlib.Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = os.environ["AF2_MODEL_DIR"]
    jax_cache = os.environ.get("AF2_JAX_CACHE_DIR", str(out_dir / ".jax_cache"))
    pathlib.Path(jax_cache).mkdir(parents=True, exist_ok=True)

    entries = json.loads(manifest_path.read_text())
    max_len = max(int(e["host_len"]) for e in entries) if entries else 384
    bucket_size = 384 if max_len <= 384 else int(((max_len + 63) // 64) * 64)
    buckets = (bucket_size,)
    model_name = "model_1_ptm"

    t0 = time.time()
    runners = rt.load_model_runners(
        model_dir=model_dir,
        model_names=[model_name],
        num_recycles=3,
        gpu_device=0,
        buckets=buckets,
        jax_compilation_cache_dir=jax_cache,
        use_pallas=True,
        use_bfloat16=True,
        compile_mode="tuned",
    )
    runner = runners[model_name]

    for i, entry in enumerate(entries, 1):
        name = entry["name"]
        cif_path = entry["cif_path"]
        sw_len, fus_len, bn_len = int(entry["sw_len"]), int(entry["fus_len"]), int(entry["bn_len"])
        anc_start = int(entry.get("anchor_start_0idx", 80))
        use_tpl = bool(entry.get("use_binder_template", False))
        t_s = time.time()

        payload = {
            "name": name,
            "cif": cif_path,
            "model_name": model_name,
            "seed": 0,
            "initial_guess": False,
            "pct_seq_mask": 0.0,
        }
        if use_tpl:
            bn_idx = list(range(sw_len + fus_len, sw_len + fus_len + bn_len))
            payload["template"] = {
                "A": {"mmcif": cif_path, "query_indices": bn_idx, "template_indices": bn_idx}
            }

        prepared = rt.prepare_input(payload=payload, model_name=model_name, buckets=buckets)
        raw_features = dict(prepared)
        metadata = copy.deepcopy(raw_features.pop(rt._META_KEY, {}))
        metadata["model_name"] = model_name
        num_res = int(metadata["num_res"])
        bucket = int(metadata["bucket"])

        runner.config.data.eval.crop_size = bucket
        runner.config.data.eval.max_msa_clusters = 1
        runner.config.data.eval.max_templates = 1
        runner.config.data.common.max_extra_msa = 1
        runner.config.data.common.reduce_msa_clusters_by_max_templates = False
        rt._configure_masked_msa_replace_fraction(runner.config, multimer_mode=False, replace_fraction=0.0)

        processed = runner.process_features(raw_features, random_seed=0)
        raw_pred = runner.predict(processed, random_seed=0)
        if isinstance(raw_pred, tuple):
            raw_pred, _ = raw_pred
        pred = dict(raw_pred)

        plddt = np.asarray(pred["plddt"], dtype=np.float32)[:num_res]
        pae = np.asarray(pred["predicted_aligned_error"], dtype=np.float32)[:num_res, :num_res]
        ptm = float(pred.get("ptm", 0.0))

        pred_prot = rt._prediction_protein(pred, processed, metadata)
        (out_dir / f"{name}_model.pdb").write_text(protein.to_pdb(pred_prot))
        np.save(out_dir / f"{name}_plddt.npy", plddt)
        np.save(out_dir / f"{name}_pae.npy", pae)

        idx_anc = np.arange(anc_start, sw_len)
        idx_fus = np.arange(sw_len, sw_len + fus_len)
        idx_bn = np.arange(sw_len + fus_len, sw_len + fus_len + bn_len)

        summ = {
            "name": name,
            "num_res": num_res,
            "ptm": round(ptm, 4),
            "plddt_all": round(float(np.mean(plddt)), 2),
            "plddt_fus": round(float(np.mean(plddt[idx_fus])), 2),
            "plddt_bn": round(float(np.mean(plddt[idx_bn])), 2),
            "pae_anc_bn": round(sym_block_mean(pae, idx_anc, idx_bn), 3),
            "pae_fus_anc": round(sym_block_mean(pae, idx_fus, idx_anc), 3),
            "pae_fus_bn": round(sym_block_mean(pae, idx_fus, idx_bn), 3),
            "elapsed_s": round(time.time() - t_s, 2),
        }
        (out_dir / f"{name}_summary.json").write_text(json.dumps(summ, indent=2))
        print(
            f"[{i:02d}/{len(entries)}] {name:34s} tpl={int(use_tpl)} pTM={summ['ptm']:.3f} "
            f"pLDDT={summ['plddt_all']:5.1f}(f={summ['plddt_fus']:4.1f}) "
            f"PAE_AB={summ['pae_anc_bn']:5.2f} FA={summ['pae_fus_anc']:5.2f} FB={summ['pae_fus_bn']:5.2f} ({summ['elapsed_s']:.1f}s)",
            flush=True,
        )
    print(f"[AF2] Done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
