#!/usr/bin/env python3
"""Portable AF2 Model 1 (model_1_ptm + 200-res chain breaks + initial_guess) worker for Stage-5 TH/HE/THE stress tests.

Runs inside RFD4-Proteina's AlphaFold2 Apptainer container (or a local AF2 environment).
Environment variables:
  AF2_MODEL_DIR      Path to AF2 weights directory (e.g. $RFD4_REPO/data_path/af2/model_dir)
  AF2_JAX_CACHE_DIR  Optional JAX compilation cache directory
  RFD4_REPO          Path to RFD4-Proteina repo (so rfproteina/af2/af2_runtime.py is importable)
"""
from __future__ import annotations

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
from alphafold.common import protein, residue_constants
from alphafold.data import pipeline


def sym_block_mean(mat: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    if len(idx_a) == 0 or len(idx_b) == 0:
        return float("nan")
    return float(0.5 * (np.mean(mat[np.ix_(idx_a, idx_b)]) + np.mean(mat[np.ix_(idx_b, idx_a)])))


def _build_ptm_multichain_raw_features(
    entry: dict,
    chain_break_gap: int = 200,
    max_templates: int = 2,
) -> tuple[dict, dict]:
    """Concatenate multi-chain inputs with +200 residue_index jumps and isolated per-chain monomer templates."""
    cif_str = pathlib.Path(entry["input_cif"]).read_text()
    chains = rt.parse_protein_chains(cif_str)
    chain_ids = list(chains.keys())
    chain_seqs = [chains[c] for c in chain_ids]
    chain_lens = [len(s) for s in chain_seqs]
    full_seq = "".join(chain_seqs)
    num_res = len(full_seq)

    seq_feat = pipeline.make_sequence_features(sequence=full_seq, description=entry["name"], num_res=num_res)
    res_idx = np.zeros(num_res, dtype=np.int32)
    chain_index = np.zeros(num_res, dtype=np.int32)
    pos = 0
    offset = 0
    for ci, L in enumerate(chain_lens):
        res_idx[pos : pos + L] = np.arange(L, dtype=np.int32) + offset
        chain_index[pos : pos + L] = ci
        pos += L
        offset += L + chain_break_gap
    seq_feat["residue_index"] = res_idx

    msa_feat = pipeline.make_msa_features([rt._query_msa(full_seq, "complex")])

    # Uniformly emit max_templates=2 isolated rows (inert when untemplated; monomer-only per chain when templated)
    tpl_spec = entry.get("template") or {}
    num_types = len(residue_constants.restypes_with_x_and_gap)
    t_aa = np.zeros((max_templates, num_res, num_types), dtype=np.float32)
    t_pos = np.zeros((max_templates, num_res, residue_constants.atom_type_num, 3), dtype=np.float32)
    t_msk = np.zeros((max_templates, num_res, residue_constants.atom_type_num), dtype=np.float32)
    gap_onehot = residue_constants.sequence_to_onehot(
        "-" * num_res, residue_constants.HHBLITS_AA_TO_ID
    ).astype(np.float32)
    for r in range(max_templates):
        t_aa[r] = gap_onehot
    t_names = [b"none"] * max_templates
    t_seqs = [b"none"] * max_templates
    t_probs = np.zeros((max_templates,), dtype=np.float32)

    restypes = [*residue_constants.restypes, "X"]
    chain_starts: dict[str, int] = {}
    cur = 0
    for cid, L in zip(chain_ids, chain_lens):
        chain_starts[cid] = cur
        cur += L

    row_i = 0
    for cid in chain_ids:
        if cid not in tpl_spec or row_i >= max_templates:
            continue
        ts = tpl_spec[cid]
        tpl_str = pathlib.Path(ts["mmcif"]).read_text()
        tpl_prot = rt._protein_chain_from_mmcif(tpl_str, cid)
        L_c = len(chains[cid])
        q_idx = ts.get("query_indices", list(range(L_c)))
        t_idx = ts.get("template_indices", list(range(L_c)))
        c0 = chain_starts[cid]
        seq_chars = ["-"] * num_res
        for qi, ti in zip(q_idx, t_idx):
            g_qi = c0 + int(qi)
            t_pos[row_i, g_qi] = tpl_prot.atom_positions[int(ti)]
            t_msk[row_i, g_qi] = tpl_prot.atom_mask[int(ti)]
            seq_chars[g_qi] = restypes[int(tpl_prot.aatype[int(ti)])]
        s_str = "".join(seq_chars)
        t_aa[row_i] = residue_constants.sequence_to_onehot(
            s_str, residue_constants.HHBLITS_AA_TO_ID
        ).astype(np.float32)
        t_names[row_i] = f"tpl_{cid}".encode()
        t_seqs[row_i] = s_str.encode()
        t_probs[row_i] = 1.0
        row_i += 1

    tpl_feat = {
        "template_aatype": t_aa,
        "template_all_atom_positions": t_pos,
        "template_all_atom_masks": t_msk,
        "template_domain_names": np.asarray(t_names, dtype=object),
        "template_sequence": np.asarray(t_seqs, dtype=object),
        "template_sum_probs": t_probs,
    }
    raw = {**seq_feat, **msa_feat, **tpl_feat}
    meta = {
        "cif_str": cif_str,
        "chain_ids": chain_ids,
        "chain_lens": chain_lens,
        "chain_index": chain_index,
        "num_res": num_res,
    }
    return raw, meta


def main() -> None:
    manifest_path = pathlib.Path(sys.argv[1])
    out_dir = pathlib.Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = os.environ["AF2_MODEL_DIR"]
    jax_cache = os.environ.get("AF2_JAX_CACHE_DIR", str(out_dir / ".jax_cache"))
    pathlib.Path(jax_cache).mkdir(parents=True, exist_ok=True)

    entries = json.loads(manifest_path.read_text())
    if not entries:
        print("[AF2-STRAIN] Empty manifest; nothing to run.", flush=True)
        return

    buckets = (256, 384, 512, 768, 1024, 1536)
    model_name = os.environ.get("AF2_STRAIN_MODEL") or entries[0].get("model_name") or "model_1_ptm"
    multimer_mode = "multimer" in model_name
    print(f"[AF2-IG] Loading {model_name} (multimer={multimer_mode}) for {len(entries)} complex jobs...", flush=True)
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
    uses_templates = True if multimer_mode else bool(getattr(runner.config.data.common, "use_templates", True))

    t0 = time.time()
    for i, entry in enumerate(entries, 1):
        ts = time.time()
        init_guess = bool(entry.get("initial_guess", True))
        if multimer_mode:
            payload = {
                "name": entry["name"],
                "cif": entry["input_cif"],
                "model_name": model_name,
                "seed": 0,
                "initial_guess": init_guess,
                "pct_seq_mask": 0.0,
            }
            if entry.get("template"):
                payload["template"] = entry["template"]
            prepared = rt.prepare_input(payload=payload, model_name=model_name, buckets=buckets)
            raw_features = dict(prepared)
            metadata = copy.deepcopy(raw_features.pop(rt._META_KEY, {}))
            num_res = int(metadata["num_res"])
            bucket = int(metadata["bucket"])
            rt._configure_masked_msa_replace_fraction(runner.config, multimer_mode=True, replace_fraction=0.0)
            processed = runner.process_features(raw_features, random_seed=0)
            cids = list(metadata.get("feature_chain_ids") or metadata["chain_ids"])
            clens = [int(x) for x in (metadata.get("feature_chain_lengths") or metadata["chain_lengths"])]
            if init_guess:
                positions = rt._all_atom_positions_from_cif(metadata["cif"], cids)
                aatype_full = rt._first_ensemble(processed["aatype"], True)
                processed["all_atom_positions"] = rt._pad_all_atom_positions(positions, int(aatype_full.shape[0]))
            asym = np.asarray(processed["asym_id"])[:num_res]
            uniq = list(dict.fromkeys(asym.tolist()))
            a2i = {a: idx for idx, a in enumerate(uniq)}
            chain_index = np.asarray([a2i[a] for a in asym], dtype=np.int32)
            chain_ids = cids
            chain_lens = clens
        else:
            raw, meta = _build_ptm_multichain_raw_features(entry, chain_break_gap=200, max_templates=2)
            num_res = meta["num_res"]
            bucket = rt.nearest_bucket(num_res, buckets)
            runner.config.data.eval.crop_size = bucket
            runner.config.data.eval.max_msa_clusters = 1
            if uses_templates:
                runner.config.data.eval.max_templates = 2
            runner.config.data.common.max_extra_msa = 1
            runner.config.data.common.reduce_msa_clusters_by_max_templates = False
            rt._configure_masked_msa_replace_fraction(runner.config, multimer_mode=False, replace_fraction=0.0)
            processed = runner.process_features(raw, random_seed=0)
            if init_guess:
                positions = rt._all_atom_positions_from_cif(meta["cif_str"], meta["chain_ids"])
                aatype_full = rt._first_ensemble(processed["aatype"], False)
                processed["all_atom_positions"] = rt._pad_all_atom_positions(positions, int(aatype_full.shape[0]))
            chain_index = meta["chain_index"].astype(np.int32)
            chain_ids = meta["chain_ids"]
            chain_lens = meta["chain_lens"]

        raw_pred = runner.predict(processed, random_seed=0)
        if isinstance(raw_pred, tuple):
            raw_pred, _ = raw_pred
        pred = dict(raw_pred)

        aatype = rt._first_ensemble(processed["aatype"], multimer_mode)[:num_res]
        res_index_out = np.concatenate([np.arange(1, L + 1, dtype=np.int32) for L in chain_lens])
        atom_pos = np.asarray(pred["structure_module"]["final_atom_positions"])[:num_res]
        atom_msk = np.asarray(pred["structure_module"]["final_atom_mask"])[:num_res]
        plddt = np.asarray(pred["plddt"], dtype=np.float32)[:num_res]
        pae = np.asarray(pred["predicted_aligned_error"], dtype=np.float32)[:num_res, :num_res]
        ptm = float(pred.get("ptm", 0.0))
        iptm = float(pred.get("iptm", 0.0))

        # Re-index chain_index to canonical PDB A=0, B=1, C=2 order if multimer permuted chain order
        cid_to_canon = {"A": 0, "B": 1, "C": 2}
        canon_chain_index = np.asarray([cid_to_canon.get(chain_ids[ci], ci) for ci in chain_index], dtype=np.int32)
        prot = protein.Protein(
            aatype=aatype,
            atom_positions=atom_pos,
            atom_mask=atom_msk,
            residue_index=res_index_out,
            chain_index=canon_chain_index,
            b_factors=np.repeat(plddt[:, None], residue_constants.atom_type_num, axis=-1),
        )
        jname = entry["name"]
        (out_dir / f"{jname}_model.pdb").write_text(protein.to_pdb(prot))
        (out_dir / f"{jname}_model.cif").write_text(protein.to_mmcif(prot, file_id=jname, model_type="Multimer"))
        np.save(out_dir / f"{jname}_pae.npy", pae)

        sw_len = int(entry["sw_len"])
        fus_len = int(entry["fus_len"])
        bn_len = int(entry["bn_len"])
        anc_start = int(entry.get("anchor_start_0idx", 80))
        idx_a_all = np.where(canon_chain_index == 0)[0]
        idx_sw = idx_a_all[:sw_len]
        idx_anc = idx_a_all[anc_start:sw_len]
        idx_bn = idx_a_all[sw_len + fus_len : sw_len + fus_len + bn_len]
        idx_b = np.where(canon_chain_index == 1)[0]
        idx_c = np.where(canon_chain_index == 2)[0]

        state = entry["state"]
        pae_bn_tgt = sym_block_mean(pae, idx_bn, idx_b) if state in ("TH", "THE") else float("nan")
        pae_sw_eff = (
            sym_block_mean(pae, idx_sw, idx_b)
            if state == "HE"
            else (sym_block_mean(pae, idx_sw, idx_c) if state == "THE" else float("nan"))
        )
        pae_anc_bn = sym_block_mean(pae, idx_anc, idx_bn)

        summ = {
            "name": jname,
            "system": entry["system"],
            "state": state,
            "model_name": model_name,
            "num_res": num_res,
            "ptm": round(ptm, 4),
            "iptm": round(iptm, 4),
            "plddt": round(float(plddt.mean()), 2),
            "pae_anc_bn": round(pae_anc_bn, 3),
            "pae_bn_tgt": None if np.isnan(pae_bn_tgt) else round(pae_bn_tgt, 3),
            "pae_sw_eff": None if np.isnan(pae_sw_eff) else round(pae_sw_eff, 3),
            "elapsed_s": round(time.time() - ts, 2),
        }
        (out_dir / f"{jname}_summary.json").write_text(json.dumps(summ, indent=2))
        print(
            f"[AF2-IG:{model_name} {i:02d}/{len(entries)}] {jname:30s} L={num_res:3d}(b={bucket}) "
            f"pTM={summ['ptm']:.3f} ipTM={summ['iptm']:.3f} pL={summ['plddt']:4.1f} pAB={summ['pae_anc_bn']:4.1f} "
            f"pBT={str(summ['pae_bn_tgt']):>5s} pSE={str(summ['pae_sw_eff']):>5s} ({summ['elapsed_s']:.1f}s)",
            flush=True,
        )
    print(f"[AF2-IG:{model_name}] Finished {len(entries)} complexes in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
