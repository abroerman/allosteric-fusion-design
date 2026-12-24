#!/usr/bin/env python3
"""Fast CPU unit tests validating Pipeline v2 installation:
  1. Monomer-host continuous-core guidance (Kabsch target alignment, strictly zero grad on pinned domains,
     active fusion continuous-core & target steric repulsion gradients).
  2. SE3DockRefiningGuidanceMetric (moving_crd) under PyTorch Lightning's real torch.inference_mode(True):
     smooth 6-DOF rigid-body Switch translation+rotation on the clash-feasible manifold with 0.000 A internal
     Switch RMSD and zero NaNs in updated batch[C_CRD].
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parent.parent
RFD4_REPO = Path(os.environ.get("RFD4_REPO", ".")).resolve()
if (RFD4_REPO / "src").exists():
    sys.path.insert(0, str(RFD4_REPO / "src"))

from atomworks.ml.conditions import C_CRD
from rfproteina.conditions import C_CRDGRP
from rfproteina.guidance.guidance_model import GuidanceModel
from rfproteina.metrics.custom_metrics.direct_binder_se3_guidance import (
    DirectSwitchBinderSE3Guidance,
)
from rfproteina.metrics.custom_metrics.se3_dock_refiner import (
    SE3DockRefiningGuidanceMetric,
    _kabsch_align,
    _rot_angle_deg,
)
from rfproteina.metrics.custom_metrics.state_y_clash_guidance import (
    StateYClashGuidanceMetric,
    _parse_pdb_coords,
)


def main() -> None:
    assert hasattr(GuidanceModel, "pre_simulation") and hasattr(GuidanceModel, "post_step"), (
        "GuidanceModel missing opt-in pre_simulation/post_step hooks! Run ./install.sh first."
    )

    sw_x = PKG_ROOT / "examples/AS1_switch_X.pdb"
    sw_y = PKG_ROOT / "examples/AS1_switch_Y.pdb"
    assert sw_x.exists() and sw_y.exists(), f"Missing example switch PDBs under {PKG_ROOT / 'examples'}"

    sx_ca_map, _ = _parse_pdb_coords(sw_x)
    sx_res = sorted(r for (c, r) in sx_ca_map if c == "A")
    sw_ca = np.array([sx_ca_map[("A", r)] for r in sx_res], dtype=np.float32)

    rng = np.random.default_rng(0)
    bn_ca = np.linspace([0, 0, 0], [18, 8, 6], 40, dtype=np.float32) + rng.normal(0, 1.5, (40, 3)).astype(np.float32)
    bn_ca += sw_ca[-1] + np.array([15.0, -6.0, 4.0], dtype=np.float32)
    tg_ca = bn_ca[:30] + np.array([12.0, 10.0, 0.0], dtype=np.float32)

    tmp_bt = Path("/tmp/test_fd_synth_bt.pdb")
    lines = []
    ai = 1
    for i, (x, y, z) in enumerate(bn_ca, 1):
        lines.append(f"ATOM  {ai:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        ai += 1
    for i, (x, y, z) in enumerate(tg_ca, 1):
        lines.append(f"ATOM  {ai:5d}  CA  ALA B{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        ai += 1
    tmp_bt.write_text("".join(lines))

    # --- Test 1: StateYClashGuidanceMetric (monomer-host gradient isolation + target repulsion) ---
    metric = StateYClashGuidanceMetric(
        switch_x_pdb=str(sw_x),
        switch_y_pdb=str(sw_y),
        binder_target_pdbs=[str(tmp_bt)],
        d_target_clear=5.8,
    )

    fus_mid = np.linspace(sw_ca[-1], bn_ca[0], 45, dtype=np.float32) + rng.normal(0, 1.5, (45, 3)).astype(np.float32)
    fus_clash = tg_ca[:5] + 0.5
    fus_ca = np.concatenate([fus_mid, fus_clash], axis=0)
    host_ca = np.concatenate([sw_ca, fus_ca, bn_ca], axis=0)

    n_tok = len(host_ca)
    bb_ca = torch.tensor(host_ca[None] / 10.0, dtype=torch.float32, requires_grad=True)
    crdgrp = torch.full((1, n_tok, 37), -1, dtype=torch.long)
    crdgrp[0, :114, :4] = 0
    crdgrp[0, 115 + 50 + 1 :, :4] = 0

    batch = {
        "padding_mask": torch.ones((1, n_tok), dtype=torch.bool),
        "is_in_context_conditioning": torch.zeros((1, n_tok), dtype=torch.bool),
        "chain_iid": torch.zeros((1, n_tok), dtype=torch.long),
        C_CRDGRP.full_name: crdgrp,
    }

    out = metric.compute(bb_ca=bb_ca, batch=batch)
    loss = (
        0.65 * out["mincut_loss"]
        + 0.65 * out["fiedler_loss"]
        + 0.60 * out["sw_face_burial_loss"]
        + 0.75 * out["bn_patch_burial_loss"]
        + 0.25 * out["bridge_core_loss"]
        + 0.04 * out["target_x_repulsion_loss"]
        + 0.06 * out["cleft_loss"]
    )
    loss.backward()

    g = bb_ca.grad[0].norm(dim=-1)
    g_sw = float(g[:115].max())
    g_fus = float(g[115 : 115 + 50].max())
    g_bn = float(g[115 + 50 :].max())
    print(
        f"[TEST 1: Guidance] mincut={out['mincut_loss'].item():.3f} fiedler={out['fiedler_loss'].item():.3f} "
        f"tg_rep={out['target_x_repulsion_loss'].item():.2f} | max|grad|: sw={g_sw:.4f} fus={g_fus:.4f} bn={g_bn:.4f}"
    )
    assert torch.isfinite(bb_ca.grad).all(), "Non-finite gradient detected!"
    assert g_sw == 0.0 and g_bn == 0.0, f"Expected strictly zero grad on pinned domains, got sw={g_sw}, bn={g_bn}"
    assert g_fus > 0.0 and out["target_x_repulsion_loss"].item() > 5.0

    # --- Test 2: SE3DockRefiningGuidanceMetric (moving_crd) under PyTorch Lightning torch.inference_mode(True) ---
    with torch.inference_mode(True):
        se3_metric = SE3DockRefiningGuidanceMetric(
            switch_x_pdb=str(sw_x),
            switch_y_pdb=str(sw_y),
            binder_target_pdbs=[str(tmp_bt)],
            se3_mode="moving_crd",
            se3_use_bbcb=True,
            se3_min_y_bb=0,
            se3_min_y_bbcb=0,
            se3_cleft_min_A=2.0,
            se3_t_start=0.08,
            se3_t_end=0.65,
        )
        coords = torch.zeros((1, n_tok, 37, 3), dtype=torch.float32)
        coords[0, :, 1, :] = torch.tensor(host_ca, dtype=torch.float32)
        coords[0, :, 0, :] = coords[0, :, 1, :] + torch.tensor([1.0, 0.0, 0.0])
        coords[0, :, 2, :] = coords[0, :, 1, :] + torch.tensor([0.0, 1.0, 0.0])
        coords[0, :, 3, :] = coords[0, :, 1, :] + torch.tensor([0.0, 0.0, 1.0])
        c_crd = torch.full((1, n_tok, 37, 3), float("nan"), dtype=torch.float32)
        c_crd[0, :114, :4, :] = coords[0, :114, :4, :]
        c_crd[0, 115 + 50 + 1 :, :4, :] = coords[0, 115 + 50 + 1 :, :4, :]
        batch_se3 = {
            **batch,
            "coords": coords,
            C_CRD.full_name: c_crd,
        }
        torch.manual_seed(0)
        x = {"bb_ca": torch.randn((1, n_tok, 3), dtype=torch.float32)}
        ts = {"bb_ca": torch.linspace(0.0, 1.0, 21)}
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            x = se3_metric.pre_simulation(x=x, batch=batch_se3, ts=ts)
            assert se3_metric._sim_state[0]["active"], "SE3DockRefiningGuidanceMetric failed to activate!"
            x_1_pred = {"bb_ca": torch.tensor(host_ca[None] / 10.0, dtype=torch.float32)}
            for step in range(20):
                x = se3_metric.post_step(
                    x=x, x_1_pred=x_1_pred, batch=batch_se3, t={"bb_ca": ts["bb_ca"][step : step + 1]}, ts=ts, step=step, nsteps=20
                )
        assert se3_metric._sim_state[0]["cur_R"].dtype == torch.float32, "cur_R was downcast out of fp32!"
        sw_init = coords[0, :114, 1, :]
        sw_final = x["bb_ca"][0, :114] * 10.0
        R_fit, t_fit = _kabsch_align(sw_init, sw_final)
        int_rmsd = float(torch.sqrt(((sw_init @ R_fit.T + t_fit - sw_final) ** 2).sum(-1).mean()).item())
        d_tr = float(torch.linalg.norm(se3_metric._sim_state[0]["cur_t"]).item())
        d_rt = _rot_angle_deg(se3_metric._sim_state[0]["cur_R"])
        assert int_rmsd < 1e-4, f"Internal Switch RMSD drifted: {int_rmsd}"
        assert torch.isfinite(batch_se3[C_CRD.full_name][0, :114, :4, :]).all()
        assert (d_tr > 0.1) and (d_rt > 0.5), f"SE(3) refiner did not translate+rotate smoothly in fp32: dTrans={d_tr}, dRot={d_rt}"
        print(f"[TEST 2: SE3 moving_crd (BB+CB, bf16 autocast -> fp32) under inference_mode] intRMSD={int_rmsd:.6f}A | dTrans={d_tr:.2f}A dRot={d_rt:.1f}deg")

    # Test 3: --no-penalize-effector-clash (penalize_effector_clash=False):
    # Target overlapping Effector MUST be accepted (and counted in Ybbcb) when False, REJECTED when True,
    # while Binder or Fusion overlapping Effector MUST still be rejected / penalized in BOTH modes!
    with torch.inference_mode(True):
        sx_h_np = se3_metric.sx_heavy_ref.numpy()
        eff_ca_np = se3_metric.cleft_excl_ca.numpy()
        all_sw_eff = np.concatenate([sx_h_np, eff_ca_np], axis=0)
        sw_com_np = sx_h_np.mean(axis=0)
        out_dir = eff_ca_np.mean(axis=0) - sw_com_np
        out_dir = (out_dir / (np.linalg.norm(out_dir) + 1e-6)).astype(np.float32)

        # Pick exposed Effector CA points (>= 3.5 A from Switch_X) so Target-on-Eff has zero Switch_X clash!
        d_eff_sx = np.linalg.norm(eff_ca_np[:, None, :] - sx_h_np[None, :, :], axis=-1).min(axis=1)
        exposed_eff = eff_ca_np[d_eff_sx >= 3.5]
        if len(exposed_eff) < 10:
            order = np.argsort((eff_ca_np - sw_com_np) @ out_dir)[::-1]
            exposed_eff = eff_ca_np[order[: min(12, len(order))]] + 1.5 * out_dir
        tg_on_eff = exposed_eff[:25].astype(np.float32)

        # Place Binder well away (> 25 A) from BOTH Switch_X and Effector
        bn_local = sw_ca[:30] - sw_ca[:30].mean(axis=0)
        bn_far = (bn_local + all_sw_eff.max(axis=0) + np.array([35.0, 35.0, 35.0], dtype=np.float32)).astype(np.float32)
        tmp_bt_eff = Path("/tmp/test_fd_synth_bt_eff.pdb")
        with tmp_bt_eff.open("w") as fh:
            ai = 1
            for ri, xyz in enumerate(bn_far, 1):
                fh.write(f"ATOM  {ai:5d}  CA  ALA A{ri:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C\n")
                ai += 1
            for ri, xyz in enumerate(tg_on_eff, 1):
                fh.write(f"ATOM  {ai:5d}  CA  ALA B{ri:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C\n")
                ai += 1

        # Build second synthetic BT PDB where Binder sits on exposed Effector (clear of Switch_X) -> MUST STILL fail!
        bn_on_eff = np.concatenate(
            [tg_on_eff[:10], tg_on_eff[0] + np.outer(np.linspace(4.0, 24.0, 20), out_dir)], axis=0
        ).astype(np.float32)
        tg_far = (bn_far[:25] + np.array([15.0, 0.0, 0.0], dtype=np.float32)).astype(np.float32)
        tmp_bt_bneff = Path("/tmp/test_fd_synth_bt_bneff.pdb")
        with tmp_bt_bneff.open("w") as fh:
            ai = 1
            for ri, xyz in enumerate(bn_on_eff, 1):
                fh.write(f"ATOM  {ai:5d}  CA  ALA A{ri:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C\n")
                ai += 1
            for ri, xyz in enumerate(tg_far, 1):
                fh.write(f"ATOM  {ai:5d}  CA  ALA B{ri:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C\n")
                ai += 1

        def _make_se3_batch(bn_arr: np.ndarray, fus_arr: np.ndarray) -> tuple[dict, dict, dict, torch.Tensor]:
            h_ca = np.concatenate([sw_ca, fus_arr, bn_arr], axis=0)
            nt = len(h_ca)
            c = torch.zeros((1, nt, 37, 3), dtype=torch.float32)
            c[0, :, 1, :] = torch.tensor(h_ca, dtype=torch.float32)
            c[0, :, 0, :] = c[0, :, 1, :] + torch.tensor([1.0, 0.0, 0.0])
            c[0, :, 2, :] = c[0, :, 1, :] + torch.tensor([0.0, 1.0, 0.0])
            c[0, :, 3, :] = c[0, :, 1, :] + torch.tensor([0.0, 0.0, 1.0])
            cc = torch.full((1, nt, 37, 3), float("nan"), dtype=torch.float32)
            cc[0, :114, :4, :] = c[0, :114, :4, :]
            cc[0, 115 + len(fus_arr) + 1 :, :4, :] = c[0, 115 + len(fus_arr) + 1 :, :4, :]
            cg = torch.full((1, nt, 37), -1, dtype=torch.long)
            cg[0, :114, :4] = 0
            cg[0, 115 + len(fus_arr) + 1 :, :4] = 0
            b_dict = {
                "padding_mask": torch.ones((1, nt), dtype=torch.bool),
                "is_in_context_conditioning": torch.zeros((1, nt), dtype=torch.bool),
                "chain_iid": torch.zeros((1, nt), dtype=torch.long),
                C_CRDGRP.full_name: cg,
                "coords": c,
                C_CRD.full_name: cc,
            }
            x_dict = {"bb_ca": torch.zeros((1, nt, 3), dtype=torch.float32)}
            ts_dict = {"bb_ca": torch.linspace(0.0, 1.0, 5)}
            return b_dict, x_dict, ts_dict, torch.tensor(h_ca[None] / 10.0, dtype=torch.float32)

        fus_far = np.linspace(
            bn_far[0] + np.array([15.0, 0.0, 0.0], dtype=np.float32),
            bn_far[-1] + np.array([15.0, 0.0, 0.0], dtype=np.float32),
            50,
            dtype=np.float32,
        )
        b3, x3, ts3, bb_ca3 = _make_se3_batch(bn_far, fus_far)

        m_pen = SE3DockRefiningGuidanceMetric(
            switch_x_pdb=str(sw_x), switch_y_pdb=str(sw_y), binder_target_pdbs=[str(tmp_bt_eff)],
            se3_mode="moving_crd", se3_use_bbcb=True, se3_min_y_bbcb=0, se3_cleft_min_A=5.0,
            penalize_effector_clash=True,
        )
        m_allow = SE3DockRefiningGuidanceMetric(
            switch_x_pdb=str(sw_x), switch_y_pdb=str(sw_y), binder_target_pdbs=[str(tmp_bt_eff)],
            se3_mode="moving_crd", se3_use_bbcb=True, se3_min_y_bbcb=0, se3_cleft_min_A=5.0,
            penalize_effector_clash=False,
        )
        m_pen.pre_simulation(x=x3, batch=b3, ts=ts3)
        m_allow.pre_simulation(x=x3, batch=b3, ts=ts3)
        ok_pen, y_pen, clf_pen = m_pen._check_manifold_feasible(m_pen._sim_state[0], torch.eye(3), torch.zeros(3))
        ok_allow, y_allow, clf_allow = m_allow._check_manifold_feasible(m_allow._sim_state[0], torch.eye(3), torch.zeros(3))
        assert (not ok_pen) and (clf_pen < 2.0), f"penalize_effector_clash=True should reject Target-on-Effector: ok={ok_pen}, clf={clf_pen}"
        assert ok_allow and (clf_allow > 10.0) and (y_allow > y_pen), (
            f"penalize_effector_clash=False should accept Target-on-Effector & count it in Y: ok={ok_allow}, clf={clf_allow}, y={y_allow} vs {y_pen}"
        )

        # Verify cleft_loss in differentiable compute(): Target-on-Effector -> 0 when False, >0 when True
        out_pen = m_pen.compute(bb_ca=bb_ca3, batch=b3)
        out_allow = m_allow.compute(bb_ca=bb_ca3, batch=b3)
        assert float(out_pen["cleft_loss"].item()) > 1.0 and float(out_allow["cleft_loss"].item()) == 0.0, (
            f"Expected cleft_loss >1 when True and 0 when False for Target-on-Effector, got "
            f"{out_pen['cleft_loss'].item():.3f} vs {out_allow['cleft_loss'].item():.3f}"
        )

        # Verify Binder-on-Effector is STILL strictly rejected even when penalize_effector_clash=False!
        b3_bn, x3_bn, ts3_bn, _ = _make_se3_batch(bn_on_eff, fus_far)
        m_allow_bn = SE3DockRefiningGuidanceMetric(
            switch_x_pdb=str(sw_x), switch_y_pdb=str(sw_y), binder_target_pdbs=[str(tmp_bt_bneff)],
            se3_mode="moving_crd", se3_use_bbcb=True, se3_min_y_bbcb=0, se3_cleft_min_A=5.0,
            penalize_effector_clash=False,
        )
        m_allow_bn.pre_simulation(x=x3_bn, batch=b3_bn, ts=ts3_bn)
        ok_bn_eff, _, clf_bn_eff = m_allow_bn._check_manifold_feasible(m_allow_bn._sim_state[0], torch.eye(3), torch.zeros(3))
        assert (not ok_bn_eff) and (clf_bn_eff < 2.0), (
            f"penalize_effector_clash=False MUST STILL reject Binder-on-Effector: ok={ok_bn_eff}, clf={clf_bn_eff}"
        )

        # Verify Fusion-on-Effector STILL triggers cleft_loss > 0 when penalize_effector_clash=False!
        fus_on_eff = fus_far.copy()
        fus_on_eff[:5] = tg_on_eff[:5]
        b3_fe, _, _, bb_ca3_fe = _make_se3_batch(bn_far, fus_on_eff)
        out_allow_fe = m_allow.compute(bb_ca=bb_ca3_fe, batch=b3_fe)
        assert float(out_allow_fe["cleft_loss"].item()) > 1.0, (
            f"penalize_effector_clash=False MUST STILL penalize Fusion-on-Effector in cleft_loss, got {out_allow_fe['cleft_loss'].item():.3f}"
        )

        print(
            f"[TEST 3: penalize_effector_clash flag] Target-on-Eff: pen=True(ok={ok_pen}, clf={clf_pen:.1f}A, y={y_pen}, cleftL={out_pen['cleft_loss'].item():.2f}) "
            f"| pen=False(ok={ok_allow}, clf={clf_allow:.1f}A, y={y_allow}, cleftL={out_allow['cleft_loss'].item():.2f}) "
            f"| Binder-on-Eff(pen=False): ok={ok_bn_eff} clf={clf_bn_eff:.1f}A | Fus-on-Eff(pen=False): cleftL={out_allow_fe['cleft_loss'].item():.2f}"
        )
        tmp_bt_eff.unlink(missing_ok=True)
        tmp_bt_bneff.unlink(missing_ok=True)

    # --- Test 4: Pipeline v5 DirectSwitchBinderSE3Guidance (de novo t_init=0 AND partial diffusion t_init=0.62) ---
    tmp_tg_v5 = Path("/tmp/test_fd_v5_target.pdb")
    # Build synthetic 2-chain target: Chain A (20 res rigid) + Chain C (5 res free + 45 res rigid clash core)
    tg_a_ca = np.linspace([32.0, 22.0, 0.0], [45.0, 25.0, 8.0], 20, dtype=np.float32)
    tg_c_free = np.linspace([20.0, 12.0, 4.0], [24.0, 14.0, 4.0], 5, dtype=np.float32)
    tg_c_core = np.linspace([16.0, 8.0, 0.0], [34.0, -4.0, 10.0], 45, dtype=np.float32) + rng.normal(0, 1.0, (45, 3)).astype(np.float32)
    with tmp_tg_v5.open("w") as fh:
        ai = 1
        for ri, xyz in enumerate(tg_a_ca, 1):
            fh.write(f"ATOM  {ai:5d}  CA  ALA A{ri:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C\n")
            ai += 1
        for ri, xyz in enumerate(np.concatenate([tg_c_free, tg_c_core], axis=0), 1):
            fh.write(f"ATOM  {ai:5d}  CA  ALA C{ri:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C\n")
            ai += 1

    bn_new_ca = np.linspace(sw_ca[-1] + [2.0, 0.0, 0.0], tg_c_core[0] - [4.0, 0.0, 0.0], 90, dtype=np.float32) + rng.normal(0, 1.8, (90, 3)).astype(np.float32)
    v5_all_ca = np.concatenate([tg_a_ca, tg_c_free, tg_c_core, sw_ca, bn_new_ca], axis=0)
    n_v5 = len(v5_all_ca)
    n_a, n_cf, n_cc, n_sw, n_bn = len(tg_a_ca), len(tg_c_free), len(tg_c_core), len(sw_ca), len(bn_new_ca)
    sw_off = n_a + n_cf + n_cc

    cids_v5 = torch.zeros((1, n_v5), dtype=torch.long)
    cids_v5[0, n_a : sw_off] = 1
    cids_v5[0, sw_off:] = 2
    crdgrp_v5 = torch.full((1, n_v5, 37), -1, dtype=torch.long)
    crdgrp_v5[0, :n_a, :4] = 0                      # Chain A rigid
    crdgrp_v5[0, n_a + n_cf : sw_off, :4] = 0       # Chain C core rigid (first 5 res FREE!)
    crdgrp_v5[0, sw_off : sw_off + n_sw - 1, :4] = 0  # Switch 1..N_sw-1 rigid (N_sw & B_new FREE!)

    coords_v5 = torch.zeros((1, n_v5, 37, 3), dtype=torch.float32)
    coords_v5[0, :, 1, :] = torch.tensor(v5_all_ca, dtype=torch.float32)
    coords_v5[0, :, 0, :] = coords_v5[0, :, 1, :] + torch.tensor([1.0, 0.0, 0.0])
    coords_v5[0, :, 2, :] = coords_v5[0, :, 1, :] + torch.tensor([0.0, 1.0, 0.0])
    coords_v5[0, :, 3, :] = coords_v5[0, :, 1, :] + torch.tensor([0.0, 0.0, 1.0])
    c_crd_v5 = torch.full((1, n_v5, 37, 3), float("nan"), dtype=torch.float32)
    pin_m = crdgrp_v5[0, :, 0] == 0
    c_crd_v5[0, pin_m, :4, :] = coords_v5[0, pin_m, :4, :]

    batch_v5 = {
        "padding_mask": torch.ones((1, n_v5), dtype=torch.bool),
        "is_in_context_conditioning": torch.zeros((1, n_v5), dtype=torch.bool),
        "chain_iid": cids_v5,
        C_CRDGRP.full_name: crdgrp_v5,
        "coords": coords_v5,
        C_CRD.full_name: c_crd_v5,
    }

    v5_metric = DirectSwitchBinderSE3Guidance(
        switch_x_pdb=str(sw_x),
        switch_y_pdb=str(sw_y),
        target_cif=str(tmp_tg_v5),
        target_free_spec="C:1-5",
        target_clash_spec="C:6-50",
        se3_min_y_bbcb=0,
        se3_cleft_min_A=2.0,
        se3_x_tg_min_A=1.5,
        se3_t_start=0.10,
        se3_t_end=0.65,
    )

    # 4a. Differentiable compute(): strictly zero grad on target & Switch, active grad on B_new!
    bb_ca_v5 = torch.tensor(v5_all_ca[None] / 10.0, dtype=torch.float32, requires_grad=True)
    out_v5 = v5_metric.compute(bb_ca=bb_ca_v5, batch=batch_v5)
    loss_v5 = (
        0.045 * out_v5["mincut_loss"]
        + 0.040 * out_v5["fiedler_loss"]
        + 0.035 * out_v5["sw_face_burial_loss"]
        + 0.025 * out_v5["cleft_loss"]
    )
    loss_v5.backward()
    gv5 = bb_ca_v5.grad[0].norm(dim=-1)
    assert torch.isfinite(bb_ca_v5.grad).all(), "v5 non-finite gradient!"
    assert float(gv5[: sw_off + n_sw].max()) == 0.0, f"v5 leaked grad onto Target/Switch: {float(gv5[: sw_off + n_sw].max())}"
    assert float(gv5[sw_off + n_sw :].max()) > 0.0, "v5 zero grad on de novo B_new!"

    # 4b. De novo (t_init=0.0) & Partial Diffusion (t_init=0.62) SE(3) updates under inference_mode + bf16 autocast!
    for mode_lbl, t0_val, t1_val, t_st, t_en in [
        ("denovo", 0.0, 1.0, 0.10, 0.65),
        ("partial_diff", 0.62, 1.0, 0.62, 0.85),
    ]:
        with torch.inference_mode(True):
            m_run = DirectSwitchBinderSE3Guidance(
                switch_x_pdb=str(sw_x),
                switch_y_pdb=str(sw_y),
                target_cif=str(tmp_tg_v5),
                target_free_spec="C:1-5",
                target_clash_spec="C:6-50",
                se3_min_y_bbcb=0,
                se3_cleft_min_A=2.0,
                se3_x_tg_min_A=1.5,
                se3_t_start=t_st,
                se3_t_end=t_en,
            )
            b_cp = {**batch_v5, C_CRD.full_name: c_crd_v5.clone()}
            torch.manual_seed(3)
            x0_noise = torch.randn((1, n_v5, 3), dtype=torch.float32)
            x_clean = torch.tensor(v5_all_ca[None] / 10.0, dtype=torch.float32)
            x_run = {"bb_ca": (1.0 - t0_val) * x0_noise + t0_val * x_clean}
            ts_run = {"bb_ca": torch.linspace(t0_val, t1_val, 16)}
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                x_run = m_run.pre_simulation(x=x_run, batch=b_cp, ts=ts_run)
                assert m_run._sim_state[0]["active"], f"v5 {mode_lbl} failed to activate!"
                # Verify exact x_0_sw recovery for partial diffusion!
                if t0_val > 0.0:
                    rec_err = float((m_run._sim_state[0]["x_0_sw"] - x0_noise[0, sw_off : sw_off + n_sw - 1]).abs().max().item())
                    assert rec_err < 1e-4, f"v5 partial_diff x_0_sw recovery error too large: {rec_err}"
                for step in range(15):
                    x_run = m_run.post_step(
                        x=x_run,
                        x_1_pred={"bb_ca": x_clean},
                        batch=b_cp,
                        t={"bb_ca": ts_run["bb_ca"][step : step + 1]},
                        ts=ts_run,
                        step=step,
                        nsteps=15,
                    )
            sw_i = coords_v5[0, sw_off : sw_off + n_sw - 1, 1, :]
            sw_f = x_run["bb_ca"][0, sw_off : sw_off + n_sw - 1] * 10.0
            Rf, tf = _kabsch_align(sw_i, sw_f)
            irmsd = float(torch.sqrt(((sw_i @ Rf.T + tf - sw_f) ** 2).sum(-1).mean()).item())
            assert irmsd < 1e-4, f"v5 {mode_lbl} internal Switch RMSD drifted: {irmsd}"
            assert torch.isfinite(b_cp[C_CRD.full_name][0, sw_off : sw_off + n_sw - 1, :4, :]).all()
            d_tr = float(torch.linalg.norm(m_run._sim_state[0]["cur_t"]).item())
            d_rt = _rot_angle_deg(m_run._sim_state[0]["cur_R"])
            assert d_tr > 0.05 and d_rt > 0.2, f"v5 {mode_lbl} did not glide smoothly: dTrans={d_tr}, dRot={d_rt}"
            print(f"[TEST 4 ({mode_lbl}): v5 DirectSwitchBinderSE3Guidance] intRMSD={irmsd:.6f}A | dTrans={d_tr:.2f}A dRot={d_rt:.1f}deg")

    tmp_tg_v5.unlink(missing_ok=True)
    tmp_bt.unlink(missing_ok=True)
    print("[UNIT TEST] ALL PIPELINE v4 + v5 (FUSION & DIRECT DE NOVO BINDER SE3) CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
