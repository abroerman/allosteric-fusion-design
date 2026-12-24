# Automated Allosteric Fusion Design

A pipeline built on **RFD4-Proteina** that takes any target and effector-responsive conformational switch (e.g., **AS1** or **AS0**, calibrated against the experimentally validated **AS117** fusion) and automatically generates **rigid single-domain allosteric switch proteins** that mechanically couple target and effector binding through a state-dependent clash. This pipeline can be run in two modes:

1. **`--design-mode fusion` (default):** Fuses the switch onto a **pre-existing `(Binder + Target)` complex** via monomer-host RFD4-Proteina + `fp32` 6-DOF SE(3) co-refinement.
2. **`--design-mode denovo_binder`:** Co-generates a **brand-new de novo binder (`B_new`) directly off the C-terminus of the switch** in the full presence of any target (including multi-chain complexes, flexible loops/tails, and PTM-modified targets like `pT18pS19-MYL12B`) while rigidly gliding the switch along the clash-preserving SE(3) manifold, followed by optional **Stage-2.5 decoupled partial diffusion** with focused hotspot tightening, **target-only-templated AF3 refolding + multi-state counter-screening**, **untemplated AF2 monomer rigidity**, and **State-Y clash overlay mmCIF export**.

This is an automated and extended version of the design pipeline described in
Broerman, A.J., Pollmann, C., Zhao, Y. *et al.* Design of facilitated dissociation enables timing of cytokine signalling. *Nature* **647**, 528–535 (2025). https://doi.org/10.1038/s41586-025-09549-z

---

## Architecture Overview

### Mode 1: `--design-mode fusion` (Fuse Switch onto Pre-Existing Binder)

```text
Input: (Binder + Target) PDB/CIF  +  Switch State-X & State-Y PDBs (default: AS1)
  │
  ├─► Stage 0: Auto-Detect Interfaces, Core SASA & Switch Cleft / V_Y Clash Core
  │     • Protects Binder target-binding interface (< 6.5 Å), hydrophobic core (SASA < 20 Å²), & Cys in C_SEQ
  │     • Marks Binder interface (< 5.0 Å) & Switch effector cleft as C_RAS: EXPOSED
  │     • Marks Switch attachment face + broad 18-res non-interface Binder flank as C_RAS: BURIED
  │
  ├─► Stage 1: AS117-Calibrated BB+CB Basin-Clustered Seam Docking (CPU, ~90–130 s on 4 cores)
  │     • 8,000 Hopf-Fibonacci SO(3) x multi-shell Target seeds -> pre-refinement clustering (up to 90 basins)
  │     • BB+CB-only State-X clearance (0 < 2.0 Å, <= 4 < 2.5 Å), >= 5.0 Å cleft clearance, AS117-scaled
  │       State-Y BB+CB clash, Binder N-term exit alignment, 18-res patch continuity -> 12 diverse docks
  │
  ├─► Stage 1.5 (in `--dock-mode funnel`): Empirical Dockability Probe
  │     • Probes all 12 diverse docks (1 rep x 2 lengths) + AF2 -> ranks docks empirically -> promotes top 3 docks
  │
  ├─► Stage 2: Monomer-Host RFD4-Proteina + fp32 6-DOF SE(3) Co-Refinement (GPU, ~10–16 min)
  │     • Monomer-Host only (omits Target Chain B tokens -> eliminates symmetry copying & ~2x faster)
  │     • Keeps Switch & Binder in C_CRD (0.000 Å internal denoising); rigidly translates & rotates Switch in
  │       strict fp32 during t ∈ [0.08, 0.65] along tangential se(3) continuous-core + BB+CB manifold gradients
  │     • Differentiable continuous-core guidance: min-cut, Fiedler λ₂, Switch-face & 18-res Binder-patch burial,
  │       bridging core, effector cleft, and Kabsch-aligned Target BB+CB repulsion (4.6 Å); `recycle_strategy=low/flat`
  │
  ├─► Stage 3: Backbone Continuous-Core & AS117-Calibrated BB+CB Clash Evaluation
  ├─► Stage 4 (optional, `--run-af2`): AF2 Monomer Rigidity (PAE_AB, pTM, abRMS, rFus, post-AF2 Y_BBCB/Xmin_BBCB)
  └─► Stage 5 (optional, `--run-strain`): AF2 Model 1 IG (`model_1_ptm` + initial guess) TH / HE / THE Stress Test
        • Geometry-aligned State-X TH, State-Y grafted HE, and clashing State-Y THE (+200 chain breaks)
        • Explicitly audits TH State-X vs State-Y RMSD, hinge bend Δθ (vs TH & Design), rFus, rBT, & PAE(Bn↔Tgt)
```

### Mode 2: `--design-mode denovo_binder` (Direct De Novo Switch-Fused Binder Generation)
```text
Input: Target PDB/CIF (single/multi-chain, optional PTMs/ligands & flexible tails) + Switch State-X & State-Y
       + Optional `--seed-binders` (or bare target + `--hotspots` alone!)
  │
  ├─► Stage 1: BB+CB Switch Docking for De Novo Binder Cavity (Seed-Guided OR Target-Only)
  │     • Enforces State-Y BB+CB clash strictly vs `--target-clash-spec` (e.g., structured core only,
  │       independent of accessory chains / flexible tails) and State-X + effector clearance vs full rigid target
  │     • Builds round-trip validated multi-chain annotated CIFs (rigid Target + flexible `--target-free-res`
  │       + Switch 1..N_sw + expandable C-terminal `B_new`, `0 Cys`, atom-level `C_HOT`/`C_HB`/`C_RAS`,
  │       `light5_ca` Switch-face RASA)
  │
  ├─► Stage 1.5 (optional, `--dock-mode funnel`): Empirical AF3 Dockability Probe -> Promote Top Docks
  │
  ├─► Stage 2: Direct Multi-Chain De Novo Generation (`direct_binder_v5_gentle.yaml`)
  │     • Gentle early-only (`t <= 0.40`) continuous-core coupling on `B_new` (leaves `t > 0.40` pocket &
  │       sequence denoising undistorted) + strict `fp32` SE(3) Switch glide (`t ∈ [0.12, 0.65]`)
  │
  ├─► Stage 2.5 (optional, `--run-partial-diffusion`): Two-Stage Decoupled Partial Diffusion (`direct_binder_v5_pd.yaml`)
  │     • Re-annotates top AF3-refolded Stage-2 hits with focused `--pd-hotspots`, refining `B_new` + flexible
  │       target at `pt=(0.62, 0.22)` with exact `x_0_sw` recovery & SE(3) glide (`t ∈ [0.60, 0.85]`)
  │
  ├─► Stage 3 & 3B: Target-Only-Templated AF3 Complex Refolding + Multi-State Counter-Screen + Stage-3 Clash / H-Bonds
  │     • Templates ONLY rigid target core (`Switch + B_new` & flexible tails 100% untemplated; auto-selects
  │       Hopper `triton` vs Ampere/Ada `cudnn`); audits pH-7.4 directional & non-bifurcated PTM H-bonds (<2.20 Å guard)
  │     • Optional `--counterscreen-states` (off-target PTM, isoforms, free subunit) + `--include-apo`
  │
  └─► Stage 4 (optional, `--run-af2`): Untemplated AF2 Monomer Rigidity + `<design>_stateY_clash_overlay.cif` Export
```

---

## Benchmark Summary (`LHD101` + `mCherry_LaM2`, Paired `seed=42`, `recycle_strategy=low/flat`, `N=48/arm`)

### 1. Pipeline Progression (`v1 → v2 → v3 → v4`)

| Pipeline Arm | Clash Physics / Stage-2 Mode | `PAE<=6` / `<=8` | `minPAE` | `maxPTM` | Passing `med Y_BBCB` (`Yres`) | Passing `med Xmin_BBCB` | Key Milestone |
|---|---|---:|---:|---:|---:|---:|---|
| **`v1` (`low/flat`)** | All-heavy, 3 fixed docks | 12 / 15 | 4.06 Å | 0.88 | ~85 (`8r`) | ~5.8 Å | First rigid continuous-core fusions (`minC = 31.8`) |
| **`v2b` (`se3_moving_crd`)** | All-heavy + 18-res wall + SE(3) | 13 / 18 | 3.85 Å | 0.89 | ~90 (`9r`) | ~5.5 Å | Broad Binder seam (`fBn +24%`, `cut_kEnd +23%`) |
| **`v3b_funnel`** | BB/SC split + 8k SO(3) + funnel | **16 / 21** | **3.28 Å** | **0.908** | 118 (`11r`) | 5.2 Å (`4.3–7.0`) | 44% pass rate (`54% LHD101`); Target still 2–4 Å too far |
| **`v4.1_wide12`** | **`BB+CB` AS117-cal (`12` docks)** | 6 / 14 | 3.29 Å | 0.896 | 170 (`13r`) | 4.36 Å | 2.5× LHD101 `PAE<=6` jump vs uncapped `v4a`; `LaM2 Y_BBCB=249` |
| **`v4.1b_funnel`** | **`BB+CB` + `fp32` SE(3) + funnel** | 8 / 15 | 3.42 Å | 0.879 | **207 (`15r`, up to `320 / 21r`)** | **3.22 Å (`2.1–4.3`)** | **48/48 smooth `fp32` SE(3) rotations; exact `1.0× AS117` clash depth!** |

### 2. Unconfounded AF2 Model 1 IG (`TH` / `HE` / `THE`) Stress Test — `v4` vs `v3` vs `AS117`

Every single one of the **17/17** tested `v4` + `AS117` `TH` complexes stayed cleanly in **State X (`st = X`)**, confirming that `BB+CB` State-X spacing (`Xmin_BBCB = 1.48–3.22 Å`) relaxes distal sidechains cleanly while doubling State-Y steric clash depth:

| Design (`v4` Champion vs `AS117` & `v3`) | `af2 Y_BBCB` (`Yres`) | `Xmin_BBCB` (`<2.5`) | `PAE_AB` (`pTM`) | `TH rSwX` | `TH rBT` | `THE rSwY` | `THE rFus` | **`THE bend`** | **`THE rBT`** (`pBT`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AS117` (validated control)** | **262 (`15r`)** | `0.92` / `2.52` | — | 0.25 Å | 0.30 Å | 0.45 Å | 0.15 Å | **8.1°** | **0.66 Å** (`4.9`) |
| *`v3` Top-10 `LHD101` median* | *118 (`11r`)* | *5.2 Å (`0`)* | *4.1 (`0.88`)* | *0.29 Å* | *0.30 Å* | *0.37 Å* | *0.14 Å* | *5.5°* | *0.64 Å (`4.8`)* |
| **`v41b_lhd_d08_60_1`** (**`LHD101` #1**) | **261 (`20r`)** | **3.22 Å (`0`)** | **3.42 (`0.876`)** | **0.35 Å** | **0.34 Å** | **0.51 Å** | **0.39 Å** | **7.6°** | **0.89 Å** (`4.6`) |
| **`v41b_lhd_d08_60_2`** (`LHD101`) | **207 (`17r`)** | 3.04 Å (`0`) | 4.20 (`0.879`) | 0.38 Å | 0.26 Å | 0.55 Å | 0.52 Å | **6.8°** | 0.62 Å (`4.5`) |
| **`v41_lhd_d08_40_0`** (`LHD101`) | 164 (`15r`) | 4.36 Å (`0`) | **3.29 (`0.896`)** | 0.26 Å | 0.21 Å | 0.47 Å | 0.45 Å | **7.8°** | 0.62 Å (`4.7`) |
| **`v41b_lhd_d08_60_3`** (`LHD101`, `1.22× AS117`) | **320 (`21r`)** | 2.11 Å (`1`) | 3.57 (`0.821`) | 1.72 Å | 0.19 Å | 0.41 Å | 0.47 Å | 12.7° | 0.61 Å (`4.7`) |
| *`v3` Top-10 `LaM2` median* | *119 (`10r`)* | *5.0 Å (`0`)* | *4.8 (`0.86`)* | *0.28 Å* | *0.78 Å* | *0.36 Å* | *0.10 Å* | *4.3°* | *1.18 Å (`13.8`)* |
| **`v41b_lam_d11_60_0`** (**`LaM2` #1**) | **256 (`15r`)** | **2.84 Å (`0`)** | 6.37 (`0.811`) | **0.18 Å** | 0.89 Å | **0.25 Å** | **0.37 Å** | **5.3°** | **1.41 Å (`15.2`)** |
| **`v4a_lam_d08_60_0`** (**`LaM2` max disp.**) | **212 (`13r`)** | 4.75 Å (`0`) | 7.59 (`0.773`) | **0.21 Å** | 1.05 Å | **0.25 Å** | 0.66 Å | **5.0°** | **1.81 Å (`15.1`)** |
| **`v41_lam_d02_40_0`** (`LaM2`, tightest X) | **249 (`14r`)** | **1.48 Å (`2`)** | **5.29 (`0.856`)** | **0.23 Å** | **0.77 Å** | 0.53 Å | **0.34 Å** | **7.0°** | 0.93 Å (`13.2`) |
| **`v41_lam_d03_60_0`** (`LaM2`) | 163 (`12r`) | 4.41 Å (`0`) | 6.03 (`0.839`) | **0.19 Å** | 0.77 Å | 0.34 Å | 0.62 Å | **7.2°** | **1.37 Å (`15.3`)** |

---

## Installation

### Prerequisites
1. A working installation of [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina) (Python 3.12+ venv with `torch`, `numpy`, `scipy`, `biotite`, `atomworks`, and model weights).
2. *(Optional)* AlphaFold2 container/weights (used for Stage 4 monomer validation and default Stage 5 `af2_m1_ig` stress tests) and AlphaFold3 container/weights (used for `--design-mode denovo_binder` complex refolding/counter-screening or `--strain-engine af3`).

### Install the Overlay & Hooks
```bash
cd allosteric-fusion-design
./install.sh /path/to/RFD4-Proteina
```
`install.sh` copies `state_y_clash_guidance.py`, `se3_dock_refiner.py`, `direct_binder_se3_guidance.py`, and all v1/v2/v4/v5 guidance YAMLs (`state_y_clash_v4_bbcb.yaml`, `direct_binder_v5_gentle.yaml`, `direct_binder_v5_pd.yaml`) into `RFD4-Proteina`, idempotently adds the opt-in `pre_simulation`/`post_step` hooks to `guidance_model.py` and `product_space_flow_matcher.py`, and runs the complete CPU unit test suite (both v4 fusion and v5 de novo + partial-diffusion SE(3) tests under `torch.inference_mode(True)` + `bfloat16` `autocast`).

---

## Quickstart Usage

### 1. Fast Single-Pass Wide Screening (`--dock-mode wide`, default — ~12 min / binder on 1 GPU)
```bash
export RFD4_REPO=/path/to/RFD4-Proteina

# De novo heterodimer binder (untemplated AF2 monomer + Stage-5 AF2 Model 1 IG stress test)
$RFD4_REPO/.venv/bin/python run_pipeline.py \
  --binder-target /path/to/binder_target.pdb \
  --name my_binder \
  --out-dir ./runs/my_binder_v4_wide \
  --dock-mode wide \
  --run-af2 \
  --run-strain --strain-top-n 5
```

### 2. Maximum-Yield Empirical Dockability Funnel (`--dock-mode funnel` — ~25 min / binder on 1 GPU)
Probes all 12 diverse `BB+CB` docks, ranks them empirically via AF2, promotes the top 3 empirically best-fusing docks for deep 4-replicate production with `fp32` 6-DOF SE(3) co-refinement, and stress-tests the winners in AF2 Model 1 IG (`TH`/`HE`/`THE`):
```bash
# Natural nanobody / antibody binder (adds monomer-only binder/target templates; Switch & Fusion 100% untemplated)
$RFD4_REPO/.venv/bin/python run_pipeline.py \
  --binder-target /path/to/nanobody_target.pdb \
  --name my_nanobody \
  --out-dir ./runs/my_nanobody_v4_funnel \
  --dock-mode funnel --funnel-promote 3 --funnel-reps 4 \
  --run-af2 --use-binder-template \
  --run-strain --strain-top-n 5
```

### 3. Direct De Novo Switch-Fused Binder Mode (`--design-mode denovo_binder`, NEW in v5)
Generate a brand-new binder directly off Switch's C-terminus (no pre-existing binder required, or optionally guided by `--seed-binders`), with flexible target regions, atom-level PTM/H-bond conditioning, two-stage partial diffusion, target-only-templated AF3 counter-screening, and untemplated AF2 monomer rigidity (see also `examples/run_example_denovo_binder.sh`):
```bash
$RFD4_REPO/.venv/bin/python run_pipeline.py \
  --design-mode denovo_binder \
  --target /path/to/target.cif \
  --target-keep "A:81-126,C:1-151" \
  --target-free-res "C:1-15" \
  --target-clash-spec "C:16-151" \
  --switch-x /path/to/AS0_switch_X.pdb --switch-y /path/to/AS0_switch_Y.pdb \
  --hotspots "C:38,C:41,C:81,C:84,C:85" \
  --hb-acceptors "C:81,C:84" \
  --binder-lengths 105-130 \
  --dock-mode funnel --n-docks 12 --funnel-promote 6 \
  --run-partial-diffusion --pd-hotspots "C:81,C:84,C:85" --pd-top-n 6 --pd-replicates 16 \
  --counterscreen-states "alttarget=/path/to/alternative_target.cif|A:81-126,C:1-151" --include-apo \
  --run-af2 --af2-top-n 24 \
  --name my_target_switch \
  --out-dir ./runs/my_target_switch
```

### 4. Useful Flags & Modes
- `--design-mode {fusion,denovo_binder}`: Select v4 fixed-binder fusion (`fusion`, default) or v5 direct de novo C-terminal binder generation (`denovo_binder`).
- `--dock-mode {wide,funnel,top3}`: Stage-1/1.5 screening strategy (`wide` default: `12` docks × `1` rep; `funnel`: `12`-dock probe → top-`3` deep; `top3`: legacy `3` docks × `4` reps).
- `--target-keep` / `--target-free-res` / `--target-clash-spec` *(v5)*: Trim multi-chain targets, free disordered loops/tails (`C_CRD=False, C_SEQ=True`), and decouple State-Y clash partner from full rigid target clearance.
- `--hotspots` / `--hb-acceptors` / `--hb-donors` / `--target-buried` / `--dianionic-phos` / `--switch-face-rasa-mode` *(v5)*: Full atom-level RFD4 conditioning for de novo binder generation.
- `--run-partial-diffusion` / `--pd-hotspots` / `--pd-t-bb` / `--pd-t-ll` *(v5)*: Two-stage decoupled partial diffusion (`direct_binder_v5_pd.yaml`) on top AF3-refolded Stage-2 hits with focused hotspot tightening.
- `--counterscreen-states` / `--include-apo` *(v5)*: Target-only-templated multi-state AF3 selectivity screening (`name=/path/to/target.cif[|keep_spec]`) + untemplated `apo` monomer refolding.
- `--dock-rotations 8000` / `--dock-workers 4` / `--n-docks 12`: Stage-1 parallel Hopf-Fibonacci SO(3) sampling & basin count.
- `--stage2-mode {se3_moving_crd,broad_fixed,v1_fixed}`: Stage-2 co-refinement mode (`se3_moving_crd` default, using `state_y_clash_v4_bbcb.yaml`).
- `--se3-min-y-bbcb 160` / `--se3-x-tg-min 2.1`: Tune `BB+CB` State-Y clash depth (`AS117 = 262`) vs State-X clearance (`AS117_TH_1 = 2.52 Å`) during `fp32` SE(3) refinement.
- `--penalize-effector-clash` / `--no-penalize-effector-clash` (default: `--penalize-effector-clash`): Controls whether direct `Target ↔ Effector` steric clashes in State Y are penalized (`True`, default) or allowed and rewarded as productive State-Y clash volume (`--no-penalize-effector-clash`, ideal for large/bulky effectors). In both modes, `Host (Fusion + Binder) ↔ Effector` clearance (`>= 5.0 Å`) is always enforced so `HE` still binds the effector cleanly.
- `--run-strain` / `--strain-engine {af2_m1_ig,af3}` / `--strain-af2-model`: Stage-5 mechanical stress test (`af2_m1_ig` default, `model_1_ptm` for `AS1`; for switches like `AS0` that predict State Y more reliably in AF2 Model 5, pass `--strain-af2-model model_5_multimer_v3` when using monomer templates for natural binders/targets, or `model_5_ptm` for untemplated *de novo* binders).
- `--stage1-only`: Run Stage-1 `BB+CB` basin-clustered seam docking and Stage-2 YAML generation on CPU without GPU.

### 4. Recommended Candidate Selection Filters (Pipeline v4)
- **Monomer AF2:** `af2_pae_anc_bn <= 7.0 Å` (ideal `<= 5.0 Å`), `af2_anc_bn_rmsd_A <= 1.5 Å`, **`af2_fus_rmsd_A <= 0.8 Å`**, `des_minC >= 35`, **`af2_Ybbcb >= 160`** (ideal `200–280`, matching `AS117 = 262`), **`af2_Xmin_bbcb >= 1.4 Å` & `af2_X_bbcb25 <= 4`**, `af2_cleft_A >= 4.5 Å`.
- **Strained Ternary AF2 Model 1 IG (`THE`):** Verify **`th_state == "X"` (`th_rSwX <= 1.0 Å`)**, clean State-X Target binding (`th_rBT <= 1.0 Å`), **`the_rSwY <= 0.8 Å`**, `the_pae_SwEff <= 5.0 Å`, **`the_rFus <= 0.6 Å`**, **`the_bend_TH_deg <= 8.0°`** (matches/beats `AS117` `8.1°`), and clear State-Y Target destabilization (`the_rBT > th_rBT` / `the_pae_BnTgt > th_pae_BnTgt`).
