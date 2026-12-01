# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-28T20:55:46Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=2)` (3-seed ensemble, schema `physmem-v2-model-6`, 7,798,835 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 15 / 15 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bin_clearing` | 315 | **0.967** | 0.839 | `0.0545` | `0.0571` | `0.0524` | `0.136` | **FULL** |
| `connector_insert` | 118 | **0.846** | - | `0.1045` | `0.1041` | `0.1020` | `0.227` | **FULL** |
| `door_open` | 138 | **0.769** | 0.945 | `0.1418` | `0.1390` | `0.1505` | `0.258` | **FULL** |
| `drawer_open` | 84 | **0.784** | 0.592 | `0.2080` | `0.2063` | `0.2132` | `0.241` | **FULL** |
| `fixture_place` | 196 | **0.952** | 0.483 | `0.0732` | `0.0669` | `0.0701` | `0.122` | **FULL** |
| `handheld_driver_screw` | 70 | **0.831** | 0.934 | `0.1705` | `0.1862` | `0.1749` | `0.372` | **FULL** |
| `handheld_tweezer_smd` | 100 | **0.898** | 0.968 | `0.1778` | `0.1834` | `0.1851` | `0.316` | **FULL** |
| `kitting_pocket` | 262 | **0.951** | 0.931 | `0.0245` | `0.0260` | `0.0278` | `0.219` | **FULL** |
| `pcb_ffc_zif` | 116 | **0.885** | 0.759 | `0.1105` | `0.1452` | `0.1284` | `0.128` | **FULL** |
| `peg_insert` | 89 | **0.832** | 0.552 | `0.1113` | `0.1141` | `0.1108` | `0.251` | **FULL** |
| `pouch_transfer` | 96 | **0.991** | 0.860 | `0.0399` | `0.0387` | `0.0380` | `0.178` | **FULL** |
| `small_peg_insert` | 57 | **0.885** | 0.364 | `0.0949` | `0.0953` | `0.0952` | `0.304` | **FULL** |
| `surgical_tissue_suture` | 116 | **0.848** | 0.653 | `0.1302` | `0.1346` | `0.1310` | `0.183` | **FULL** |
| `tight_insert` | 304 | **0.901** | 0.757 | `0.0824` | `0.0843` | `0.0827` | `0.306` | **FULL** |
| `twist_lock` | 164 | **0.810** | 0.754 | `0.1369` | `0.1391` | `0.1394` | `0.233` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.750** | +0.125 | -0.125 | 0.25 → **0.12** | 18 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.875** | +0.875 | +0.250 | 0.50 → **0.00** | 17 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.38 → **0.38** | 19 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.50 → **0.25** | 19 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.812** | +0.375 | +0.031 | 0.50 → **0.38** | 86 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.375** | +0.125 | -0.042 | 0.50 → **0.00** | 44 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.500** | -0.250 | -0.250 | 0.00 → **0.00** | 42 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.500** | -0.125 | -0.125 | 0.00 → **0.00** | 33 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.000** | -0.250 | -0.250 | 0.25 → **0.00** | 36 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.250** | -0.250 | -0.125 | 0.25 → **0.00** | 81 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 21 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 20 (160 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.416` → Adaptive `0.610` → **`PhysMemV2 learned_gated` `0.578`** (`+0.163` vs scripted, `-0.032` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.312` → Adaptive `0.144` → **`PhysMemV2 learned_gated` `0.100`**
- **Total Verified Neural Inference Calls:** `597` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.750** (0.12) | 0.875 (0.00) | 0.875 (0.00) | -0.125 | -0.125 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.625 (0.00) | 0.625 (0.00) | +0.000 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.750 (0.00) | 0.500 (0.00) | +0.125 | +0.375 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bin_clearing/probe (lot)` | 8 | **0.812** (0.38) | 0.656 (0.38) | 0.625 (0.38) | +0.156 | +0.188 |
| `fixture_place/probe` | 8 | **0.500** (0.00) | 0.500 (0.00) | 0.500 (0.00) | +0.000 | +0.000 |
| **Mean (6 cells)** | - | **0.760** | 0.734 | 0.688 | **+0.026** | **+0.073** |
