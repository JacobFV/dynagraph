# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-28T19:36:36Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=2)` (3-seed ensemble, schema `physmem-v2-model-6`, 6,200,851 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 14 / 15 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bin_clearing` | 195 | **0.949** | 0.944 | `0.0588` | `0.0589` | `0.0582` | `0.132` | **FULL** |
| `connector_insert` | 58 | **0.936** | - | `0.0772` | `0.0803` | `0.0720` | `0.206` | **FULL** |
| `door_open` | 90 | **0.708** | 0.926 | `0.1469` | `0.1444` | `0.1440` | `0.270` | S1-guard |
| `drawer_open` | 54 | **0.814** | 0.685 | `0.1993` | `0.2205` | `0.2047` | `0.376` | **FULL** |
| `fixture_place` | 122 | **0.940** | 0.412 | `0.0766` | `0.0749` | `0.0674` | `0.187` | **FULL** |
| `handheld_driver_screw` | 52 | **0.777** | 0.964 | `0.1683` | `0.1809` | `0.1531` | `0.380` | **FULL** |
| `handheld_tweezer_smd` | 72 | **0.883** | 0.975 | `0.1710` | `0.1820` | `0.1691` | `0.324` | **FULL** |
| `kitting_pocket` | 128 | **0.909** | 0.984 | `0.0205` | `0.0205` | `0.0187` | `0.216` | **FULL** |
| `pcb_ffc_zif` | 84 | **0.895** | 0.554 | `0.1173` | `0.1440` | `0.1111` | `0.132` | **FULL** |
| `peg_insert` | 57 | **0.817** | 0.268 | `0.1125` | `0.1179` | `0.1126` | `0.235` | **FULL** |
| `pouch_transfer` | 69 | **0.965** | 0.944 | `0.0279` | `0.0237` | `0.0249` | `0.171` | **FULL** |
| `small_peg_insert` | 37 | **0.863** | 0.543 | `0.0870` | `0.0879` | `0.0844` | `0.314` | **FULL** |
| `surgical_tissue_suture` | 84 | **0.869** | 0.605 | `0.1297` | `0.1310` | `0.1308` | `0.188` | **FULL** |
| `tight_insert` | 180 | **0.874** | 0.835 | `0.0949` | `0.0988` | `0.0933` | `0.322` | **FULL** |
| `twist_lock` | 103 | **0.822** | 0.757 | `0.1382` | `0.1365` | `0.1390` | `0.223` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.750** | +0.125 | -0.125 | 0.25 → **0.12** | 18 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.875** | +0.875 | +0.250 | 0.50 → **0.00** | 17 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.12** | 10 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.38 → **0.38** | 19 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.50 → **0.25** | 19 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.812** | +0.375 | +0.031 | 0.50 → **0.38** | 86 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.12** | 36 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.875** | +0.125 | +0.125 | 0.00 → **0.00** | 29 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 34 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.375** | +0.125 | +0.125 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.250** | -0.250 | -0.125 | 0.25 → **0.12** | 83 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 22 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 20 (160 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.416` → Adaptive `0.610` → **`PhysMemV2 learned_gated` `0.618`** (`+0.202` vs scripted, `+0.008` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.312` → Adaptive `0.144` → **`PhysMemV2 learned_gated` `0.125`**
- **Total Verified Neural Inference Calls:** `573` (Fallbacks: `25`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.750** (0.12) | 0.875 (0.00) | 0.750 (0.12) | -0.125 | +0.000 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.12) | 0.625 (0.00) | 0.750 (0.00) | -0.125 | -0.250 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.625 (0.00) | 0.500 (0.00) | +0.250 | +0.375 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bin_clearing/probe (lot)` | 8 | **0.812** (0.38) | 0.719 (0.50) | 0.781 (0.25) | +0.094 | +0.031 |
| `fixture_place/probe` | 8 | **0.875** (0.00) | 0.625 (0.00) | 0.625 (0.00) | +0.250 | +0.250 |
| **Mean (6 cells)** | - | **0.802** | 0.745 | 0.734 | **+0.057** | **+0.068** |
