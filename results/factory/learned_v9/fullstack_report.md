# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T03:48:48Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-9`, 11,647,219 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 22 / 23 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 65 | **0.934** | 0.870 | `0.1096` | `0.1239` | `0.1158` | `0.153` | **FULL** |
| `bin_clearing` | 260 | **0.934** | 0.812 | `0.0563` | `0.0563` | `0.0539` | `0.168` | **FULL** |
| `connector_insert` | 149 | **0.943** | - | `0.0774` | `0.0826` | `0.0818` | `0.204` | **FULL** |
| `door_open` | 127 | **0.718** | 0.919 | `0.1225` | `0.1178` | `0.1170` | `0.241` | S1-guard |
| `drawer_open` | 60 | **0.839** | 0.634 | `0.1941` | `0.2017` | `0.2380` | `0.299` | **FULL** |
| `dual_arm_handoff_fault` | 64 | **0.928** | 0.941 | `0.0755` | `0.0793` | `0.0754` | `0.302` | **FULL** |
| `fixture_place` | 147 | **0.948** | 0.931 | `0.0738` | `0.0708` | `0.0707` | `0.202` | **FULL** |
| `handheld_driver_screw` | 46 | **0.772** | 0.938 | `0.1585` | `0.1560` | `0.1540` | `0.371` | **FULL** |
| `handheld_tweezer_smd` | 64 | **0.919** | 0.858 | `0.1483` | `0.1586` | `0.1490` | `0.325` | **FULL** |
| `hrc_shared_assembly` | 36 | **1.000** | - | `0.0539` | `0.0584` | `0.0692` | `0.045` | **FULL** |
| `kitting_pocket` | 318 | **0.776** | 0.790 | `0.0287` | `0.0273` | `0.0268` | `0.252` | **FULL** |
| `micro_optical_align` | 66 | **1.000** | 1.000 | `0.0680` | `0.0735` | `0.0687` | `0.067` | **FULL** |
| `micro_wire_harness` | 62 | **0.991** | 0.988 | `0.0844` | `0.0884` | `0.1116` | `0.166` | **FULL** |
| `nano_piezo_align` | 63 | **0.765** | 1.000 | `0.0726` | `0.0664` | `0.0669` | `0.190` | **FULL** |
| `pcb_ffc_zif` | 72 | **0.906** | 0.636 | `0.0880` | `0.0899` | `0.0900` | `0.121` | **FULL** |
| `peg_insert` | 73 | **0.796** | 0.611 | `0.1287` | `0.1267` | `0.1260` | `0.253` | **FULL** |
| `pouch_transfer` | 74 | **0.945** | 0.640 | `0.0492` | `0.0431` | `0.0433` | `0.181` | **FULL** |
| `small_peg_insert` | 47 | **0.881** | 0.565 | `0.0971` | `0.0957` | `0.0996` | `0.326` | **FULL** |
| `smt_micro_solder` | 66 | **0.910** | 0.985 | `0.1290` | `0.1346` | `0.1231` | `0.150` | **FULL** |
| `surgical_tissue_suture` | 72 | **0.772** | 0.760 | `0.1339` | `0.1395` | `0.1287` | `0.152` | **FULL** |
| `tight_insert` | 268 | **0.925** | 0.832 | `0.0690` | `0.0662` | `0.0702` | `0.296` | **FULL** |
| `twist_lock` | 131 | **0.911** | 0.526 | `0.1454` | `0.1539` | `0.1457` | `0.228` | **FULL** |
| `wafer_die_bond` | 64 | **0.996** | 1.000 | `0.0642` | `0.0753` | `0.0865` | `0.157` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.875** | +0.875 | +0.250 | 0.50 → **0.00** | 17 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.38 → **0.38** | 19 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.50 → **0.25** | 19 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.750** | +0.312 | -0.031 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 34 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.375** | +0.125 | +0.125 | 0.25 → **0.00** | 30 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.375** | -0.125 | +0.000 | 0.25 → **0.00** | 79 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 21 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.750** | +0.750 | -0.125 | 1.00 → **0.00** | 18 |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `micro_wire_harness/probe` | 8 | `success` | 0.250 | 1.000 | **1.000** | +0.750 | +0.000 | 0.75 → **0.00** | 16 |
| `hrc_shared_assembly/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `micro_optical_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.00** | 19 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.12** | 19 |
| `nano_piezo_align/probe` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | +0.000 | 1.00 → **0.00** | 22 |
| `dual_arm_handoff_fault/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.00** | 21 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | +0.000 | 1.00 → **0.00** | 22 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 30 (240 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.319` → Adaptive `0.640` → **`PhysMemV2 learned_gated` `0.647`** (`+0.329` vs scripted, `+0.007` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.500` → Adaptive `0.100` → **`PhysMemV2 learned_gated` `0.075`**
- **Total Verified Neural Inference Calls:** `748` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 0.750 (0.00) | 1.000 (0.00) | +0.125 | -0.125 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.625 (0.00) | 0.625 (0.00) | +0.000 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.625 (0.00) | 0.750 (0.12) | +0.250 | +0.125 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.375 (0.25) | 0.750 (0.12) | +0.250 | -0.125 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.250** (0.00) | 0.250 (0.12) | 0.125 (0.00) | +0.000 | +0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.750** (0.38) | 0.719 (0.38) | 0.781 (0.25) | +0.031 | -0.031 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.625 (0.00) | +0.000 | +0.125 |
| `smt_micro_solder/probe` | 8 | **0.750** (0.00) | 1.000 (0.00) | 0.750 (0.00) | -0.250 | +0.000 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **0.250** (0.00) | 0.250 (0.00) | 0.250 (0.00) | +0.000 | +0.000 |
| **Mean (12 cells)** | - | **0.729** | 0.695 | 0.721 | **+0.034** | **+0.008** |
