# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T01:40:34Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=2)` (3-seed ensemble, schema `physmem-v2-model-9`, 7,826,483 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 22 / 23 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 42 | **0.942** | 0.878 | `0.1093` | `0.1297` | `0.1296` | `0.142` | **FULL** |
| `bin_clearing` | 171 | **0.920** | 0.789 | `0.0619` | `0.0596` | `0.0627` | `0.177` | **FULL** |
| `connector_insert` | 99 | **0.957** | - | `0.0783` | `0.0798` | `0.0809` | `0.180` | **FULL** |
| `door_open` | 89 | **0.719** | 0.931 | `0.1219` | `0.1067` | `0.1074` | `0.239` | S1-guard |
| `drawer_open` | 43 | **0.813** | 0.717 | `0.1869` | `0.1892` | `0.2029` | `0.379` | **FULL** |
| `dual_arm_handoff_fault` | 43 | **0.916** | 0.996 | `0.0913` | `0.0924` | `0.0966` | `0.303` | **FULL** |
| `fixture_place` | 103 | **0.919** | 0.853 | `0.0790` | `0.0680` | `0.0767` | `0.289` | **FULL** |
| `handheld_driver_screw` | 32 | **0.741** | 0.964 | `0.1670` | `0.1728` | `0.1653` | `0.345` | **FULL** |
| `handheld_tweezer_smd` | 43 | **0.836** | 1.000 | `0.1557` | `0.1583` | `0.1528` | `0.325` | **FULL** |
| `hrc_shared_assembly` | 24 | **0.952** | - | `0.0707` | `0.0819` | `0.0692` | `0.148` | **FULL** |
| `kitting_pocket` | 215 | **0.823** | 0.730 | `0.0310` | `0.0305` | `0.0321` | `0.253` | **FULL** |
| `micro_optical_align` | 45 | **1.000** | 1.000 | `0.0647` | `0.0702` | `0.0552` | `0.059` | **FULL** |
| `micro_wire_harness` | 41 | **0.985** | 0.987 | `0.0914` | `0.0862` | `0.0913` | `0.165` | **FULL** |
| `nano_piezo_align` | 42 | **0.775** | 1.000 | `0.0559` | `0.0510` | `0.0461` | `0.197` | **FULL** |
| `pcb_ffc_zif` | 48 | **0.951** | - | `0.0719` | `0.0946` | `0.0810` | `0.143` | **FULL** |
| `peg_insert` | 49 | **0.799** | - | `0.1283` | `0.1241` | `0.1286` | `0.228` | **FULL** |
| `pouch_transfer` | 52 | **0.952** | 0.460 | `0.0340` | `0.0322` | `0.0335` | `0.167` | **FULL** |
| `small_peg_insert` | 31 | **0.854** | 0.500 | `0.0978` | `0.0860` | `0.0950` | `0.347` | **FULL** |
| `smt_micro_solder` | 44 | **0.876** | 0.978 | `0.1332` | `0.1295` | `0.1288` | `0.156` | **FULL** |
| `surgical_tissue_suture` | 48 | **0.846** | 0.674 | `0.1349` | `0.1371` | `0.1325` | `0.147` | **FULL** |
| `tight_insert` | 173 | **0.927** | 0.672 | `0.0723` | `0.0643` | `0.0708` | `0.306` | **FULL** |
| `twist_lock` | 89 | **0.879** | 0.620 | `0.1465` | `0.1367` | `0.1338` | `0.216` | **FULL** |
| `wafer_die_bond` | 44 | **0.994** | 1.000 | `0.0667` | `0.0950` | `0.0938` | `0.176` | **FULL** |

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
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.500** | +0.000 | -0.125 | 0.50 → **0.25** | 20 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.750** | +0.312 | -0.031 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 34 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.00** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.250** | -0.250 | -0.125 | 0.25 → **0.00** | 76 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 22 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `micro_wire_harness/probe` | 8 | `success` | 0.250 | 1.000 | **1.000** | +0.750 | +0.000 | 0.75 → **0.00** | 16 |
| `hrc_shared_assembly/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `micro_optical_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.500** | +0.500 | -0.125 | 1.00 → **0.00** | 20 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.375** | +0.375 | -0.250 | 1.00 → **0.12** | 21 |
| `nano_piezo_align/probe` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | +0.000 | 1.00 → **0.00** | 22 |
| `dual_arm_handoff_fault/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.00** | 21 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.250 | **0.125** | +0.125 | -0.125 | 1.00 → **0.00** | 23 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 30 (240 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.319` → Adaptive `0.640` → **`PhysMemV2 learned_gated` `0.631`** (`+0.312` vs scripted, `-0.009` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.500` → Adaptive `0.100` → **`PhysMemV2 learned_gated` `0.071`**
- **Total Verified Neural Inference Calls:** `748` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 0.875 (0.00) | 0.750 (0.00) | +0.000 | +0.125 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.750 (0.00) | 0.750 (0.00) | -0.125 | -0.125 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.625 (0.00) | 0.625 (0.12) | +0.250 | +0.250 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.375** (0.12) | 0.625 (0.12) | 0.625 (0.12) | -0.250 | -0.250 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.125** (0.00) | 0.125 (0.00) | 0.000 (0.00) | +0.000 | +0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.750** (0.38) | 0.781 (0.38) | 0.781 (0.38) | -0.031 | -0.031 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.000 | +0.000 |
| `smt_micro_solder/probe` | 8 | **0.875** (0.00) | 0.875 (0.00) | 0.750 (0.00) | +0.000 | +0.125 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **0.250** (0.00) | 0.250 (0.00) | 0.250 (0.00) | +0.000 | +0.000 |
| **Mean (12 cells)** | - | **0.708** | 0.721 | 0.690 | **-0.013** | **+0.018** |
