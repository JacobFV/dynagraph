# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T15:36:30Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-14`, 11,680,371 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 32 / 33 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 28 | **0.898** | 0.894 | `0.1351` | `0.1270` | `0.1255` | `0.165` | **FULL** |
| `bimanual_membrane_drape` | 27 | **0.846** | 0.908 | `0.1192` | `0.1204` | `0.1194` | `0.431` | **FULL** |
| `bimanual_pcb_rework` | 31 | **0.873** | 0.788 | `0.1276` | `0.1318` | `0.1276` | `0.122` | **FULL** |
| `bin_clearing` | 110 | **0.816** | 0.442 | `0.0664` | `0.0689` | `0.0681` | `0.216` | **FULL** |
| `connector_insert` | 68 | **0.976** | - | `0.0800` | `0.0785` | `0.0762` | `0.222` | **FULL** |
| `deformable_suture_tension` | 29 | **0.935** | 0.900 | `0.1292` | `0.1294` | `0.1279` | `0.197` | **FULL** |
| `door_open` | 54 | **0.578** | 0.863 | `0.1444` | `0.1397` | `0.1392` | `0.275` | S1-guard |
| `drawer_open` | 21 | **0.856** | 0.900 | `0.3068` | `0.2817` | `0.3087` | `0.321` | **FULL** |
| `dual_arm_handoff_fault` | 28 | **0.826** | 0.856 | `0.1364` | `0.1352` | `0.1327` | `0.258` | **FULL** |
| `fixture_place` | 67 | **0.932** | 0.348 | `0.0848` | `0.0765` | `0.0826` | `0.352` | **FULL** |
| `g1_floating_loco_manip` | 14 | **0.923** | 1.000 | `0.0661` | `0.0952` | `0.0682` | `0.200` | **FULL** |
| `handheld_driver_screw` | 21 | **0.824** | 0.944 | `0.1951` | `0.1914` | `0.2016` | `0.411` | **FULL** |
| `handheld_tweezer_smd` | 30 | **0.799** | 1.000 | `0.1383` | `0.1376` | `0.1349` | `0.318` | **FULL** |
| `hrc_shared_assembly` | 16 | **1.000** | - | `0.1448` | `0.1739` | `0.1738` | `0.204` | **FULL** |
| `kitting_pocket` | 149 | **0.821** | 0.885 | `0.0327` | `0.0318` | `0.0318` | `0.260` | **FULL** |
| `micro_optical_align` | 30 | **1.000** | 1.000 | `0.0752` | `0.0813` | `0.0769` | `0.030` | **FULL** |
| `micro_wire_harness` | 27 | **0.955** | 0.973 | `0.1175` | `0.1344` | `0.1160` | `0.220` | **FULL** |
| `nano_piezo_align` | 27 | **1.000** | 1.000 | `0.0645` | `0.0704` | `0.0699` | `0.049` | **FULL** |
| `pcb_ffc_zif` | 32 | **0.956** | - | `0.1634` | `0.1649` | `0.1797` | `0.134` | **FULL** |
| `peg_insert` | 33 | **0.800** | - | `0.1315` | `0.1277` | `0.1345` | `0.243` | **FULL** |
| `pouch_transfer` | 36 | **0.985** | 0.516 | `0.0331` | `0.0315` | `0.0299` | `0.143` | **FULL** |
| `small_peg_insert` | 21 | **0.796** | 1.000 | `0.0908` | `0.0873` | `0.0882` | `0.350` | **FULL** |
| `smt_micro_solder` | 28 | **0.809** | 0.992 | `0.1369` | `0.1337` | `0.1341` | `0.143` | **FULL** |
| `sub10um_thermal_shock` | 31 | **0.996** | 1.000 | `0.0819` | `0.0824` | `0.0735` | `0.139` | **FULL** |
| `sub1um_optical_litho` | 32 | **1.000** | - | `0.0916` | `0.1083` | `0.0979` | `0.065` | **FULL** |
| `sub250nm_atomic_afm` | 30 | **1.000** | 1.000 | `0.0726` | `0.0817` | `0.0811` | `0.093` | **FULL** |
| `sub2um_piezo_flexure` | 30 | **1.000** | 1.000 | `0.0666` | `0.0743` | `0.0594` | `0.051` | **FULL** |
| `sub5um_wafer_probe_card` | 27 | **0.957** | 1.000 | `0.0879` | `0.0903` | `0.0858` | `0.137` | **FULL** |
| `surgical_tissue_suture` | 32 | **0.833** | 0.448 | `0.1350` | `0.1402` | `0.1408` | `0.172` | **FULL** |
| `tight_insert` | 114 | **0.934** | 0.913 | `0.0699` | `0.0687` | `0.0690` | `0.299` | **FULL** |
| `twist_lock` | 58 | **0.862** | 0.561 | `0.1652` | `0.1537` | `0.1584` | `0.266` | **FULL** |
| `viscous_micro_dispense` | 27 | **0.936** | 1.000 | `0.1032` | `0.1002` | `0.0988` | `0.102` | **FULL** |
| `wafer_die_bond` | 28 | **0.985** | 1.000 | `0.0961` | `0.1056` | `0.1102` | `0.198` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.875** | +0.875 | +0.250 | 0.50 → **0.00** | 17 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.38 → **0.12** | 20 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.125 | **0.125** | -0.375 | +0.000 | 0.50 → **0.50** | 23 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.750** | +0.312 | -0.031 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 39 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 34 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 33 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.375** | -0.125 | +0.000 | 0.25 → **0.00** | 81 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 22 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.750** | +0.750 | -0.125 | 1.00 → **0.00** | 18 |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `micro_wire_harness/probe` | 8 | `success` | 0.250 | 1.000 | **1.000** | +0.750 | +0.000 | 0.75 → **0.00** | 16 |
| `hrc_shared_assembly/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `micro_optical_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.00** | 19 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.12** | 19 |
| `nano_piezo_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `dual_arm_handoff_fault/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.50** | 21 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.500 | **0.500** | +0.500 | +0.000 | 1.00 → **0.25** | 20 |
| `sub10um_thermal_shock/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `deformable_suture_tension/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |
| `sub5um_wafer_probe_card/probe` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `bimanual_pcb_rework/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.50** | 21 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.25** | 19 |
| `viscous_micro_dispense/probe` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 16 |
| `sub2um_piezo_flexure/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `sub1um_optical_litho/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `g1_floating_loco_manip/g1_dex3` | 8 | `success` | 0.000 | 0.125 | **0.000** | +0.000 | -0.125 | 1.00 → **0.00** | 21 |
| `sub250nm_atomic_afm/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_membrane_drape/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.375** | +0.375 | -0.250 | 1.00 → **0.12** | 21 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.625** | +0.625 | -0.125 | 1.00 → **0.12** | 19 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 43 (344 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.222` → Adaptive `0.682` → **`PhysMemV2 learned_gated` `0.681`** (`+0.459` vs scripted, `-0.001` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.651` → Adaptive `0.113` → **`PhysMemV2 learned_gated` `0.093`**
- **Total Verified Neural Inference Calls:** `983` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 0.750 (0.12) | 0.625 (0.00) | +0.125 | +0.250 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.750 (0.12) | 0.875 (0.00) | -0.125 | -0.250 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.500 (0.12) | 0.750 (0.00) | +0.375 | +0.125 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.375 (0.25) | 0.125 (0.38) | +0.250 | +0.500 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.625 (0.12) | 0.625 (0.12) | -0.125 | -0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.750** (0.38) | 0.875 (0.25) | 0.812 (0.25) | -0.125 | -0.062 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.875 (0.00) | +0.000 | -0.125 |
| `smt_micro_solder/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.750 (0.12) | +0.000 | +0.000 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.500 (0.12) | 0.500 (0.12) | +0.250 | +0.250 |
| `sub5um_wafer_probe_card/probe` | 8 | **0.875** (0.00) | 0.875 (0.00) | 0.875 (0.00) | +0.000 | +0.000 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.25) | 0.625 (0.25) | 0.625 (0.25) | +0.000 | +0.000 |
| `viscous_micro_dispense/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub2um_piezo_flexure/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub1um_optical_litho/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `g1_floating_loco_manip/g1_dex3` | 8 | **0.000** (0.00) | 0.000 (0.00) | 0.000 (0.00) | +0.000 | +0.000 |
| `sub250nm_atomic_afm/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.250 (0.25) | 0.250 (0.25) | +0.375 | +0.375 |
| **Mean (22 cells)** | - | **0.801** | 0.756 | 0.759 | **+0.045** | **+0.043** |

## 5. Zero-Shot Cross-Morphology Transfer (Unseen Robot Embodiments)

| Cell (Unseen Robot) | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Damage (Scr → Lrn) | Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `drawer_open/tidybot` | 8 | `success` | 0.875 | 0.875 | **0.875** | +0.000 | 0.00 → **0.00** | 12 |
| `drawer_open/z1` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | 0.00 → **0.00** | 26 |
| `sub1um_optical_litho/panda` | 8 | `success` | 0.000 | 0.500 | **0.500** | +0.500 | 1.00 → **0.25** | 20 |
| `sub250nm_atomic_afm/panda` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | 1.00 → **0.25** | 22 |
| `fixture_place/panda` | 8 | `success` | 0.750 | 0.750 | **0.625** | -0.125 | 0.12 → **0.00** | 32 |
