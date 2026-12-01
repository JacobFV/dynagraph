# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T05:50:46Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-10`, 11,653,363 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 25 / 25 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 42 | **0.947** | 0.887 | `0.1032` | `0.1226` | `0.1110` | `0.141` | **FULL** |
| `bin_clearing` | 171 | **0.925** | 0.827 | `0.0622` | `0.0620` | `0.0607` | `0.170` | **FULL** |
| `connector_insert` | 99 | **0.951** | - | `0.0758` | `0.0766` | `0.0852` | `0.188` | **FULL** |
| `deformable_suture_tension` | 41 | **0.952** | 0.909 | `0.1080` | `0.1194` | `0.1155` | `0.205` | **FULL** |
| `door_open` | 89 | **0.727** | 0.930 | `0.1169` | `0.1057` | `0.1081` | `0.241` | **FULL** |
| `drawer_open` | 43 | **0.835** | 0.708 | `0.1972` | `0.1907` | `0.2176` | `0.399` | **FULL** |
| `dual_arm_handoff_fault` | 43 | **0.937** | 1.000 | `0.0877` | `0.0890` | `0.0898` | `0.313` | **FULL** |
| `fixture_place` | 103 | **0.925** | 0.676 | `0.0782` | `0.0685` | `0.0691` | `0.320` | **FULL** |
| `handheld_driver_screw` | 32 | **0.765** | 0.973 | `0.1728` | `0.1650` | `0.1697` | `0.348` | **FULL** |
| `handheld_tweezer_smd` | 43 | **0.847** | 1.000 | `0.1587` | `0.1621` | `0.1586` | `0.330` | **FULL** |
| `hrc_shared_assembly` | 24 | **0.984** | - | `0.0697` | `0.0848` | `0.0860` | `0.180` | **FULL** |
| `kitting_pocket` | 215 | **0.781** | 0.729 | `0.0319` | `0.0292` | `0.0307` | `0.245` | **FULL** |
| `micro_optical_align` | 45 | **1.000** | 1.000 | `0.0525` | `0.0418` | `0.0539` | `0.029` | **FULL** |
| `micro_wire_harness` | 41 | **0.988** | 0.983 | `0.0888` | `0.0838` | `0.0879` | `0.174` | **FULL** |
| `nano_piezo_align` | 42 | **0.738** | 1.000 | `0.0622` | `0.0474` | `0.0451` | `0.205` | **FULL** |
| `pcb_ffc_zif` | 48 | **0.942** | - | `0.0867` | `0.0937` | `0.0947` | `0.143` | **FULL** |
| `peg_insert` | 49 | **0.838** | - | `0.1258` | `0.1370` | `0.1230` | `0.239` | **FULL** |
| `pouch_transfer` | 52 | **0.946** | 0.536 | `0.0346` | `0.0330` | `0.0328` | `0.172` | **FULL** |
| `small_peg_insert` | 31 | **0.877** | 0.533 | `0.0937` | `0.0866` | `0.0911` | `0.338` | **FULL** |
| `smt_micro_solder` | 44 | **0.886** | 0.983 | `0.1368` | `0.1495` | `0.1361` | `0.155` | **FULL** |
| `sub10um_thermal_shock` | 46 | **1.000** | 1.000 | `0.0643` | `0.0648` | `0.0694` | `0.115` | **FULL** |
| `surgical_tissue_suture` | 48 | **0.846** | 0.651 | `0.1424` | `0.1344` | `0.1329` | `0.148` | **FULL** |
| `tight_insert` | 173 | **0.937** | 0.766 | `0.0688` | `0.0661` | `0.0704` | `0.293` | **FULL** |
| `twist_lock` | 89 | **0.904** | 0.601 | `0.1378` | `0.1326` | `0.1370` | `0.217` | **FULL** |
| `wafer_die_bond` | 44 | **0.991** | 1.000 | `0.0670` | `0.0862` | `0.0891` | `0.187` | **FULL** |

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
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.719** | +0.281 | -0.062 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 32 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.500** | -0.125 | -0.125 | 0.00 → **0.12** | 34 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.250** | -0.250 | -0.125 | 0.25 → **0.00** | 81 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 22 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `micro_wire_harness/probe` | 8 | `success` | 0.250 | 1.000 | **1.000** | +0.750 | +0.000 | 0.75 → **0.00** | 16 |
| `hrc_shared_assembly/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `micro_optical_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.00** | 19 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.12** | 19 |
| `nano_piezo_align/probe` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | +0.000 | 1.00 → **0.00** | 22 |
| `dual_arm_handoff_fault/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.00** | 21 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.250 | **0.125** | +0.125 | -0.125 | 1.00 → **0.00** | 23 |
| `sub10um_thermal_shock/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `deformable_suture_tension/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 33 (264 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.290` → Adaptive `0.657` → **`PhysMemV2 learned_gated` `0.659`** (`+0.370` vs scripted, `+0.002` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.545` → Adaptive `0.091` → **`PhysMemV2 learned_gated` `0.068`**
- **Total Verified Neural Inference Calls:** `801` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 0.750 (0.00) | 0.875 (0.00) | +0.125 | +0.000 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.500 (0.00) | 0.750 (0.00) | +0.125 | -0.125 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.500 (0.12) | 0.750 (0.12) | +0.375 | +0.125 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.750 (0.12) | 0.500 (0.12) | -0.125 | +0.125 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.125** (0.00) | 0.000 (0.00) | 0.000 (0.00) | +0.125 | +0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.719** (0.38) | 0.719 (0.38) | 0.750 (0.38) | +0.000 | -0.031 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.000 | +0.000 |
| `smt_micro_solder/probe` | 8 | **0.875** (0.00) | 0.750 (0.12) | 0.750 (0.00) | +0.125 | +0.125 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **0.250** (0.00) | 0.250 (0.00) | 0.250 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.875 (0.00) | 0.875 (0.00) | -0.125 | -0.125 |
| **Mean (14 cells)** | - | **0.748** | 0.703 | 0.732 | **+0.045** | **+0.016** |
