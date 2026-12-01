# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T07:37:04Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-11`, 11,659,507 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 25 / 27 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 35 | **0.932** | 0.880 | `0.1084` | `0.1147` | `0.1098` | `0.155` | **FULL** |
| `bimanual_pcb_rework` | 39 | **0.980** | 0.779 | `0.1163` | `0.1222` | `0.1200` | `0.120` | **FULL** |
| `bin_clearing` | 142 | **0.937** | 0.886 | `0.0580` | `0.0604` | `0.0627` | `0.151` | **FULL** |
| `connector_insert` | 85 | **0.954** | - | `0.0696` | `0.0729` | `0.0723` | `0.210` | **FULL** |
| `deformable_suture_tension` | 34 | **0.942** | 0.936 | `0.1031` | `0.1110` | `0.1081` | `0.226` | **FULL** |
| `door_open` | 69 | **0.677** | 0.896 | `0.1431` | `0.1315` | `0.1299` | `0.256` | S1-guard |
| `drawer_open` | 33 | **0.831** | 0.532 | `0.1609` | `0.1840` | `0.2438` | `0.447` | **FULL** |
| `dual_arm_handoff_fault` | 36 | **0.869** | 1.000 | `0.0696` | `0.0691` | `0.0701` | `0.283` | **FULL** |
| `fixture_place` | 81 | **0.948** | 0.988 | `0.0726` | `0.0736` | `0.0812` | `0.292` | **FULL** |
| `handheld_driver_screw` | 27 | **0.767** | 0.903 | `0.1660` | `0.1666` | `0.1658` | `0.347` | **FULL** |
| `handheld_tweezer_smd` | 37 | **0.845** | 1.000 | `0.1389` | `0.1385` | `0.1483` | `0.323` | **FULL** |
| `hrc_shared_assembly` | 20 | **0.961** | - | `0.0561` | `0.0575` | `0.0716` | `0.192` | **FULL** |
| `kitting_pocket` | 191 | **0.845** | 0.853 | `0.0294` | `0.0295` | `0.0292` | `0.258` | **FULL** |
| `micro_optical_align` | 37 | **1.000** | 1.000 | `0.0277` | `0.0267` | `0.0379` | `0.021` | **FULL** |
| `micro_wire_harness` | 34 | **0.982** | 0.964 | `0.0889` | `0.0730` | `0.0793` | `0.199` | **FULL** |
| `nano_piezo_align` | 35 | **0.682** | 1.000 | `0.0591` | `0.0615` | `0.0583` | `0.214` | S1-guard |
| `pcb_ffc_zif` | 40 | **0.947** | - | `0.0572` | `0.0582` | `0.0626` | `0.110` | **FULL** |
| `peg_insert` | 41 | **0.792** | - | `0.1319` | `0.1452` | `0.1284` | `0.276` | **FULL** |
| `pouch_transfer` | 48 | **0.957** | 0.520 | `0.0215` | `0.0190` | `0.0214` | `0.167` | **FULL** |
| `small_peg_insert` | 26 | **0.852** | 0.720 | `0.1027` | `0.0934` | `0.1038` | `0.359` | **FULL** |
| `smt_micro_solder` | 36 | **0.888** | 0.989 | `0.1170` | `0.1134` | `0.1213` | `0.160` | **FULL** |
| `sub10um_thermal_shock` | 39 | **1.000** | 1.000 | `0.0392` | `0.0363` | `0.0541` | `0.099` | **FULL** |
| `sub5um_wafer_probe_card` | 33 | **0.996** | 1.000 | `0.0563` | `0.0547` | `0.0630` | `0.128` | **FULL** |
| `surgical_tissue_suture` | 40 | **0.826** | 0.697 | `0.1330` | `0.1312` | `0.1395` | `0.151` | **FULL** |
| `tight_insert` | 148 | **0.922** | 0.775 | `0.0758` | `0.0645` | `0.0675` | `0.304` | **FULL** |
| `twist_lock` | 73 | **0.924** | 0.782 | `0.1474` | `0.1530` | `0.1516` | `0.207` | **FULL** |
| `wafer_die_bond` | 36 | **0.991** | 1.000 | `0.0753` | `0.0809` | `0.0880` | `0.209` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.00** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.00** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.750** | +0.750 | +0.125 | 0.50 → **0.12** | 18 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.12** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.38 → **0.38** | 19 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.500** | +0.000 | -0.125 | 0.50 → **0.25** | 20 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.781** | +0.344 | +0.000 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 40 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 35 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.125** | -0.125 | -0.125 | 0.25 → **0.00** | 34 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.125** | -0.375 | -0.250 | 0.25 → **0.00** | 85 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 21 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `micro_wire_harness/probe` | 8 | `success` | 0.250 | 1.000 | **1.000** | +0.750 | +0.000 | 0.75 → **0.00** | 16 |
| `hrc_shared_assembly/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `micro_optical_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.00** | 19 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.12** | 19 |
| `nano_piezo_align/probe` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | +0.000 | 1.00 → **0.00** | 22 |
| `dual_arm_handoff_fault/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.00** | 21 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | +0.000 | 1.00 → **0.00** | 22 |
| `sub10um_thermal_shock/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `deformable_suture_tension/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |
| `sub5um_wafer_probe_card/probe` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `bimanual_pcb_rework/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.50** | 21 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.25** | 19 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 36 (288 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.266` → Adaptive `0.655` → **`PhysMemV2 learned_gated` `0.644`** (`+0.379` vs scripted, `-0.010` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.583` → Adaptive `0.104` → **`PhysMemV2 learned_gated` `0.083`**
- **Total Verified Neural Inference Calls:** `872` (Fallbacks: `4`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.00) | 0.750 (0.12) | 0.875 (0.00) | +0.125 | +0.000 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.00) | 0.750 (0.00) | 0.625 (0.00) | -0.125 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.12) | 0.625 (0.00) | 0.625 (0.12) | +0.125 | +0.125 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.12) | 1.000 (0.00) | 1.000 (0.00) | -0.125 | -0.125 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.750 (0.12) | 0.750 (0.12) | -0.125 | -0.125 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.250** (0.00) | 0.000 (0.00) | 0.000 (0.00) | +0.250 | +0.250 |
| `bin_clearing/probe (lot)` | 8 | **0.781** (0.38) | 0.781 (0.25) | 0.781 (0.50) | +0.000 | +0.000 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.875 (0.00) | 0.875 (0.00) | -0.125 | -0.125 |
| `smt_micro_solder/probe` | 8 | **0.875** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.125 | +0.125 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **0.250** (0.00) | 0.250 (0.00) | 0.250 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.125 (0.50) | 0.125 (0.50) | +0.625 | +0.625 |
| `sub5um_wafer_probe_card/probe` | 8 | **0.875** (0.00) | 0.875 (0.00) | 0.875 (0.00) | +0.000 | +0.000 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.25) | 0.625 (0.25) | 0.500 (0.25) | +0.000 | +0.125 |
| **Mean (16 cells)** | - | **0.744** | 0.697 | 0.689 | **+0.047** | **+0.055** |
