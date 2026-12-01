# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T09:59:55Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-12`, 11,665,651 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 29 / 29 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 35 | **0.928** | 0.880 | `0.1040` | `0.1091` | `0.1072` | `0.156` | **FULL** |
| `bimanual_pcb_rework` | 39 | **0.911** | 0.810 | `0.1175` | `0.1094` | `0.1173` | `0.120` | **FULL** |
| `bin_clearing` | 142 | **0.913** | 0.866 | `0.0596` | `0.0609` | `0.0621` | `0.172` | **FULL** |
| `connector_insert` | 85 | **0.938** | - | `0.0772` | `0.0707` | `0.0698` | `0.204` | **FULL** |
| `deformable_suture_tension` | 34 | **0.957** | 0.942 | `0.1013` | `0.1091` | `0.1090` | `0.232` | **FULL** |
| `door_open` | 69 | **0.723** | 0.896 | `0.1370` | `0.1354` | `0.1333` | `0.263` | **FULL** |
| `drawer_open` | 33 | **0.864** | 0.613 | `0.1553` | `0.1659` | `0.2391` | `0.443` | **FULL** |
| `dual_arm_handoff_fault` | 36 | **0.889** | 0.872 | `0.1066` | `0.1039` | `0.1036` | `0.321` | **FULL** |
| `fixture_place` | 81 | **0.939** | 0.975 | `0.0733` | `0.0652` | `0.0796` | `0.316` | **FULL** |
| `handheld_driver_screw` | 27 | **0.756** | 0.903 | `0.1689` | `0.1771` | `0.1620` | `0.342` | **FULL** |
| `handheld_tweezer_smd` | 37 | **0.837** | 1.000 | `0.1396` | `0.1385` | `0.1435` | `0.321` | **FULL** |
| `hrc_shared_assembly` | 20 | **0.961** | - | `0.0525` | `0.0587` | `0.0534` | `0.179` | **FULL** |
| `kitting_pocket` | 191 | **0.831** | 0.774 | `0.0299` | `0.0292` | `0.0301` | `0.257` | **FULL** |
| `micro_optical_align` | 37 | **1.000** | 1.000 | `0.0269` | `0.0305` | `0.0291` | `0.009` | **FULL** |
| `micro_wire_harness` | 34 | **0.982** | 0.976 | `0.0702` | `0.0793` | `0.0753` | `0.198` | **FULL** |
| `nano_piezo_align` | 35 | **1.000** | 1.000 | `0.0234` | `0.0248` | `0.0245` | `0.010` | **FULL** |
| `pcb_ffc_zif` | 40 | **0.952** | - | `0.0606` | `0.0641` | `0.0629` | `0.111` | **FULL** |
| `peg_insert` | 41 | **0.795** | - | `0.1307` | `0.1239` | `0.1247` | `0.274` | **FULL** |
| `pouch_transfer` | 48 | **0.957** | 0.579 | `0.0210` | `0.0187` | `0.0193` | `0.177` | **FULL** |
| `small_peg_insert` | 26 | **0.807** | 0.680 | `0.1036` | `0.0958` | `0.0906` | `0.342` | **FULL** |
| `smt_micro_solder` | 36 | **0.896** | 0.989 | `0.1201` | `0.1310` | `0.1239` | `0.153` | **FULL** |
| `sub10um_thermal_shock` | 39 | **1.000** | 1.000 | `0.0326` | `0.0406` | `0.0415` | `0.102` | **FULL** |
| `sub2um_piezo_flexure` | 38 | **1.000** | 1.000 | `0.0260` | `0.0396` | `0.0310` | `0.022` | **FULL** |
| `sub5um_wafer_probe_card` | 33 | **0.979** | 1.000 | `0.0529` | `0.0558` | `0.0617` | `0.120` | **FULL** |
| `surgical_tissue_suture` | 40 | **0.838** | 0.674 | `0.1394` | `0.1339` | `0.1399` | `0.146` | **FULL** |
| `tight_insert` | 148 | **0.916** | 0.668 | `0.0747` | `0.0724` | `0.0678` | `0.295` | **FULL** |
| `twist_lock` | 73 | **0.912** | 0.796 | `0.1399` | `0.1312` | `0.1431` | `0.216` | **FULL** |
| `viscous_micro_dispense` | 35 | **0.923** | 1.000 | `0.0933` | `0.0952` | `0.0977` | `0.061` | **FULL** |
| `wafer_die_bond` | 36 | **0.982** | 1.000 | `0.0616` | `0.0753` | `0.0887` | `0.196` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.625** | +0.000 | -0.250 | 0.25 → **0.00** | 19 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.500** | -0.125 | -0.125 | 0.00 → **0.12** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.875** | +0.875 | +0.250 | 0.50 → **0.00** | 17 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.38 → **0.38** | 19 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.50 → **0.25** | 19 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.781** | +0.344 | +0.000 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 36 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.875** | +0.125 | +0.125 | 0.00 → **0.00** | 33 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.750** | +0.125 | +0.125 | 0.00 → **0.12** | 29 |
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
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.500** | +0.500 | -0.125 | 1.00 → **0.00** | 20 |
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
| `viscous_micro_dispense/probe` | 8 | `success` | 0.000 | 0.875 | **0.750** | +0.750 | -0.125 | 1.00 → **0.00** | 18 |
| `sub2um_piezo_flexure/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 38 (304 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.252` → Adaptive `0.696` → **`PhysMemV2 learned_gated` `0.696`** (`+0.444` vs scripted, `+0.000` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.605` → Adaptive `0.118` → **`PhysMemV2 learned_gated` `0.095`**
- **Total Verified Neural Inference Calls:** `882` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.625** (0.00) | 0.625 (0.00) | 0.625 (0.00) | +0.000 | +0.000 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.12) | 0.500 (0.12) | 0.500 (0.00) | +0.000 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.625 (0.12) | 0.625 (0.12) | +0.250 | +0.250 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.625 (0.12) | 0.625 (0.12) | +0.000 | +0.000 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.500 (0.38) | 0.500 (0.38) | +0.000 | +0.000 |
| `bin_clearing/probe (lot)` | 8 | **0.781** (0.38) | 0.812 (0.25) | 0.875 (0.38) | -0.031 | -0.094 |
| `fixture_place/probe` | 8 | **0.875** (0.00) | 0.750 (0.00) | 1.000 (0.00) | +0.125 | -0.125 |
| `smt_micro_solder/probe` | 8 | **0.875** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.125 | +0.125 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.750 (0.12) | 0.750 (0.12) | +0.000 | +0.000 |
| `sub5um_wafer_probe_card/probe` | 8 | **0.875** (0.00) | 1.000 (0.00) | 1.000 (0.00) | -0.125 | -0.125 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.25) | 0.625 (0.25) | 0.500 (0.25) | +0.000 | +0.125 |
| `viscous_micro_dispense/probe` | 8 | **0.750** (0.00) | 1.000 (0.00) | 0.875 (0.00) | -0.250 | -0.125 |
| `sub2um_piezo_flexure/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| **Mean (18 cells)** | - | **0.814** | 0.809 | 0.812 | **+0.005** | **+0.002** |
