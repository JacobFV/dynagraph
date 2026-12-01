# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-30T22:43:23Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=4)` (3-seed ensemble, schema `physmem-v2-model-15`, 28,128,051 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 34 / 35 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 73 | **0.865** | 0.915 | `0.1308` | `0.1267` | `0.1291` | `0.162` | **FULL** |
| `bimanual_membrane_drape` | 71 | **0.883** | 0.924 | `0.1170` | `0.1257` | `0.1216` | `0.365` | **FULL** |
| `bimanual_pcb_rework` | 75 | **0.871** | 0.838 | `0.1189` | `0.1150` | `0.1150` | `0.110` | **FULL** |
| `bin_clearing` | 283 | **0.924** | 0.546 | `0.0617` | `0.0640` | `0.0632` | `0.179` | **FULL** |
| `connector_insert` | 170 | **0.941** | - | `0.0899` | `0.0867` | `0.0919` | `0.216` | **FULL** |
| `deformable_suture_tension` | 75 | **0.882** | 0.915 | `0.1340` | `0.1393` | `0.1384` | `0.180` | **FULL** |
| `door_open` | 144 | **0.604** | 0.925 | `0.1170` | `0.1113` | `0.1190` | `0.258` | S1-guard |
| `drawer_open` | 65 | **0.761** | 0.673 | `0.2450` | `0.2403` | `0.2812` | `0.189` | **FULL** |
| `dual_arm_handoff_fault` | 68 | **0.911** | 0.905 | `0.1227` | `0.1178` | `0.1182` | `0.177` | **FULL** |
| `dual_arm_handover_assembly` | 20 | **0.941** | 1.000 | `0.1010` | `0.1118` | `0.1050` | `0.268` | **FULL** |
| `fixture_place` | 154 | **0.952** | 0.372 | `0.0892` | `0.0784` | `0.0977` | `0.300` | **FULL** |
| `g1_floating_loco_manip` | 30 | **0.728** | 1.000 | `0.0880` | `0.0881` | `0.0869` | `0.311` | **FULL** |
| `handheld_driver_screw` | 50 | **0.828** | 0.884 | `0.1890` | `0.1894` | `0.2149` | `0.395` | **FULL** |
| `handheld_tweezer_smd` | 73 | **0.773** | 0.704 | `0.1570` | `0.1576` | `0.1553` | `0.319` | **FULL** |
| `hrc_shared_assembly` | 40 | **0.817** | 0.974 | `0.1320` | `0.1498` | `0.1848` | `0.109` | **FULL** |
| `kitting_pocket` | 370 | **0.836** | 0.759 | `0.0318` | `0.0326` | `0.0323` | `0.257` | **FULL** |
| `micro_optical_align` | 72 | **0.994** | 0.998 | `0.0765` | `0.0731` | `0.0894` | `0.045` | **FULL** |
| `micro_wire_harness` | 72 | **0.995** | 0.989 | `0.1066` | `0.1063` | `0.1121` | `0.131` | **FULL** |
| `nano_piezo_align` | 69 | **0.986** | 0.999 | `0.0633` | `0.0656` | `0.0670` | `0.083` | **FULL** |
| `pcb_ffc_zif` | 80 | **0.930** | - | `0.1612` | `0.1890` | `0.1834` | `0.158` | **FULL** |
| `peg_insert` | 82 | **0.847** | 0.700 | `0.1134` | `0.1151` | `0.1154` | `0.213` | **FULL** |
| `pouch_transfer` | 73 | **0.944** | 0.663 | `0.0605` | `0.0569` | `0.0581` | `0.155` | **FULL** |
| `small_peg_insert` | 50 | **0.922** | 0.906 | `0.1062` | `0.1042` | `0.1015` | `0.316` | **FULL** |
| `smt_micro_solder` | 70 | **0.884** | 0.977 | `0.1216` | `0.1211` | `0.1219` | `0.169` | **FULL** |
| `sub100nm_quantum_interfero` | 21 | **1.000** | 1.000 | `0.0564` | `0.0632` | `0.0642` | `0.166` | **FULL** |
| `sub10um_thermal_shock` | 73 | **0.998** | 1.000 | `0.0785` | `0.0812` | `0.0843` | `0.133` | **FULL** |
| `sub1um_optical_litho` | 73 | **0.986** | 1.000 | `0.0835` | `0.0911` | `0.0889` | `0.075` | **FULL** |
| `sub250nm_atomic_afm` | 74 | **0.987** | 1.000 | `0.0694` | `0.0730` | `0.0778` | `0.099` | **FULL** |
| `sub2um_piezo_flexure` | 72 | **1.000** | 0.993 | `0.0592` | `0.0514` | `0.0548` | `0.033` | **FULL** |
| `sub5um_wafer_probe_card` | 73 | **0.995** | 0.994 | `0.0711` | `0.0648` | `0.0641` | `0.086` | **FULL** |
| `surgical_tissue_suture` | 80 | **0.808** | 0.573 | `0.1407` | `0.1342` | `0.1361` | `0.184` | **FULL** |
| `tight_insert` | 275 | **0.933** | 0.870 | `0.0809` | `0.0819` | `0.0834` | `0.296` | **FULL** |
| `twist_lock` | 148 | **0.810** | 0.497 | `0.1577` | `0.1602` | `0.1554` | `0.267` | **FULL** |
| `viscous_micro_dispense` | 73 | **0.948** | 1.000 | `0.0966` | `0.0966` | `0.0977` | `0.102` | **FULL** |
| `wafer_die_bond` | 70 | **0.986** | 0.998 | `0.1009` | `0.0977` | `0.1029` | `0.163` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.375** | +0.125 | -0.125 | 0.25 → **0.00** | 21 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.250** | +0.250 | -0.375 | 0.50 → **0.12** | 22 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.38 → **0.12** | 20 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.125 | **0.125** | -0.375 | +0.000 | 0.50 → **0.50** | 23 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.781** | +0.344 | +0.000 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 35 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.375** | -0.125 | +0.000 | 0.25 → **0.00** | 81 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 21 |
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
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.500** | +0.500 | -0.125 | 1.00 → **0.25** | 20 |
| `viscous_micro_dispense/probe` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 16 |
| `sub2um_piezo_flexure/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `sub1um_optical_litho/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `g1_floating_loco_manip/g1_dex3` | 8 | `success` | 0.000 | 0.125 | **0.000** | +0.000 | -0.125 | 1.00 → **0.00** | 23 |
| `sub250nm_atomic_afm/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_membrane_drape/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.25** | 19 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.12** | 18 |
| `sub100nm_quantum_interfero/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `dual_arm_handover_assembly/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `dual_arm_handover_assembly/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 46 (368 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.208` → Adaptive `0.695` → **`PhysMemV2 learned_gated` `0.684`** (`+0.476` vs scripted, `-0.011` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.674` → Adaptive `0.106` → **`PhysMemV2 learned_gated` `0.092`**
- **Total Verified Neural Inference Calls:** `1037` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 0.750 (0.00) | 0.750 (0.00) | +0.125 | +0.125 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.625 (0.00) | 0.625 (0.00) | +0.000 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.250** (0.12) | 0.500 (0.00) | 0.500 (0.00) | -0.250 | -0.250 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.375 (0.25) | 0.375 (0.25) | +0.250 | +0.250 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.625 (0.12) | 0.625 (0.12) | -0.125 | -0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.781** (0.38) | 0.781 (0.25) | 0.781 (0.38) | +0.000 | +0.000 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.625 (0.00) | +0.000 | +0.125 |
| `smt_micro_solder/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.000 | +0.000 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.625 (0.12) | 0.750 (0.00) | +0.125 | +0.000 |
| `sub5um_wafer_probe_card/probe` | 8 | **0.875** (0.00) | 0.875 (0.00) | 0.875 (0.00) | +0.000 | +0.000 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.625 (0.25) | 0.625 (0.25) | -0.125 | -0.125 |
| `viscous_micro_dispense/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub2um_piezo_flexure/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub1um_optical_litho/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `g1_floating_loco_manip/g1_dex3` | 8 | **0.000** (0.00) | 0.000 (0.00) | 0.000 (0.00) | +0.000 | +0.000 |
| `sub250nm_atomic_afm/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.12) | 0.250 (0.25) | 0.250 (0.25) | +0.500 | +0.500 |
| `sub100nm_quantum_interfero/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `dual_arm_handover_assembly/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.625 (0.00) | 0.625 (0.00) | +0.125 | +0.125 |
| **Mean (24 cells)** | - | **0.783** | 0.757 | 0.757 | **+0.026** | **+0.026** |

## 5. Zero-Shot Cross-Morphology Transfer (Unseen Robot Embodiments)

| Cell (Unseen Robot) | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Damage (Scr → Lrn) | Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `drawer_open/tidybot` | 8 | `success` | 0.875 | 0.875 | **0.875** | +0.000 | 0.00 → **0.00** | 12 |
| `drawer_open/z1` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | 0.00 → **0.00** | 26 |
| `sub1um_optical_litho/panda` | 8 | `success` | 0.000 | 0.500 | **0.750** | +0.750 | 1.00 → **0.25** | 18 |
| `sub250nm_atomic_afm/panda` | 8 | `success` | 0.000 | 0.250 | **0.625** | +0.625 | 1.00 → **0.25** | 19 |
| `sub100nm_quantum_interfero/panda` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | 1.00 → **0.25** | 18 |
| `fixture_place/panda` | 8 | `success` | 0.750 | 0.750 | **0.625** | -0.125 | 0.12 → **0.00** | 32 |
