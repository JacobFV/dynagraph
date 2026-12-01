# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-30T20:07:48Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-14`, 11,680,371 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 32 / 33 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 50 | **0.877** | 0.903 | `0.1328` | `0.1296` | `0.1267` | `0.171` | **FULL** |
| `bimanual_membrane_drape` | 49 | **0.922** | 0.864 | `0.1155` | `0.1247` | `0.1209` | `0.374` | **FULL** |
| `bimanual_pcb_rework` | 53 | **0.846** | 0.830 | `0.1230` | `0.1234` | `0.1224` | `0.123` | **FULL** |
| `bin_clearing` | 194 | **0.914** | 0.521 | `0.0644` | `0.0672` | `0.0667` | `0.188` | **FULL** |
| `connector_insert` | 120 | **0.929** | - | `0.0875` | `0.0807` | `0.0866` | `0.215` | **FULL** |
| `deformable_suture_tension` | 52 | **0.891** | 0.911 | `0.1501` | `0.1517` | `0.1440` | `0.170` | **FULL** |
| `door_open` | 106 | **0.484** | 0.909 | `0.1128` | `0.1055` | `0.1091` | `0.264` | S1-guard |
| `drawer_open` | 48 | **0.844** | 0.852 | `0.2265` | `0.2120` | `0.2708` | `0.214` | **FULL** |
| `dual_arm_handoff_fault` | 47 | **0.888** | 0.898 | `0.1263` | `0.1225` | `0.1193` | `0.206` | **FULL** |
| `fixture_place` | 113 | **0.960** | 0.330 | `0.0799` | `0.0686` | `0.0801` | `0.321` | **FULL** |
| `g1_floating_loco_manip` | 20 | **0.722** | 1.000 | `0.0878` | `0.0837` | `0.0880` | `0.304` | **FULL** |
| `handheld_driver_screw` | 36 | **0.784** | 0.916 | `0.1877` | `0.1809` | `0.1873` | `0.391` | **FULL** |
| `handheld_tweezer_smd` | 52 | **0.836** | 0.700 | `0.1659` | `0.1562` | `0.1670` | `0.311` | **FULL** |
| `hrc_shared_assembly` | 28 | **0.802** | 0.963 | `0.1366` | `0.1566` | `0.1589` | `0.120` | **FULL** |
| `kitting_pocket` | 267 | **0.835** | 0.585 | `0.0320` | `0.0320` | `0.0321` | `0.243` | **FULL** |
| `micro_optical_align` | 51 | **0.997** | 1.000 | `0.0773` | `0.0715` | `0.0818` | `0.038` | **FULL** |
| `micro_wire_harness` | 51 | **0.997** | 0.987 | `0.0941` | `0.0982` | `0.0984` | `0.138` | **FULL** |
| `nano_piezo_align` | 48 | **0.978** | 0.997 | `0.0702` | `0.0699` | `0.0773` | `0.094` | **FULL** |
| `pcb_ffc_zif` | 56 | **0.946** | - | `0.1499` | `0.1674` | `0.1569` | `0.138` | **FULL** |
| `peg_insert` | 58 | **0.738** | 0.789 | `0.1206` | `0.1142` | `0.1145` | `0.228` | **FULL** |
| `pouch_transfer` | 52 | **0.932** | 0.641 | `0.0566` | `0.0452` | `0.0473` | `0.154` | **FULL** |
| `small_peg_insert` | 36 | **0.900** | 0.971 | `0.0886` | `0.0939` | `0.0900` | `0.305` | **FULL** |
| `smt_micro_solder` | 48 | **0.833** | 0.979 | `0.1248` | `0.1278` | `0.1319` | `0.178` | **FULL** |
| `sub10um_thermal_shock` | 52 | **0.992** | 1.000 | `0.0869` | `0.0833` | `0.0888` | `0.150` | **FULL** |
| `sub1um_optical_litho` | 53 | **0.987** | 1.000 | `0.0822` | `0.0889` | `0.0935` | `0.073` | **FULL** |
| `sub250nm_atomic_afm` | 54 | **0.999** | 1.000 | `0.0707` | `0.0716` | `0.0806` | `0.100` | **FULL** |
| `sub2um_piezo_flexure` | 52 | **1.000** | 1.000 | `0.0610` | `0.0552` | `0.0656` | `0.049` | **FULL** |
| `sub5um_wafer_probe_card` | 49 | **0.983** | 0.997 | `0.0755` | `0.0713` | `0.0843` | `0.101` | **FULL** |
| `surgical_tissue_suture` | 56 | **0.800** | 0.522 | `0.1329` | `0.1293` | `0.1317` | `0.188` | **FULL** |
| `tight_insert` | 181 | **0.937** | 0.862 | `0.0849` | `0.0890` | `0.0875` | `0.282` | **FULL** |
| `twist_lock` | 106 | **0.851** | 0.418 | `0.1444` | `0.1479` | `0.1371` | `0.274` | **FULL** |
| `viscous_micro_dispense` | 49 | **0.937** | 1.000 | `0.1025` | `0.0997` | `0.1067` | `0.117` | **FULL** |
| `wafer_die_bond` | 50 | **0.967** | 1.000 | `0.1015` | `0.1045` | `0.1065` | `0.174` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.500** | +0.500 | -0.125 | 0.50 → **0.12** | 20 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.38 → **0.12** | 20 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.125 | **0.125** | -0.375 | +0.000 | 0.50 → **0.50** | 23 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.781** | +0.344 | +0.000 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 34 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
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
| `g1_floating_loco_manip/g1_dex3` | 8 | `success` | 0.000 | 0.125 | **0.000** | +0.000 | -0.125 | 1.00 → **0.00** | 23 |
| `sub250nm_atomic_afm/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_membrane_drape/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.500** | +0.500 | -0.125 | 1.00 → **0.25** | 20 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.12** | 18 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 43 (344 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.222` → Adaptive `0.682` → **`PhysMemV2 learned_gated` `0.679`** (`+0.457` vs scripted, `-0.003` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.651` → Adaptive `0.113` → **`PhysMemV2 learned_gated` `0.099`**
- **Total Verified Neural Inference Calls:** `983` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 0.750 (0.00) | 0.750 (0.00) | +0.125 | +0.125 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.750 (0.00) | 0.625 (0.00) | -0.125 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.12) | 0.625 (0.00) | 0.500 (0.00) | -0.125 | +0.000 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.375 (0.25) | 0.125 (0.38) | +0.250 | +0.500 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.500 (0.25) | 0.625 (0.12) | +0.000 | -0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.781** (0.38) | 0.812 (0.38) | 0.812 (0.25) | -0.031 | -0.031 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 1.000 (0.00) | 0.750 (0.00) | -0.250 | +0.000 |
| `smt_micro_solder/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.000 | +0.000 |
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
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.12) | 0.250 (0.25) | 0.250 (0.25) | +0.500 | +0.500 |
| **Mean (22 cells)** | - | **0.791** | 0.764 | 0.736 | **+0.027** | **+0.055** |

## 5. Zero-Shot Cross-Morphology Transfer (Unseen Robot Embodiments)

| Cell (Unseen Robot) | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Damage (Scr → Lrn) | Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `drawer_open/tidybot` | 8 | `success` | 0.875 | 0.875 | **0.875** | +0.000 | 0.00 → **0.00** | 12 |
| `drawer_open/z1` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | 0.00 → **0.00** | 26 |
| `sub1um_optical_litho/panda` | 8 | `success` | 0.000 | 0.500 | **0.750** | +0.750 | 1.00 → **0.25** | 18 |
| `sub250nm_atomic_afm/panda` | 8 | `success` | 0.000 | 0.250 | **0.625** | +0.625 | 1.00 → **0.25** | 19 |
| `fixture_place/panda` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | 0.12 → **0.00** | 32 |
