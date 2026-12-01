# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-30T22:04:04Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-15`, 11,686,515 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 34 / 35 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 73 | **0.875** | 0.912 | `0.1355` | `0.1272` | `0.1244` | `0.162` | **FULL** |
| `bimanual_membrane_drape` | 71 | **0.893** | 0.920 | `0.1195` | `0.1263` | `0.1193` | `0.365` | **FULL** |
| `bimanual_pcb_rework` | 75 | **0.815** | 0.840 | `0.1184` | `0.1203` | `0.1214` | `0.112` | **FULL** |
| `bin_clearing` | 283 | **0.897** | 0.672 | `0.0640` | `0.0655` | `0.0649` | `0.197` | **FULL** |
| `connector_insert` | 170 | **0.947** | - | `0.0908` | `0.0943` | `0.0959` | `0.223` | **FULL** |
| `deformable_suture_tension` | 75 | **0.899** | 0.923 | `0.1373` | `0.1452` | `0.1364` | `0.180` | **FULL** |
| `door_open` | 144 | **0.601** | 0.906 | `0.1189` | `0.1161` | `0.1164` | `0.260` | S1-guard |
| `drawer_open` | 65 | **0.835** | 0.710 | `0.2222` | `0.2569` | `0.2930` | `0.183` | **FULL** |
| `dual_arm_handoff_fault` | 68 | **0.894** | 0.903 | `0.1212` | `0.1184` | `0.1162` | `0.180` | **FULL** |
| `dual_arm_handover_assembly` | 20 | **0.902** | 1.000 | `0.1014` | `0.1045` | `0.1053` | `0.269` | **FULL** |
| `fixture_place` | 154 | **0.934** | 0.388 | `0.0924` | `0.0876` | `0.0862` | `0.306` | **FULL** |
| `g1_floating_loco_manip` | 30 | **0.753** | 1.000 | `0.0846` | `0.0851` | `0.0865` | `0.304` | **FULL** |
| `handheld_driver_screw` | 50 | **0.825** | 0.914 | `0.1821` | `0.1926` | `0.2037` | `0.397` | **FULL** |
| `handheld_tweezer_smd` | 73 | **0.766** | 0.704 | `0.1607` | `0.1549` | `0.1539` | `0.322` | **FULL** |
| `hrc_shared_assembly` | 40 | **0.891** | 0.974 | `0.1507` | `0.1773` | `0.1795` | `0.112` | **FULL** |
| `kitting_pocket` | 370 | **0.832** | 0.735 | `0.0315` | `0.0316` | `0.0311` | `0.261` | **FULL** |
| `micro_optical_align` | 72 | **0.995** | 0.993 | `0.0717` | `0.0801` | `0.0760` | `0.042` | **FULL** |
| `micro_wire_harness` | 72 | **0.995** | 0.989 | `0.0937` | `0.1130` | `0.0976` | `0.130` | **FULL** |
| `nano_piezo_align` | 69 | **0.986** | 0.997 | `0.0561` | `0.0694` | `0.0716` | `0.081` | **FULL** |
| `pcb_ffc_zif` | 80 | **0.918** | - | `0.1483` | `0.1694` | `0.1730` | `0.162` | **FULL** |
| `peg_insert` | 82 | **0.793** | 0.706 | `0.1169` | `0.1156` | `0.1162` | `0.214` | **FULL** |
| `pouch_transfer` | 73 | **0.960** | 0.608 | `0.0599` | `0.0578` | `0.0558` | `0.153` | **FULL** |
| `small_peg_insert` | 50 | **0.925** | 0.906 | `0.1039` | `0.1059` | `0.1082` | `0.316` | **FULL** |
| `smt_micro_solder` | 70 | **0.866** | 0.981 | `0.1230` | `0.1249` | `0.1400` | `0.167` | **FULL** |
| `sub100nm_quantum_interfero` | 21 | **1.000** | 1.000 | `0.0555` | `0.0642` | `0.0624` | `0.180` | **FULL** |
| `sub10um_thermal_shock` | 73 | **0.998** | 1.000 | `0.0726` | `0.0833` | `0.0817` | `0.131` | **FULL** |
| `sub1um_optical_litho` | 73 | **0.994** | 1.000 | `0.0757` | `0.0873` | `0.0959` | `0.075` | **FULL** |
| `sub250nm_atomic_afm` | 74 | **0.998** | 1.000 | `0.0680` | `0.0800` | `0.0757` | `0.094` | **FULL** |
| `sub2um_piezo_flexure` | 72 | **1.000** | 0.993 | `0.0549` | `0.0575` | `0.0615` | `0.046` | **FULL** |
| `sub5um_wafer_probe_card` | 73 | **0.987** | 0.998 | `0.0677` | `0.0719` | `0.0709` | `0.088` | **FULL** |
| `surgical_tissue_suture` | 80 | **0.826** | 0.605 | `0.1366` | `0.1348` | `0.1394` | `0.183` | **FULL** |
| `tight_insert` | 275 | **0.921** | 0.856 | `0.0823` | `0.0839` | `0.0867` | `0.303` | **FULL** |
| `twist_lock` | 148 | **0.898** | 0.501 | `0.1515` | `0.1536` | `0.1554` | `0.242` | **FULL** |
| `viscous_micro_dispense` | 73 | **0.946** | 1.000 | `0.0963` | `0.0976` | `0.1008` | `0.109` | **FULL** |
| `wafer_die_bond` | 70 | **0.983** | 0.998 | `0.0895` | `0.1069` | `0.0984` | `0.164` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.250** | +0.250 | -0.375 | 0.50 → **0.12** | 22 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.38 → **0.12** | 20 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.125 | **0.125** | -0.375 | +0.000 | 0.50 → **0.50** | 23 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.750** | +0.312 | -0.031 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.625** | -0.125 | -0.125 | 0.00 → **0.12** | 35 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.375** | -0.125 | +0.000 | 0.25 → **0.12** | 81 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 21 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.750** | +0.750 | -0.125 | 1.00 → **0.12** | 18 |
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
| `g1_floating_loco_manip/g1_dex3` | 8 | `success` | 0.000 | 0.125 | **0.125** | +0.125 | +0.000 | 1.00 → **0.00** | 19 |
| `sub250nm_atomic_afm/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_membrane_drape/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.375** | +0.375 | -0.250 | 1.00 → **0.12** | 21 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.500** | +0.500 | -0.250 | 1.00 → **0.12** | 20 |
| `sub100nm_quantum_interfero/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `dual_arm_handover_assembly/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.750** | +0.750 | -0.125 | 1.00 → **0.12** | 18 |
| `dual_arm_handover_assembly/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.625** | +0.625 | -0.125 | 1.00 → **0.00** | 19 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 46 (368 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.208` → Adaptive `0.695` → **`PhysMemV2 learned_gated` `0.669`** (`+0.462` vs scripted, `-0.025` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.674` → Adaptive `0.106` → **`PhysMemV2 learned_gated` `0.101`**
- **Total Verified Neural Inference Calls:** `1038` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 1.000 (0.00) | 0.625 (0.00) | -0.125 | +0.250 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.625 (0.00) | 0.625 (0.00) | +0.000 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.250** (0.12) | 0.375 (0.00) | 0.500 (0.00) | -0.125 | -0.250 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.500 (0.12) | 0.375 (0.12) | +0.125 | +0.250 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.625 (0.12) | 0.625 (0.12) | -0.125 | -0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.750** (0.38) | 0.875 (0.25) | 0.812 (0.25) | -0.125 | -0.062 |
| `fixture_place/probe` | 8 | **0.625** (0.12) | 0.750 (0.00) | 0.750 (0.00) | -0.125 | -0.125 |
| `smt_micro_solder/probe` | 8 | **0.750** (0.12) | 0.750 (0.00) | 0.750 (0.12) | +0.000 | +0.000 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.625 (0.12) | 0.500 (0.12) | +0.125 | +0.250 |
| `sub5um_wafer_probe_card/probe` | 8 | **0.875** (0.00) | 0.875 (0.00) | 0.875 (0.00) | +0.000 | +0.000 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.625 (0.25) | 0.625 (0.25) | -0.125 | -0.125 |
| `viscous_micro_dispense/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub2um_piezo_flexure/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub1um_optical_litho/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `g1_floating_loco_manip/g1_dex3` | 8 | **0.125** (0.00) | 0.000 (0.00) | 0.000 (0.00) | +0.125 | +0.125 |
| `sub250nm_atomic_afm/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.12) | 0.250 (0.25) | 0.250 (0.25) | +0.250 | +0.250 |
| `sub100nm_quantum_interfero/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `dual_arm_handover_assembly/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.00) | 0.625 (0.00) | 0.625 (0.00) | +0.000 | +0.000 |
| **Mean (24 cells)** | - | **0.766** | 0.771 | 0.747 | **-0.005** | **+0.018** |

## 5. Zero-Shot Cross-Morphology Transfer (Unseen Robot Embodiments)

| Cell (Unseen Robot) | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Damage (Scr → Lrn) | Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `drawer_open/tidybot` | 8 | `success` | 0.875 | 0.875 | **0.875** | +0.000 | 0.00 → **0.00** | 12 |
| `drawer_open/z1` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | 0.00 → **0.00** | 27 |
| `sub1um_optical_litho/panda` | 8 | `success` | 0.000 | 0.500 | **0.750** | +0.750 | 1.00 → **0.25** | 18 |
| `sub250nm_atomic_afm/panda` | 8 | `success` | 0.000 | 0.250 | **0.625** | +0.625 | 1.00 → **0.25** | 19 |
| `sub100nm_quantum_interfero/panda` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | 1.00 → **0.25** | 18 |
| `fixture_place/panda` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | 0.12 → **0.00** | 32 |
