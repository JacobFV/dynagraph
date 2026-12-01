# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-30T20:45:32Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=4)` (3-seed ensemble, schema `physmem-v2-model-14`, 28,119,603 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 31 / 33 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 50 | **0.886** | 0.891 | `0.1320` | `0.1300` | `0.1292` | `0.171` | **FULL** |
| `bimanual_membrane_drape` | 49 | **0.919** | 0.713 | `0.1178` | `0.1224` | `0.1171` | `0.361` | **FULL** |
| `bimanual_pcb_rework` | 53 | **0.866** | 0.815 | `0.1199` | `0.1235` | `0.1222` | `0.122` | **FULL** |
| `bin_clearing` | 194 | **0.882** | 0.512 | `0.0653` | `0.0675` | `0.0648` | `0.190` | **FULL** |
| `connector_insert` | 120 | **0.933** | - | `0.0858` | `0.0785` | `0.0864` | `0.216` | **FULL** |
| `deformable_suture_tension` | 52 | **0.896** | 0.927 | `0.1525` | `0.1664` | `0.1526` | `0.172` | **FULL** |
| `door_open` | 106 | **0.589** | 0.925 | `0.1108` | `0.1106` | `0.1021` | `0.272` | S1-guard |
| `drawer_open` | 48 | **0.821** | 0.545 | `0.2277` | `0.2370` | `0.2757` | `0.214` | **FULL** |
| `dual_arm_handoff_fault` | 47 | **0.888** | 0.900 | `0.1174` | `0.1220` | `0.1213` | `0.205` | **FULL** |
| `fixture_place` | 113 | **0.955** | 0.339 | `0.0774` | `0.0651` | `0.0831` | `0.338` | **FULL** |
| `g1_floating_loco_manip` | 20 | **0.694** | 1.000 | `0.0895` | `0.0862` | `0.0955` | `0.304` | S1-guard |
| `handheld_driver_screw` | 36 | **0.834** | 0.923 | `0.1797` | `0.1855` | `0.2036` | `0.383` | **FULL** |
| `handheld_tweezer_smd` | 52 | **0.826** | 0.700 | `0.1673` | `0.1673` | `0.1672` | `0.311` | **FULL** |
| `hrc_shared_assembly` | 28 | **0.802** | 0.963 | `0.1448` | `0.1452` | `0.1667` | `0.128` | **FULL** |
| `kitting_pocket` | 267 | **0.817** | 0.630 | `0.0327` | `0.0316` | `0.0317` | `0.252` | **FULL** |
| `micro_optical_align` | 51 | **0.998** | 1.000 | `0.0686` | `0.0698` | `0.0857` | `0.040` | **FULL** |
| `micro_wire_harness` | 51 | **0.997** | 0.987 | `0.0885` | `0.1032` | `0.0943` | `0.130` | **FULL** |
| `nano_piezo_align` | 48 | **0.982** | 0.997 | `0.0643` | `0.0675` | `0.0728` | `0.094` | **FULL** |
| `pcb_ffc_zif` | 56 | **0.965** | - | `0.1576` | `0.1624` | `0.1569` | `0.135` | **FULL** |
| `peg_insert` | 58 | **0.758** | 0.228 | `0.1212` | `0.1146` | `0.1148` | `0.230` | **FULL** |
| `pouch_transfer` | 52 | **0.957** | 0.511 | `0.0504` | `0.0504` | `0.0494` | `0.142` | **FULL** |
| `small_peg_insert` | 36 | **0.917** | 0.985 | `0.0866` | `0.0890` | `0.0871` | `0.303` | **FULL** |
| `smt_micro_solder` | 48 | **0.838** | 0.974 | `0.1217` | `0.1225` | `0.1187` | `0.179` | **FULL** |
| `sub10um_thermal_shock` | 52 | **0.997** | 1.000 | `0.0828` | `0.0830` | `0.0830` | `0.150` | **FULL** |
| `sub1um_optical_litho` | 53 | **0.981** | 1.000 | `0.0823` | `0.0869` | `0.0884` | `0.075` | **FULL** |
| `sub250nm_atomic_afm` | 54 | **0.988** | 1.000 | `0.0696` | `0.0677` | `0.0777` | `0.101` | **FULL** |
| `sub2um_piezo_flexure` | 52 | **1.000** | 1.000 | `0.0599` | `0.0585` | `0.0512` | `0.043` | **FULL** |
| `sub5um_wafer_probe_card` | 49 | **0.997** | 0.997 | `0.0717` | `0.0704` | `0.0700` | `0.100` | **FULL** |
| `surgical_tissue_suture` | 56 | **0.857** | 0.598 | `0.1294` | `0.1316` | `0.1345` | `0.184` | **FULL** |
| `tight_insert` | 181 | **0.942** | 0.703 | `0.0816` | `0.0868` | `0.0884` | `0.284` | **FULL** |
| `twist_lock` | 106 | **0.796** | 0.404 | `0.1483` | `0.1439` | `0.1426` | `0.290` | **FULL** |
| `viscous_micro_dispense` | 49 | **0.943** | 1.000 | `0.0982` | `0.1037` | `0.1004` | `0.109` | **FULL** |
| `wafer_die_bond` | 50 | **0.980** | 1.000 | `0.1022` | `0.1068` | `0.1082` | `0.180` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.000 | **0.000** | +0.000 | +0.000 | 0.12 → **0.38** | 24 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.000 | **0.000** | +0.000 | +0.000 | 0.50 → **0.25** | 24 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.250** | +0.000 | -0.250 | 0.25 → **0.00** | 22 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.375 | **0.125** | +0.125 | -0.250 | 0.25 → **0.25** | 23 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.750** | +0.750 | -0.125 | 0.88 → **0.00** | 12 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 8 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.50 → **0.62** | 22 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.250 | 0.375 | **0.375** | +0.125 | +0.000 | 0.25 → **0.50** | 21 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.781** | +0.344 | +0.000 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 34 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.500** | +0.125 | +0.125 | 0.12 → **0.00** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.12** | 26 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.250** | -0.250 | -0.125 | 0.25 → **0.25** | 90 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 22 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.750** | +0.750 | -0.125 | 1.00 → **0.00** | 18 |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `micro_wire_harness/probe` | 8 | `success` | 0.250 | 1.000 | **1.000** | +0.750 | +0.000 | 0.75 → **0.00** | 16 |
| `hrc_shared_assembly/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `micro_optical_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.500 | **0.500** | +0.500 | +0.000 | 0.88 → **0.12** | 20 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 0.88 → **0.38** | 21 |
| `nano_piezo_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `dual_arm_handoff_fault/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.125 | **0.000** | +0.000 | -0.125 | 1.00 → **0.12** | 24 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.000 | **0.000** | +0.000 | +0.000 | 1.00 → **0.12** | 24 |
| `sub10um_thermal_shock/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `deformable_suture_tension/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | +0.000 | 0.88 → **0.50** | 22 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 0.88 → **0.50** | 20 |
| `sub5um_wafer_probe_card/probe` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `bimanual_pcb_rework/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.250 | **0.250** | +0.250 | +0.000 | 1.00 → **0.50** | 22 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.38** | 19 |
| `viscous_micro_dispense/probe` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 16 |
| `sub2um_piezo_flexure/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `sub1um_optical_litho/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `g1_floating_loco_manip/g1_dex3` | 8 | `success` | 0.000 | 0.500 | **0.500** | +0.500 | +0.000 | 1.00 → **0.00** | 20 |
| `sub250nm_atomic_afm/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_membrane_drape/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.25** | 21 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.500 | **0.500** | +0.500 | +0.000 | 1.00 → **0.50** | 20 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 43 (344 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.179` → Adaptive `0.592` → **`PhysMemV2 learned_gated` `0.577`** (`+0.399` vs scripted, `-0.015` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.637` → Adaptive `0.160` → **`PhysMemV2 learned_gated` `0.160`**
- **Total Verified Neural Inference Calls:** `1025` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.000** (0.38) | 0.000 (0.12) | 0.000 (0.12) | +0.000 | +0.000 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.000** (0.25) | 0.000 (0.12) | 0.000 (0.12) | +0.000 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.125** (0.25) | 0.250 (0.12) | 0.250 (0.12) | -0.125 | -0.125 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.375** (0.38) | 0.125 (0.75) | 0.125 (0.75) | +0.250 | +0.250 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.000** (0.12) | 0.000 (0.00) | 0.125 (0.00) | +0.000 | -0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.781** (0.38) | 0.812 (0.38) | 0.812 (0.38) | -0.031 | -0.031 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.625 (0.00) | +0.000 | +0.125 |
| `smt_micro_solder/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.000 | +0.000 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.375** (0.50) | 0.500 (0.50) | 0.375 (0.50) | -0.125 | +0.000 |
| `sub5um_wafer_probe_card/probe` | 8 | **0.875** (0.00) | 0.875 (0.00) | 0.875 (0.00) | +0.000 | +0.000 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.38) | 0.625 (0.38) | 0.625 (0.38) | +0.000 | +0.000 |
| `viscous_micro_dispense/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub2um_piezo_flexure/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub1um_optical_litho/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `g1_floating_loco_manip/g1_dex3` | 8 | **0.500** (0.00) | 0.500 (0.00) | 0.500 (0.00) | +0.000 | +0.000 |
| `sub250nm_atomic_afm/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.50) | 0.250 (0.62) | 0.250 (0.62) | +0.250 | +0.250 |
| **Mean (22 cells)** | - | **0.666** | 0.656 | 0.651 | **+0.010** | **+0.016** |

## 5. Zero-Shot Cross-Morphology Transfer (Unseen Robot Embodiments)

| Cell (Unseen Robot) | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Damage (Scr → Lrn) | Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `drawer_open/tidybot` | 8 | `success` | 0.875 | 0.875 | **0.875** | +0.000 | 0.00 → **0.00** | 12 |
| `drawer_open/z1` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | 0.00 → **0.00** | 26 |
| `sub1um_optical_litho/panda` | 8 | `success` | 0.000 | 0.500 | **0.750** | +0.750 | 1.00 → **0.25** | 18 |
| `sub250nm_atomic_afm/panda` | 8 | `success` | 0.000 | 0.250 | **0.625** | +0.625 | 1.00 → **0.25** | 19 |
| `fixture_place/panda` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | 0.12 → **0.00** | 32 |
