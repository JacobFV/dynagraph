# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T12:38:44Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-13`, 11,674,227 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 29 / 31 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 24 | **0.889** | 0.908 | `0.1352` | `0.1353` | `0.1364` | `0.165` | **FULL** |
| `bimanual_pcb_rework` | 27 | **0.782** | 0.779 | `0.1287` | `0.1288` | `0.1281` | `0.126` | **FULL** |
| `bin_clearing` | 96 | **0.845** | 0.495 | `0.0680` | `0.0698` | `0.0681` | `0.197` | **FULL** |
| `connector_insert` | 58 | **0.957** | - | `0.0848` | `0.0818` | `0.0932` | `0.221` | **FULL** |
| `deformable_suture_tension` | 25 | **0.903** | 0.910 | `0.1325` | `0.1348` | `0.1351` | `0.202` | **FULL** |
| `door_open` | 48 | **0.645** | 0.892 | `0.1337` | `0.1278` | `0.1363` | `0.283` | S1-guard |
| `drawer_open` | 19 | **0.949** | 0.611 | `0.2889` | `0.2574` | `0.2789` | `0.327` | **FULL** |
| `dual_arm_handoff_fault` | 24 | **0.963** | 0.880 | `0.1451` | `0.1399` | `0.1550` | `0.252` | **FULL** |
| `fixture_place` | 57 | **0.909** | 0.446 | `0.0959` | `0.0878` | `0.0947` | `0.361` | **FULL** |
| `g1_floating_loco_manip` | 37 | **-** | 0.947 | `0.0152` | `0.0033` | `0.0053` | `0.101` | **FULL** |
| `handheld_driver_screw` | 17 | **0.875** | 0.952 | `0.2169` | `0.2271` | `0.2781` | `0.430` | **FULL** |
| `handheld_tweezer_smd` | 26 | **0.758** | 1.000 | `0.1557` | `0.1567` | `0.1622` | `0.322` | **FULL** |
| `hrc_shared_assembly` | 14 | **1.000** | - | `0.1487` | `0.1958` | `0.1964` | `0.219` | **FULL** |
| `kitting_pocket` | 133 | **0.806** | - | `0.0318` | `0.0318` | `0.0336` | `0.249` | **FULL** |
| `micro_optical_align` | 26 | **1.000** | 1.000 | `0.0988` | `0.0821` | `0.1105` | `0.087` | **FULL** |
| `micro_wire_harness` | 24 | **0.993** | 1.000 | `0.1295` | `0.1322` | `0.1312` | `0.210` | **FULL** |
| `nano_piezo_align` | 23 | **1.000** | 0.778 | `0.0948` | `0.0771` | `0.0922` | `0.136` | **FULL** |
| `pcb_ffc_zif` | 28 | **0.974** | - | `0.1947` | `0.2004` | `0.2461` | `0.071` | **FULL** |
| `peg_insert` | 29 | **0.869** | - | `0.1339` | `0.1336` | `0.1394` | `0.210` | **FULL** |
| `pouch_transfer` | 34 | **0.939** | 0.572 | `0.0208` | `0.0203` | `0.0221` | `0.143` | **FULL** |
| `small_peg_insert` | 19 | **0.765** | 0.889 | `0.0784` | `0.0801` | `0.0788` | `0.378` | **FULL** |
| `smt_micro_solder` | 24 | **0.732** | 0.972 | `0.1469` | `0.1281` | `0.1437` | `0.170` | **FULL** |
| `sub10um_thermal_shock` | 27 | **1.000** | 1.000 | `0.0919` | `0.0832` | `0.1022` | `0.158` | **FULL** |
| `sub1um_optical_litho` | 28 | **1.000** | - | `0.0989` | `0.0926` | `0.0984` | `0.077` | **FULL** |
| `sub2um_piezo_flexure` | 26 | **1.000** | 0.750 | `0.0826` | `0.0708` | `0.0926` | `0.091` | **FULL** |
| `sub5um_wafer_probe_card` | 23 | **0.955** | 1.000 | `0.1152` | `0.0915` | `0.0987` | `0.187` | **FULL** |
| `surgical_tissue_suture` | 28 | **0.748** | 0.547 | `0.1413` | `0.1432` | `0.1403` | `0.172` | **FULL** |
| `tight_insert` | 98 | **0.923** | 0.861 | `0.0759` | `0.0779` | `0.0773` | `0.328` | **FULL** |
| `twist_lock` | 49 | **0.432** | 0.625 | `0.1882` | `0.1781` | `0.1777` | `0.282` | fallback |
| `viscous_micro_dispense` | 24 | **0.917** | 1.000 | `0.1171` | `0.1070` | `0.1122` | `0.128` | **FULL** |
| `wafer_die_bond` | 24 | **0.979** | 1.000 | `0.1187` | `0.1058` | `0.1127` | `0.253` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.625** | +0.375 | +0.125 | 0.25 → **0.00** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.500** | +0.500 | -0.125 | 0.50 → **0.00** | 20 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.38 → **0.12** | 20 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.125 | **0.125** | -0.375 | +0.000 | 0.50 → **0.50** | 23 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.812** | +0.375 | +0.031 | 0.50 → **0.38** | 86 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 35 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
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
| `nano_piezo_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `dual_arm_handoff_fault/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.50** | 21 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.500 | **0.500** | +0.500 | +0.000 | 1.00 → **0.25** | 20 |
| `sub10um_thermal_shock/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `deformable_suture_tension/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |
| `sub5um_wafer_probe_card/probe` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 16 |
| `bimanual_pcb_rework/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.50** | 21 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.25** | 19 |
| `viscous_micro_dispense/probe` | 8 | `success` | 0.000 | 0.875 | **0.625** | +0.625 | -0.250 | 1.00 → **0.00** | 19 |
| `sub2um_piezo_flexure/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `sub1um_optical_litho/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `g1_floating_loco_manip/g1_dex3` | 8 | `success` | 0.000 | 0.000 | **0.000** | +0.000 | +0.000 | 1.00 → **0.00** | 18 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 40 (320 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.239` → Adaptive `0.671` → **`PhysMemV2 learned_gated` `0.674`** (`+0.435` vs scripted, `+0.004` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.625` → Adaptive `0.113` → **`PhysMemV2 learned_gated` `0.094`**
- **Total Verified Neural Inference Calls:** `925` (Fallbacks: `1`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 0.875 (0.00) | 0.875 (0.00) | +0.000 | +0.000 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.625 (0.00) | 0.750 (0.00) | +0.000 | -0.125 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.00) | 0.750 (0.00) | 0.750 (0.00) | -0.250 | -0.250 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.375 (0.25) | 0.125 (0.38) | +0.250 | +0.500 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.625 (0.12) | 0.625 (0.25) | -0.125 | -0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.812** (0.38) | 0.875 (0.38) | 0.812 (0.25) | -0.062 | +0.000 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.875 (0.00) | 0.875 (0.00) | -0.125 | -0.125 |
| `smt_micro_solder/probe` | 8 | **0.875** (0.00) | 0.750 (0.12) | 1.000 (0.00) | +0.125 | -0.125 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.625 (0.12) | 0.375 (0.25) | +0.125 | +0.375 |
| `sub5um_wafer_probe_card/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.25) | 0.625 (0.25) | 0.625 (0.25) | +0.000 | +0.000 |
| `viscous_micro_dispense/probe` | 8 | **0.625** (0.00) | 0.625 (0.00) | 0.625 (0.00) | +0.000 | +0.000 |
| `sub2um_piezo_flexure/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub1um_optical_litho/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `g1_floating_loco_manip/g1_dex3` | 8 | **0.000** (0.00) | 0.000 (0.00) | 0.000 (0.00) | +0.000 | +0.000 |
| **Mean (20 cells)** | - | **0.778** | 0.781 | 0.772 | **-0.003** | **+0.006** |

## 5. Zero-Shot Cross-Morphology Transfer (Unseen Robot Embodiments)

| Cell (Unseen Robot) | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Damage (Scr → Lrn) | Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `drawer_open/tidybot` | 8 | `success` | 0.875 | 0.875 | **0.875** | +0.000 | 0.00 → **0.00** | 12 |
| `drawer_open/z1` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | 0.00 → **0.00** | 27 |
| `sub1um_optical_litho/panda` | 8 | `success` | 0.000 | 0.500 | **0.625** | +0.625 | 1.00 → **0.25** | 19 |
| `fixture_place/panda` | 8 | `success` | 0.750 | 0.750 | **0.625** | -0.125 | 0.12 → **0.00** | 36 |
