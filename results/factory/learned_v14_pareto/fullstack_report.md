# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T14:19:33Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=3)` (3-seed ensemble, schema `physmem-v2-model-13`, 11,674,227 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 30 / 31 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 45 | **0.955** | 0.904 | `0.1388` | `0.1392` | `0.1329` | `0.158` | **FULL** |
| `bimanual_pcb_rework` | 47 | **0.740** | 0.852 | `0.1319` | `0.1312` | `0.1283` | `0.115` | **FULL** |
| `bin_clearing` | 184 | **0.916** | 0.562 | `0.0668` | `0.0692` | `0.0687` | `0.176` | **FULL** |
| `connector_insert` | 130 | **0.954** | - | `0.0639` | `0.0600` | `0.0653` | `0.226` | **FULL** |
| `deformable_suture_tension` | 46 | **0.908** | 0.844 | `0.1303` | `0.1265` | `0.1297` | `0.211` | **FULL** |
| `door_open` | 84 | **0.726** | 0.904 | `0.1428` | `0.1416` | `0.1465` | `0.256` | **FULL** |
| `drawer_open` | 42 | **0.881** | 0.725 | `0.2344` | `0.2150` | `0.2650` | `0.404` | **FULL** |
| `dual_arm_handoff_fault` | 48 | **0.897** | 0.823 | `0.1303` | `0.1282` | `0.1263` | `0.299` | **FULL** |
| `fixture_place` | 115 | **0.903** | 0.526 | `0.0889` | `0.0861` | `0.0887` | `0.327` | **FULL** |
| `g1_floating_loco_manip` | 49 | **0.938** | 0.911 | `0.0305` | `0.0199` | `0.0248` | `0.188` | **FULL** |
| `handheld_driver_screw` | 32 | **0.784** | 1.000 | `0.2262` | `0.2075` | `0.2910` | `0.410` | **FULL** |
| `handheld_tweezer_smd` | 49 | **0.823** | 0.949 | `0.1335` | `0.1346` | `0.1321` | `0.308` | **FULL** |
| `hrc_shared_assembly` | 26 | **0.989** | - | `0.1423` | `0.1656` | `0.1901` | `0.182` | **FULL** |
| `kitting_pocket` | 253 | **0.793** | 0.964 | `0.0290` | `0.0274` | `0.0285` | `0.222` | **FULL** |
| `micro_optical_align` | 48 | **1.000** | 1.000 | `0.0740` | `0.0715` | `0.0917` | `0.042` | **FULL** |
| `micro_wire_harness` | 47 | **0.959** | 1.000 | `0.1173` | `0.0993` | `0.1159` | `0.170` | **FULL** |
| `nano_piezo_align` | 43 | **1.000** | 1.000 | `0.0629` | `0.0676` | `0.0733` | `0.043` | **FULL** |
| `pcb_ffc_zif` | 52 | **0.964** | 0.804 | `0.1743` | `0.1721` | `0.2181` | `0.032` | **FULL** |
| `peg_insert` | 54 | **0.804** | 0.906 | `0.1243` | `0.1210` | `0.1245` | `0.165` | **FULL** |
| `pouch_transfer` | 60 | **0.957** | 0.757 | `0.0239` | `0.0220` | `0.0239` | `0.123` | **FULL** |
| `small_peg_insert` | 35 | **0.833** | 0.879 | `0.0895` | `0.0875` | `0.0895` | `0.314` | **FULL** |
| `smt_micro_solder` | 43 | **0.944** | 0.970 | `0.1058` | `0.1130` | `0.1118` | `0.100` | **FULL** |
| `sub10um_thermal_shock` | 51 | **1.000** | 1.000 | `0.0719` | `0.0724` | `0.0794` | `0.115` | **FULL** |
| `sub1um_optical_litho` | 49 | **0.997** | 1.000 | `0.0778` | `0.0803` | `0.0815` | `0.121` | **FULL** |
| `sub2um_piezo_flexure` | 46 | **1.000** | 1.000 | `0.0584` | `0.0559` | `0.0636` | `0.038` | **FULL** |
| `sub5um_wafer_probe_card` | 45 | **0.976** | 0.993 | `0.0853` | `0.0817` | `0.0816` | `0.113` | **FULL** |
| `surgical_tissue_suture` | 52 | **0.765** | 0.532 | `0.1436` | `0.1440` | `0.1419` | `0.178` | **FULL** |
| `tight_insert` | 174 | **0.923** | 0.844 | `0.0872` | `0.0883` | `0.0877` | `0.290` | **FULL** |
| `twist_lock` | 92 | **0.701** | 0.756 | `0.1594` | `0.1505` | `0.1581` | `0.248` | fallback |
| `viscous_micro_dispense` | 46 | **0.922** | 1.000 | `0.1038` | `0.1039` | `0.1008` | `0.091` | **FULL** |
| `wafer_die_bond` | 44 | **0.981** | 0.996 | `0.0992` | `0.1072` | `0.1020` | `0.186` | **FULL** |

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
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.719** | +0.281 | -0.062 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 35 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.250** | -0.250 | -0.125 | 0.25 → **0.12** | 81 |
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
| `deformable_suture_tension/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.750 | **0.625** | +0.625 | -0.125 | 1.00 → **0.12** | 19 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.00** | 18 |
| `sub5um_wafer_probe_card/probe` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 16 |
| `bimanual_pcb_rework/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.375 | **0.375** | +0.375 | +0.000 | 1.00 → **0.50** | 21 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.625** | +0.625 | +0.000 | 1.00 → **0.25** | 19 |
| `viscous_micro_dispense/probe` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 16 |
| `sub2um_piezo_flexure/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `sub1um_optical_litho/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `g1_floating_loco_manip/g1_dex3` | 8 | `success` | 0.000 | 0.125 | **0.000** | +0.000 | -0.125 | 1.00 → **0.00** | 21 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 40 (320 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.239` → Adaptive `0.674` → **`PhysMemV2 learned_gated` `0.678`** (`+0.439` vs scripted, `+0.005` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.625` → Adaptive `0.113` → **`PhysMemV2 learned_gated` `0.100`**
- **Total Verified Neural Inference Calls:** `925` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 0.750 (0.00) | 1.000 (0.00) | +0.125 | -0.125 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.625 (0.00) | 0.750 (0.00) | +0.000 | -0.125 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.125 | +0.125 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.375 (0.12) | 0.125 (0.38) | +0.250 | +0.500 |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.25) | 0.625 (0.25) | 0.625 (0.25) | -0.125 | -0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.719** (0.38) | 0.812 (0.25) | 0.812 (0.38) | -0.094 | -0.094 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.875 (0.00) | 0.750 (0.00) | -0.125 | +0.000 |
| `smt_micro_solder/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.000 | +0.000 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `nano_piezo_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub10um_thermal_shock/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | **0.750** (0.00) | 0.250 (0.25) | 0.250 (0.25) | +0.500 | +0.500 |
| `sub5um_wafer_probe_card/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.25) | 0.625 (0.25) | 0.625 (0.25) | +0.000 | +0.000 |
| `viscous_micro_dispense/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub2um_piezo_flexure/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `sub1um_optical_litho/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `g1_floating_loco_manip/g1_dex3` | 8 | **0.000** (0.00) | 0.000 (0.00) | 0.000 (0.00) | +0.000 | +0.000 |
| **Mean (20 cells)** | - | **0.805** | 0.772 | 0.772 | **+0.033** | **+0.033** |

## 5. Zero-Shot Cross-Morphology Transfer (Unseen Robot Embodiments)

| Cell (Unseen Robot) | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Damage (Scr → Lrn) | Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `drawer_open/tidybot` | 8 | `success` | 0.875 | 0.875 | **0.875** | +0.000 | 0.00 → **0.00** | 12 |
| `drawer_open/z1` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | 0.00 → **0.00** | 26 |
| `sub1um_optical_litho/panda` | 8 | `success` | 0.000 | 0.500 | **0.750** | +0.750 | 1.00 → **0.25** | 18 |
| `fixture_place/panda` | 8 | `success` | 0.750 | 0.750 | **0.625** | -0.125 | 0.12 → **0.00** | 32 |
