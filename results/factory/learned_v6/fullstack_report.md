# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-28T22:40:27Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=2)` (3-seed ensemble, schema `physmem-v2-model-7`, 7,815,731 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 19 / 19 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bin_clearing` | 171 | **0.940** | 0.878 | `0.0608` | `0.0613` | `0.0621` | `0.163` | **FULL** |
| `connector_insert` | 99 | **0.953** | - | `0.0816` | `0.0786` | `0.0794` | `0.190` | **FULL** |
| `door_open` | 89 | **0.720** | 0.937 | `0.1249` | `0.1135` | `0.1105` | `0.255` | **FULL** |
| `drawer_open` | 43 | **0.837** | 0.700 | `0.1886` | `0.1934` | `0.2195` | `0.393` | **FULL** |
| `fixture_place` | 103 | **0.947** | 0.765 | `0.0716` | `0.0647` | `0.0659` | `0.322` | **FULL** |
| `handheld_driver_screw` | 32 | **0.757** | 0.973 | `0.1645` | `0.1614` | `0.1683` | `0.353` | **FULL** |
| `handheld_tweezer_smd` | 43 | **0.847** | 1.000 | `0.1614` | `0.1511` | `0.1589` | `0.318` | **FULL** |
| `hrc_shared_assembly` | 24 | **0.809** | - | `0.0752` | `0.0740` | `0.0738` | `0.177` | **FULL** |
| `kitting_pocket` | 215 | **0.912** | 0.803 | `0.0300` | `0.0329` | `0.0314` | `0.245` | **FULL** |
| `micro_wire_harness` | 41 | **0.993** | 0.983 | `0.0995` | `0.0987` | `0.0823` | `0.172` | **FULL** |
| `pcb_ffc_zif` | 48 | **0.935** | - | `0.0734` | `0.0700` | `0.0821` | `0.140` | **FULL** |
| `peg_insert` | 49 | **0.860** | - | `0.1191` | `0.1271` | `0.1213` | `0.235` | **FULL** |
| `pouch_transfer` | 52 | **0.959** | 0.576 | `0.0325` | `0.0316` | `0.0336` | `0.175` | **FULL** |
| `small_peg_insert` | 31 | **0.900** | 0.533 | `0.0910` | `0.0909` | `0.0998` | `0.343` | **FULL** |
| `smt_micro_solder` | 44 | **0.890** | 0.925 | `0.1452` | `0.1435` | `0.1494` | `0.160` | **FULL** |
| `surgical_tissue_suture` | 48 | **0.842** | 0.642 | `0.1290` | `0.1312` | `0.1307` | `0.144` | **FULL** |
| `tight_insert` | 173 | **0.934** | 0.833 | `0.0697` | `0.0700` | `0.0664` | `0.294` | **FULL** |
| `twist_lock` | 89 | **0.879** | 0.663 | `0.1441` | `0.1326` | `0.1450` | `0.212` | **FULL** |
| `wafer_die_bond` | 44 | **0.971** | 1.000 | `0.0869` | `0.0869` | `0.0728` | `0.225` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.750** | +0.125 | -0.125 | 0.25 → **0.12** | 18 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.875** | +0.875 | +0.250 | 0.50 → **0.00** | 17 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.38 → **0.38** | 19 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.50 → **0.25** | 19 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.781** | +0.344 | +0.000 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 37 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.750** | +0.000 | +0.000 | 0.00 → **0.00** | 34 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.500** | -0.125 | -0.125 | 0.00 → **0.12** | 34 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.375** | -0.125 | +0.000 | 0.25 → **0.00** | 79 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 22 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | 1.000 | **0.750** | +0.750 | -0.250 | 1.00 → **0.00** | 18 |
| `micro_wire_harness/probe` | 8 | `success` | 0.250 | 1.000 | **1.000** | +0.750 | +0.000 | 0.75 → **0.00** | 16 |
| `hrc_shared_assembly/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 24 (192 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.398` → Adaptive `0.670` → **`PhysMemV2 learned_gated` `0.670`** (`+0.271` vs scripted, `+0.000` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.375` → Adaptive `0.120` → **`PhysMemV2 learned_gated` `0.088`**
- **Total Verified Neural Inference Calls:** `632` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.750** (0.12) | 0.625 (0.00) | 0.750 (0.00) | +0.125 | +0.000 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.500 (0.00) | 0.750 (0.00) | +0.125 | -0.125 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.750 (0.12) | 0.625 (0.12) | +0.125 | +0.250 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bin_clearing/probe (lot)` | 8 | **0.781** (0.38) | 0.781 (0.38) | 0.781 (0.38) | +0.000 | +0.000 |
| `fixture_place/probe` | 8 | **0.750** (0.00) | 0.750 (0.00) | 0.750 (0.00) | +0.000 | +0.000 |
| `smt_micro_solder/probe` | 8 | **0.875** (0.00) | 0.750 (0.00) | 0.750 (0.12) | +0.125 | +0.125 |
| `wafer_die_bond/probe` | 8 | **0.750** (0.00) | 1.000 (0.00) | 1.000 (0.00) | -0.250 | -0.250 |
| **Mean (8 cells)** | - | **0.801** | 0.770 | 0.801 | **+0.031** | **+0.000** |
