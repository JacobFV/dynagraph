# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-28T18:30:38Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True)` (3-seed ensemble, schema `physmem-v2-model-6`, 5,439,697 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 15 / 15 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bin_clearing` | 195 | **0.954** | 0.915 | `0.0610` | `0.0614` | `0.0593` | `0.166` | **FULL** |
| `connector_insert` | 58 | **0.939** | - | `0.0800` | `0.0846` | `0.0741` | `0.206` | **FULL** |
| `door_open` | 90 | **0.740** | 0.916 | `0.1426` | `0.1442` | `0.1454` | `0.257` | **FULL** |
| `drawer_open` | 54 | **0.815** | 0.640 | `0.2051` | `0.2117` | `0.2132` | `0.371` | **FULL** |
| `fixture_place` | 122 | **0.949** | 0.321 | `0.0754` | `0.0793` | `0.0708` | `0.215` | **FULL** |
| `handheld_driver_screw` | 52 | **0.795** | 0.943 | `0.1701` | `0.1946` | `0.1548` | `0.381` | **FULL** |
| `handheld_tweezer_smd` | 72 | **0.887** | 0.972 | `0.1729` | `0.1714` | `0.1768` | `0.326` | **FULL** |
| `kitting_pocket` | 128 | **0.853** | 0.972 | `0.0228` | `0.0219` | `0.0189` | `0.207` | **FULL** |
| `pcb_ffc_zif` | 84 | **0.904** | 0.687 | `0.1216` | `0.1595` | `0.1295` | `0.125` | **FULL** |
| `peg_insert` | 57 | **0.811** | 0.286 | `0.1137` | `0.1129` | `0.1135` | `0.243` | **FULL** |
| `pouch_transfer` | 69 | **0.995** | 0.924 | `0.0268` | `0.0256` | `0.0248` | `0.156` | **FULL** |
| `small_peg_insert` | 37 | **0.906** | 0.886 | `0.0862` | `0.0887` | `0.0888` | `0.321` | **FULL** |
| `surgical_tissue_suture` | 84 | **0.863** | 0.653 | `0.1301` | `0.1305` | `0.1305` | `0.186` | **FULL** |
| `tight_insert` | 180 | **0.881** | 0.842 | `0.0942` | `0.0947` | `0.0990` | `0.321` | **FULL** |
| `twist_lock` | 103 | **0.818** | 0.741 | `0.1397` | `0.1413` | `0.1416` | `0.222` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **1.000** | +0.375 | +0.125 | 0.25 → **0.00** | 16 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.750** | +0.125 | +0.125 | 0.00 → **0.12** | 18 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.125 | 0.625 | **0.500** | +0.375 | -0.125 | 0.50 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.250 | 0.500 | **0.750** | +0.500 | +0.250 | 0.50 → **0.00** | 18 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.38 → **0.38** | 19 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.50 → **0.25** | 19 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.812** | +0.375 | +0.031 | 0.50 → **0.38** | 86 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 36 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.875** | +0.125 | +0.125 | 0.00 → **0.00** | 29 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 16 (128 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.441` → Adaptive `0.661` → **`PhysMemV2 learned_gated` `0.694`** (`+0.253` vs scripted, `+0.033` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.344` → Adaptive `0.141` → **`PhysMemV2 learned_gated` `0.109`**
- **Total Verified Neural Inference Calls:** `383` (Fallbacks: `0`, E-STOPs: `0`)
