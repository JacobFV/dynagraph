# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-28T16:51:50Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True)` (3-seed ensemble, schema `physmem-v2-model-5`, 3,228,433 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 12 / 15 families trusted

## 1. Offline VAL World-Model Metrics & Typed-Memory vs. No-Memory Ablation

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | NoMem Brier | Typed Prog RMSE | Trusted |
|---|---:|---:|---:|---:|---:|---:|---|
| `bin_clearing` | 120 | **0.881** | 0.926 | `0.0496` | `0.0471` | `0.198` | **YES** |
| `connector_insert` | 40 | **0.958** | - | `0.0626` | `0.0626` | `0.202` | **YES** |
| `door_open` | 31 | **0.309** | 0.969 | `0.1002` | `0.1100` | `0.315` | no (fallback) |
| `drawer_open` | 33 | **0.869** | 0.989 | `0.2309` | `0.2092` | `0.175` | **YES** |
| `fixture_place` | 51 | **0.979** | - | `0.1146` | `0.1154` | `0.035` | **YES** |
| `handheld_driver_screw` | 16 | **0.812** | 0.938 | `0.1706` | `0.1692` | `0.455` | **YES** |
| `handheld_tweezer_smd` | 16 | **0.483** | 0.964 | `0.2877` | `0.3000` | `0.456` | no (fallback) |
| `kitting_pocket` | 70 | **0.915** | - | `0.0382` | `0.0341` | `0.276` | **YES** |
| `pcb_ffc_zif` | 32 | **0.831** | - | `0.1712` | `0.1860` | `0.053` | **YES** |
| `peg_insert` | 16 | **0.854** | - | `0.1318` | `0.1281` | `0.254` | **YES** |
| `pouch_transfer` | 44 | **1.000** | 0.702 | `0.0152` | `0.0103` | `0.028` | **YES** |
| `small_peg_insert` | 20 | **0.929** | - | `0.1105` | `0.1071` | `0.278` | **YES** |
| `surgical_tissue_suture` | 32 | **0.719** | 0.705 | `0.1225` | `0.1254` | `0.205` | no (fallback) |
| `tight_insert` | 110 | **0.892** | 0.897 | `0.0885` | `0.0936` | `0.309` | **YES** |
| `twist_lock` | 25 | **0.778** | 0.083 | `0.1945` | `0.1859` | `0.250` | **YES** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.750 | 0.625 | **0.625** | -0.125 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.000 | **0.000** | +0.000 | +0.000 | 0.00 → **0.00** | 0 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.250 | 0.375 | **0.375** | +0.125 | +0.000 | 0.25 → **0.00** | 0 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.250 | **0.125** | +0.125 | -0.125 | 0.75 → **0.12** | 15 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.500 | **0.500** | +0.500 | +0.000 | 0.75 → **0.00** | 12 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 0 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.375 | 0.625 | **0.625** | +0.250 | +0.000 | 0.50 → **0.25** | 0 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.719 | **0.719** | +0.281 | +0.000 | 0.50 → **0.38** | 81 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.333** | +0.083 | -0.083 | 0.50 → **0.00** | 33 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.625** | -0.125 | -0.125 | 0.00 → **0.00** | 36 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 35 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 16 (128 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.426` → Adaptive `0.532` → **`PhysMemV2 learned_gated` `0.503`** (`+0.077` vs scripted, `-0.029` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.250` → Adaptive `0.109` → **`PhysMemV2 learned_gated` `0.109`**
- **Total Verified Neural Inference Calls:** `319` (Fallbacks: `0`, E-STOPs: `0`)
