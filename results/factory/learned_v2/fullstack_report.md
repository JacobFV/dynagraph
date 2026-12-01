# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-28T17:35:44Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True)` (3-seed ensemble, schema `physmem-v2-model-6`, 4,247,793 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 12 / 15 families trusted

## 1. Offline VAL World-Model Metrics & Typed-Memory vs. No-Memory Ablation

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | NoMem Brier | Typed Prog RMSE | Trusted |
|---|---:|---:|---:|---:|---:|---:|---|
| `bin_clearing` | 231 | **0.965** | 0.870 | `0.0606` | `0.0634` | `0.173` | **YES** |
| `connector_insert` | 68 | **0.929** | - | `0.0764` | `0.0797` | `0.211` | **YES** |
| `door_open` | 110 | **0.716** | 0.879 | `0.1330` | `0.1304` | `0.272` | no (fallback) |
| `drawer_open` | 66 | **0.818** | 0.712 | `0.2036` | `0.2123` | `0.435` | **YES** |
| `fixture_place` | 136 | **0.945** | 0.351 | `0.0791` | `0.0725` | `0.241` | **YES** |
| `handheld_driver_screw` | 48 | **0.495** | 0.808 | `0.2369` | `0.2400` | `0.448` | no (fallback) |
| `handheld_tweezer_smd` | 48 | **0.527** | 0.948 | `0.2126` | `0.2109` | `0.408` | no (fallback) |
| `kitting_pocket` | 144 | **0.882** | 0.967 | `0.0253` | `0.0272` | `0.239` | **YES** |
| `pcb_ffc_zif` | 96 | **0.927** | 0.632 | `0.1480` | `0.1536` | `0.128` | **YES** |
| `peg_insert` | 65 | **0.848** | 0.188 | `0.1139` | `0.1146` | `0.227` | **YES** |
| `pouch_transfer` | 73 | **0.996** | 0.899 | `0.0347` | `0.0291` | `0.165` | **YES** |
| `small_peg_insert` | 43 | **0.842** | 0.890 | `0.0946` | `0.0923` | `0.347` | **YES** |
| `surgical_tissue_suture` | 96 | **0.876** | 0.632 | `0.1306` | `0.1320` | `0.171` | **YES** |
| `tight_insert` | 213 | **0.879** | 0.811 | `0.0906` | `0.0897` | `0.319` | **YES** |
| `twist_lock` | 118 | **0.789** | 0.746 | `0.1426` | `0.1420` | `0.232` | **YES** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.750** | +0.125 | +0.125 | 0.00 → **0.12** | 18 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.125 | 0.375 | **0.375** | +0.250 | +0.000 | 0.50 → **0.00** | 0 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.50 → **0.12** | 0 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.500 | **0.500** | +0.500 | +0.000 | 1.00 → **0.12** | 0 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.750 | **0.750** | +0.750 | +0.000 | 1.00 → **0.25** | 0 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.38 → **0.25** | 19 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.625** | +0.125 | +0.000 | 0.50 → **0.38** | 19 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.719 | **0.688** | +0.250 | -0.031 | 0.50 → **0.38** | 74 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.375** | +0.125 | -0.042 | 0.50 → **0.12** | 35 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.875** | +0.125 | +0.125 | 0.00 → **0.00** | 26 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 9 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 16 (128 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.441` → Adaptive `0.610` → **`PhysMemV2 learned_gated` `0.613`** (`+0.172` vs scripted, `+0.003` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.344` → Adaptive `0.156` → **`PhysMemV2 learned_gated` `0.156`**
- **Total Verified Neural Inference Calls:** `312` (Fallbacks: `0`, E-STOPs: `0`)
