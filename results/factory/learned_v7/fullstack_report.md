# Full-Stack `PhysMemV2` Typed-Memory Qualification Report

- **Timestamp (UTC):** 2026-11-29T00:03:36Z
- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine=2)` (3-seed ensemble, schema `physmem-v2-model-8`, 7,821,107 params/model)
- **Training Device:** `cuda` (CUDA GB10 `bfloat16` AMP)
- **Competence Trust Gate (VAL AUC >= 0.72):** 20 / 21 families trusted

## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)

| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bimanual_cable_cinch` | 42 | **0.939** | 0.884 | `0.1093` | `0.1174` | `0.1189` | `0.143` | **FULL** |
| `bin_clearing` | 171 | **0.927** | 0.751 | `0.0606` | `0.0599` | `0.0620` | `0.171` | **FULL** |
| `connector_insert` | 99 | **0.946** | - | `0.0776` | `0.0772` | `0.0772` | `0.189` | **FULL** |
| `door_open` | 89 | **0.625** | 0.930 | `0.1266` | `0.1099` | `0.1109` | `0.251` | S1-guard |
| `drawer_open` | 43 | **0.837** | 0.708 | `0.1836` | `0.1816` | `0.2214` | `0.390` | **FULL** |
| `fixture_place` | 103 | **0.937** | 0.961 | `0.0754` | `0.0655` | `0.0735` | `0.254` | **FULL** |
| `handheld_driver_screw` | 32 | **0.737** | 0.946 | `0.1670` | `0.1644` | `0.1631` | `0.347` | **FULL** |
| `handheld_tweezer_smd` | 43 | **0.895** | 1.000 | `0.1600` | `0.1588` | `0.1467` | `0.321` | **FULL** |
| `hrc_shared_assembly` | 24 | **0.952** | - | `0.0673` | `0.0729` | `0.0685` | `0.166` | **FULL** |
| `kitting_pocket` | 215 | **0.815** | 0.741 | `0.0308` | `0.0305` | `0.0315` | `0.250` | **FULL** |
| `micro_optical_align` | 45 | **1.000** | 1.000 | `0.0563` | `0.0556` | `0.0561` | `0.042` | **FULL** |
| `micro_wire_harness` | 41 | **0.985** | 0.987 | `0.0896` | `0.0889` | `0.0898` | `0.162` | **FULL** |
| `pcb_ffc_zif` | 48 | **0.940** | - | `0.0711` | `0.0736` | `0.0669` | `0.142` | **FULL** |
| `peg_insert` | 49 | **0.838** | - | `0.1282` | `0.1264` | `0.1272` | `0.234` | **FULL** |
| `pouch_transfer` | 52 | **0.980** | 0.649 | `0.0330` | `0.0339` | `0.0315` | `0.171` | **FULL** |
| `small_peg_insert` | 31 | **0.854** | 1.000 | `0.0964` | `0.0981` | `0.0949` | `0.364` | **FULL** |
| `smt_micro_solder` | 44 | **0.869** | 0.983 | `0.1428` | `0.1319` | `0.1438` | `0.153` | **FULL** |
| `surgical_tissue_suture` | 48 | **0.850** | 0.693 | `0.1378` | `0.1360` | `0.1310` | `0.148` | **FULL** |
| `tight_insert` | 173 | **0.934** | 0.772 | `0.0716` | `0.0696` | `0.0757` | `0.299` | **FULL** |
| `twist_lock` | 89 | **0.915** | 0.605 | `0.1405` | `0.1367` | `0.1385` | `0.217` | **FULL** |
| `wafer_die_bond` | 44 | **0.994** | 1.000 | `0.0601` | `0.0811` | `0.0795` | `0.182` | **FULL** |

## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)

| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | 0.875 | **0.875** | +0.250 | +0.000 | 0.25 → **0.12** | 17 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.12** | 19 |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | 0.500 | **0.500** | +0.250 | +0.000 | 0.25 → **0.00** | 20 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.875** | +0.875 | +0.250 | 0.50 → **0.00** | 17 |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 10 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.875 | **1.000** | +1.000 | +0.125 | 1.00 → **0.00** | 9 |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.500 | 0.625 | **0.750** | +0.250 | +0.125 | 0.38 → **0.25** | 18 |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.500 | 0.625 | **0.500** | +0.000 | -0.125 | 0.50 → **0.38** | 20 |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.438 | 0.781 | **0.750** | +0.312 | -0.031 | 0.50 → **0.38** | 85 |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.250 | 0.417 | **0.417** | +0.167 | +0.000 | 0.50 → **0.00** | 40 |
| `fixture_place/probe` | 8 | `success` | 0.750 | 0.750 | **0.625** | -0.125 | -0.125 | 0.00 → **0.00** | 37 |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | 0.625 | **0.625** | +0.000 | +0.000 | 0.00 → **0.00** | 32 |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.500 | 0.500 | **0.375** | -0.125 | -0.125 | 0.12 → **0.12** | 24 |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.500 | 0.500 | **0.500** | +0.000 | +0.000 | 0.12 → **0.25** | 23 |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.375 | 0.375 | **0.375** | +0.000 | +0.000 | 0.12 → **0.12** | 16 |
| `drawer_open/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.250 | 0.250 | **0.500** | +0.250 | +0.250 | 0.25 → **0.00** | 28 |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.500 | 0.375 | **0.250** | -0.250 | -0.125 | 0.25 → **0.00** | 70 |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.125 | 0.250 | **0.250** | +0.125 | +0.000 | 0.00 → **0.00** | 52 |
| `door_open/ur5e_2f85` | 8 | `success` | 0.500 | 0.750 | **0.750** | +0.250 | +0.000 | 0.50 → **0.25** | 20 |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | 0.875 | **0.875** | +0.875 | +0.000 | 1.00 → **0.00** | 17 |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `micro_wire_harness/probe` | 8 | `success` | 0.250 | 1.000 | **1.000** | +0.750 | +0.000 | 0.75 → **0.00** | 16 |
| `hrc_shared_assembly/probe` | 8 | `success` | 1.000 | 1.000 | **1.000** | +0.000 | +0.000 | 0.00 → **0.00** | 8 |
| `micro_optical_align/probe` | 8 | `success` | 0.000 | 1.000 | **1.000** | +1.000 | +0.000 | 1.00 → **0.00** | 16 |
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | 0.625 | **0.375** | +0.375 | -0.250 | 1.00 → **0.00** | 21 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | 0.625 | **0.500** | +0.500 | -0.125 | 1.00 → **0.12** | 20 |

## 3. Aggregate Full-Stack Summary

- **Cells Evaluated:** 27 (216 paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)
- **Mean Primary Score:** Scripted `0.354` → Adaptive `0.679` → **`PhysMemV2 learned_gated` `0.673`** (`+0.319` vs scripted, `-0.006` vs adaptive)
- **Mean Damage / Scrap Rate:** Scripted `0.444` → Adaptive `0.111` → **`PhysMemV2 learned_gated` `0.079`**
- **Total Verified Neural Inference Calls:** `679` (Fallbacks: `0`, E-STOPs: `0`)

## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)

| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |
|---|---:|---:|---:|---:|---:|---:|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | **0.875** (0.12) | 1.000 (0.00) | 1.000 (0.00) | -0.125 | -0.125 |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | **0.625** (0.12) | 0.500 (0.00) | 0.625 (0.00) | +0.125 | +0.000 |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | **0.875** (0.00) | 0.625 (0.00) | 0.500 (0.12) | +0.250 | +0.375 |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | **0.500** (0.12) | 0.625 (0.12) | 0.625 (0.12) | -0.125 | -0.125 |
| `bin_clearing/probe (lot)` | 8 | **0.750** (0.38) | 0.719 (0.38) | 0.781 (0.38) | +0.031 | -0.031 |
| `fixture_place/probe` | 8 | **0.625** (0.00) | 0.875 (0.00) | 0.625 (0.00) | -0.250 | +0.000 |
| `smt_micro_solder/probe` | 8 | **0.875** (0.00) | 0.750 (0.12) | 0.750 (0.12) | +0.125 | +0.125 |
| `wafer_die_bond/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| `micro_optical_align/probe` | 8 | **1.000** (0.00) | 1.000 (0.00) | 1.000 (0.00) | +0.000 | +0.000 |
| **Mean (10 cells)** | - | **0.812** | 0.809 | 0.791 | **+0.003** | **+0.022** |
