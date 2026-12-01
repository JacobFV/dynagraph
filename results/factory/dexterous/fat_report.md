# Factory Acceptance Test (FAT) Report — `dexterous`

- **Timestamp (UTC):** 2026-11-28T18:37:33Z
- **Suite:** `dexterous`
- **Overall Verdict:** **PASS**
- **Elapsed Wall Time:** 81.7 s

## 1. Core Safety, Security & Determinism Gates

| Gate | Status | Key Details |
|---|---|---|
| `actor_boundary_security` | **PASS** | hal_privileged_blocked=True, estop_latched_on_leak=True, anchor_privileged_blocked=True |
| `safety_interlocks` | **PASS** | nan_rejected=True, geofence_rejected=True, force_and_speed_clamped=True, estop_blocked_actuation=True, operator_recovery_ok=True, watchdog_fault_ok=True, integrity_estop_ok=True |
| `determinism` | **PASS** | robot=probe, family=fixture_place |
| `humanoid_wbc_balance` | **PASS** | robot=g1_dex3_floating, sim_s=1.0, pelvis_z_m=0.7646, finite=True |

## 2. Paired Industrial Station Qualification (Adaptive Factory Policy vs. Nominal Scripted)

| Cell | n | Metric | Scripted | Adaptive | Paired Δ [95% CI] | Stage Prog (Scr → Adp) | Damage (Scr → Adp) | Status |
|---|---:|---|---:|---:|---|---:|---:|---|
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.625 | **0.625** | +0.000 [-0.375, +0.375] | 0.81 → **0.75** | 0.25 → **0.12** | **PASS** |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.250 | **0.250** | +0.000 [-0.375, +0.375] | 0.62 → **0.62** | 0.25 → **0.00** | **PASS** |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | **0.750** | +0.750 [+0.500, +1.000] | 0.50 → **0.88** | 0.75 → **0.00** | **PASS** |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.625 | **0.375** | -0.250 [-0.750, +0.500] | 0.75 → **0.50** | 0.12 → **0.38** | **PASS** |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.375 | **0.625** | +0.250 [-0.250, +0.750] | 0.69 → **0.69** | 0.12 → **0.12** | **PASS** |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **0.625** | +0.625 [+0.250, +0.875] | 0.50 → **0.81** | 0.12 → **0.12** | **PASS** |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **0.875** | +0.875 [+0.625, +1.000] | 0.50 → **0.94** | 0.88 → **0.00** | **PASS** |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.375 | **0.500** | +0.125 [-0.250, +0.500] | 0.50 → **0.56** | 0.38 → **0.38** | **PASS** |

## 3. Aggregate Qualification Summary

- **Stations Qualified:** 8 / 8 (64 paired MuJoCo jobs)
- **Mean Primary Score:** Scripted `0.281` → Adaptive **`0.578`** (`+0.297`)
- **Mean Damage / Scrap Rate:** Scripted `0.359` → Adaptive **`0.141`** (`-0.219`)
- **Hard E-STOPs Latched:** `0`
