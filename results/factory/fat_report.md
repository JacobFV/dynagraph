# Factory Acceptance Test (FAT) Report — `standard`

- **Timestamp (UTC):** 2026-11-28T18:03:05Z
- **Suite:** `standard`
- **Overall Verdict:** **PASS**
- **Elapsed Wall Time:** 143.2 s

## 1. Core Safety, Security & Determinism Gates

| Gate | Status | Key Details |
|---|---|---|
| `actor_boundary_security` | **PASS** | hal_privileged_blocked=True, estop_latched_on_leak=True, anchor_privileged_blocked=True |
| `safety_interlocks` | **PASS** | nan_rejected=True, geofence_rejected=True, force_and_speed_clamped=True, estop_blocked_actuation=True, operator_recovery_ok=True, watchdog_fault_ok=True, integrity_estop_ok=True |
| `determinism` | **PASS** | robot=probe, family=fixture_place |

## 2. Paired Industrial Station Qualification (Adaptive Factory Policy vs. Nominal Scripted)

| Cell | n | Metric | Scripted | Adaptive | Paired Δ [95% CI] | Stage Prog (Scr → Adp) | Damage (Scr → Adp) | Status |
|---|---:|---|---:|---:|---|---:|---:|---|
| `fixture_place/probe` | 8 | `success` | 0.750 | **0.750** | +0.000 [+0.000, +0.000] | 0.75 → **0.75** | 0.00 → **0.00** | **PASS** |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.469 | **0.844** | +0.375 [+0.000, +0.750] | 0.38 → **0.50** | 0.50 → **0.12** | **PASS** |
| `drawer_open/probe` | 8 | `success` | 1.000 | **1.000** | +0.000 [+0.000, +0.000] | 1.00 → **1.00** | 0.00 → **0.00** | **PASS** |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.750 | **0.625** | -0.125 [-0.375, +0.000] | 0.75 → **0.62** | 0.00 → **0.00** | **PASS** |
| `tight_insert/ur5e_2f85` | 8 | `success` | 0.750 | **0.625** | -0.125 [-0.375, +0.000] | 0.75 → **0.62** | 0.12 → **0.25** | **PASS** |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.500 | **0.375** | -0.125 [-0.375, +0.000] | 0.50 → **0.38** | 0.25 → **0.38** | **PASS** |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.125 | **0.458** | +0.333 [+0.000, +0.667] | 0.12 → **0.38** | 0.50 → **0.12** | **PASS** |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.875 | **1.000** | +0.125 [+0.000, +0.375] | 0.88 → **1.00** | 0.12 → **0.00** | **PASS** |

## 3. Aggregate Qualification Summary

- **Stations Qualified:** 8 / 8 (64 paired MuJoCo jobs)
- **Mean Primary Score:** Scripted `0.652` → Adaptive **`0.710`** (`+0.057`)
- **Mean Damage / Scrap Rate:** Scripted `0.188` → Adaptive **`0.109`** (`-0.078`)
- **Hard E-STOPs Latched:** `0`
