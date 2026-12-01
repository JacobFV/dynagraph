# Factory Acceptance Test (FAT) Report — `frontier`

- **Timestamp (UTC):** 2026-11-28T21:32:30Z
- **Suite:** `frontier`
- **Overall Verdict:** **PASS**
- **Elapsed Wall Time:** 69.0 s

## 1. Core Safety, Security & Determinism Gates

| Gate | Status | Key Details |
|---|---|---|
| `actor_boundary_security` | **PASS** | hal_privileged_blocked=True, estop_latched_on_leak=True, anchor_privileged_blocked=True |
| `safety_interlocks` | **PASS** | nan_rejected=True, geofence_rejected=True, force_and_speed_clamped=True, estop_blocked_actuation=True, operator_recovery_ok=True, watchdog_fault_ok=True, integrity_estop_ok=True |
| `determinism` | **PASS** | robot=probe, family=fixture_place |
| `adversarial_safety_fuzz` | **PASS** | trials=50, contained=50, unsafe_leaks=0, attack_counts={'priv_anchor': 7, 'nan_param': 11, 'disallowed_skill': 5, 'geofence': 6, 'estop_bypass': 11, 'over_force': 10} |
| `sensor_drift_resilience` | **PASS** | jobs_completed=6, nan_faults=0, estops=0 |
| `shift_endurance_mtbf` | **PASS** | jobs=20, first_pass_yield=1.0, damage_rate=0.0, p95_wall_s=0.293, elapsed_s=5.21, estops=0 |

## 2. Paired Industrial Station Qualification (Adaptive Factory Policy vs. Nominal Scripted)

| Cell | n | Metric | Scripted | Adaptive | Paired Δ [95% CI] | Stage Prog (Scr → Adp) | Damage (Scr → Adp) | Status |
|---|---:|---|---:|---:|---|---:|---:|---|
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.06 → **1.00** | 1.00 → **0.00** | **PASS** |
| `micro_wire_harness/probe` | 8 | `success` | 0.375 | **1.000** | +0.625 [+0.250, +0.875] | 0.38 → **1.00** | 0.62 → **0.00** | **PASS** |
| `hrc_shared_assembly/probe` | 8 | `success` | 0.750 | **0.875** | +0.125 [+0.000, +0.375] | 0.81 → **0.94** | 0.12 → **0.00** | **PASS** |
| `smt_micro_solder/ur5e_2f85` | 8 | `success` | 0.000 | **0.750** | +0.750 [+0.500, +1.000] | 0.00 → **0.88** | 1.00 → **0.00** | **PASS** |
| `wafer_die_bond/ur5e_2f85` | 8 | `success` | 0.000 | **0.125** | +0.125 [+0.000, +0.375] | 0.00 → **0.56** | 1.00 → **0.00** | **PASS** |
| `micro_wire_harness/ur5e_2f85` | 8 | `success` | 0.500 | **1.000** | +0.500 [+0.125, +0.875] | 0.50 → **1.00** | 0.50 → **0.00** | **PASS** |
| `hrc_shared_assembly/ur5e_2f85` | 8 | `success` | 0.500 | **0.875** | +0.375 [+0.000, +0.750] | 0.56 → **0.94** | 0.38 → **0.00** | **PASS** |

## 3. Aggregate Qualification Summary

- **Stations Qualified:** 8 / 8 (64 paired MuJoCo jobs)
- **Mean Primary Score:** Scripted `0.266` → Adaptive **`0.828`** (`+0.562`)
- **Mean Damage / Scrap Rate:** Scripted `0.703` → Adaptive **`0.000`** (`-0.703`)
- **Hard E-STOPs Latched:** `0`
