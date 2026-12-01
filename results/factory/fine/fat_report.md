# Factory Acceptance Test (FAT) Report — `fine`

- **Timestamp (UTC):** 2026-11-28T18:11:21Z
- **Suite:** `fine`
- **Overall Verdict:** **PASS**
- **Elapsed Wall Time:** 470.2 s

## 1. Core Safety, Security & Determinism Gates

| Gate | Status | Key Details |
|---|---|---|
| `actor_boundary_security` | **PASS** | hal_privileged_blocked=True, estop_latched_on_leak=True, anchor_privileged_blocked=True |
| `safety_interlocks` | **PASS** | nan_rejected=True, geofence_rejected=True, force_and_speed_clamped=True, estop_blocked_actuation=True, operator_recovery_ok=True, watchdog_fault_ok=True, integrity_estop_ok=True |
| `determinism` | **PASS** | robot=probe, family=fixture_place |

## 2. Paired Industrial Station Qualification (Adaptive Factory Policy vs. Nominal Scripted)

| Cell | n | Metric | Scripted | Adaptive | Paired Δ [95% CI] | Stage Prog (Scr → Adp) | Damage (Scr → Adp) | Status |
|---|---:|---|---:|---:|---|---:|---:|---|
| `tight_insert/probe` | 10 | `success` | 0.500 | **0.400** | -0.100 [-0.403, +0.200] | 0.50 → **0.40** | 0.40 → **0.30** | **PASS** |
| `small_peg_insert/probe` | 10 | `success` | 0.500 | **0.500** | +0.000 [-0.300, +0.300] | 0.50 → **0.50** | 0.10 → **0.00** | **PASS** |
| `fixture_place/probe` | 10 | `success` | 0.800 | **0.900** | +0.100 [+0.000, +0.300] | 0.80 → **0.90** | 0.10 → **0.00** | **PASS** |
| `drawer_open/probe` | 10 | `success` | 0.800 | **1.000** | +0.200 [+0.000, +0.500] | 0.80 → **1.00** | 0.00 → **0.00** | **PASS** |
| `fastener_pick/probe` | 10 | `success` | 0.300 | **0.400** | +0.100 [+0.000, +0.300] | 0.30 → **0.40** | 0.20 → **0.10** | **PASS** |
| `tight_insert/ur5e_2f85` | 10 | `success` | 0.700 | **0.800** | +0.100 [+0.000, +0.300] | 0.70 → **0.80** | 0.20 → **0.10** | **PASS** |
| `tight_insert/gen3_2f85` | 10 | `success` | 0.900 | **0.900** | +0.000 [+0.000, +0.000] | 0.90 → **0.90** | 0.00 → **0.00** | **PASS** |
| `tight_insert/panda` | 10 | `success` | 0.500 | **0.700** | +0.200 [-0.200, +0.600] | 0.50 → **0.70** | 0.30 → **0.10** | **PASS** |
| `peg_insert/ur5e_2f85` | 10 | `success` | 0.300 | **0.500** | +0.200 [-0.200, +0.600] | 0.30 → **0.50** | 0.00 → **0.00** | **PASS** |
| `connector_insert/ur5e_2f85` | 10 | `success` | 0.700 | **0.800** | +0.100 [+0.000, +0.300] | 0.70 → **0.80** | 0.00 → **0.00** | **PASS** |
| `fixture_place/ur5e_2f85` | 10 | `success` | 0.800 | **0.800** | +0.000 [-0.300, +0.300] | 0.80 → **0.80** | 0.10 → **0.00** | **PASS** |
| `kitting_pocket/ur5e_2f85` | 10 | `success` | 0.100 | **0.600** | +0.500 [+0.200, +0.800] | 0.10 → **0.60** | 0.70 → **0.10** | **PASS** |
| `twist_lock/ur5e_2f85` | 10 | `success` | 0.800 | **0.800** | +0.000 [-0.300, +0.300] | 0.80 → **0.80** | 0.20 → **0.00** | **PASS** |
| `drawer_open/ur5e_2f85` | 10 | `success` | 0.800 | **1.000** | +0.200 [+0.000, +0.500] | 0.80 → **1.00** | 0.00 → **0.00** | **PASS** |
| `door_open/ur5e_2f85` | 10 | `success` | 0.500 | **0.800** | +0.300 [+0.000, +0.600] | 0.50 → **0.80** | 0.50 → **0.20** | **PASS** |

## 3. Aggregate Qualification Summary

- **Stations Qualified:** 15 / 15 (150 paired MuJoCo jobs)
- **Mean Primary Score:** Scripted `0.600` → Adaptive **`0.727`** (`+0.127`)
- **Mean Damage / Scrap Rate:** Scripted `0.187` → Adaptive **`0.060`** (`-0.127`)
- **Hard E-STOPs Latched:** `0`
