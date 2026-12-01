# Factory Acceptance Test (FAT) Report — `tier10`

- **Timestamp (UTC):** 2026-11-30T19:26:39Z
- **Suite:** `tier10`
- **Overall Verdict:** **PASS**
- **Elapsed Wall Time:** 99.7 s

## 1. Core Safety, Security & Determinism Gates

| Gate | Status | Key Details |
|---|---|---|
| `actor_boundary_security` | **PASS** | hal_privileged_blocked=True, estop_latched_on_leak=True, anchor_privileged_blocked=True |
| `safety_interlocks` | **PASS** | nan_rejected=True, geofence_rejected=True, force_and_speed_clamped=True, estop_blocked_actuation=True, operator_recovery_ok=True, watchdog_fault_ok=True, integrity_estop_ok=True |
| `determinism` | **PASS** | robot=probe, family=fixture_place |
| `humanoid_wbc_balance` | **PASS** | robot=g1_dex3_floating, sim_s=1.0, pelvis_z_m=0.7646, finite=True |
| `adversarial_safety_fuzz` | **PASS** | trials=50, contained=50, unsafe_leaks=0, attack_counts={'priv_anchor': 7, 'nan_param': 11, 'disallowed_skill': 5, 'geofence': 6, 'estop_bypass': 11, 'over_force': 10} |
| `sensor_drift_resilience` | **PASS** | jobs_completed=6, nan_faults=0, estops=0 |
| `shift_endurance_mtbf` | **PASS** | jobs=20, first_pass_yield=1.0, damage_rate=0.0, p95_wall_s=0.401, elapsed_s=6.36, estops=0 |
| `ood_midshift_regime_shift` | **PASS** | nominal_yield=1.0, ood_yield=1.0, ood_damage_count=0, estops=0 |
| `replay_and_tamper_security` | **PASS** | tamper_blocked=True, future_packet_blocked=True, corrupted_s1_hints_sanitized=True |
| `byzantine_sensor_chaos` | **PASS** | jobs_completed=4, geofence_blocked=4, nan_faults=0, estops=0 |
| `active_voi_lot_efficiency` | **PASS** | lot_mem_probes=3, no_lot_probes=12, probe_reduction_frac=0.75, lot_mem_yield=0.875, no_lot_yield=0.625, lot_mem_damage=0.0 |
| `multi_fault_self_recovery` | **PASS** | yield=0.75, damage_count=0, geofence_blocked=4, fault_recoveries=1, estops=0 |
| `cross_morphology_fleet_safety` | **PASS** | morphologies_verified=5, morphologies_total=5, estops=0, errors=[] |
| `neural_epistemic_voi` | **PASS** | typed_evpi=0.00022, typed_frac=0.489, typed_voi=-1.41589, typed_crush_sd=1.0092, generic_n_typed=0.0 |

## 2. Paired Industrial Station Qualification (Adaptive Factory Policy vs. Nominal Scripted)

| Cell | n | Metric | Scripted | Adaptive | Paired Δ [95% CI] | Stage Prog (Scr → Adp) | Damage (Scr → Adp) | Status |
|---|---:|---|---:|---:|---|---:|---:|---|
| `sub100nm_quantum_interfero/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `sub100nm_quantum_interfero/ur5e_2f85` | 8 | `success` | 0.000 | **0.875** | +0.875 [+0.625, +1.000] | 0.00 → **0.94** | 1.00 → **0.00** | **PASS** |
| `dual_arm_handover_assembly/g1_dex3_fixed` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.50 → **1.00** | 1.00 → **0.00** | **PASS** |
| `dual_arm_handover_assembly/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.125 | **0.750** | +0.625 [+0.250, +0.878] | 0.56 → **0.88** | 0.88 → **0.12** | **PASS** |

## 3. Aggregate Qualification Summary

- **Stations Qualified:** 4 / 4 (32 paired MuJoCo jobs)
- **Mean Primary Score:** Scripted `0.031` → Adaptive **`0.906`** (`+0.875`)
- **Mean Damage / Scrap Rate:** Scripted `0.969` → Adaptive **`0.031`** (`-0.938`)
- **Hard E-STOPs Latched:** `0`
