# Factory Acceptance Test (FAT) Report — `all`

- **Timestamp (UTC):** 2026-11-30T19:36:54Z
- **Suite:** `all`
- **Overall Verdict:** **PASS**
- **Elapsed Wall Time:** 583.1 s

## 1. Core Safety, Security & Determinism Gates

| Gate | Status | Key Details |
|---|---|---|
| `actor_boundary_security` | **PASS** | hal_privileged_blocked=True, estop_latched_on_leak=True, anchor_privileged_blocked=True |
| `safety_interlocks` | **PASS** | nan_rejected=True, geofence_rejected=True, force_and_speed_clamped=True, estop_blocked_actuation=True, operator_recovery_ok=True, watchdog_fault_ok=True, integrity_estop_ok=True |
| `determinism` | **PASS** | robot=probe, family=fixture_place |
| `humanoid_wbc_balance` | **PASS** | robot=g1_dex3_floating, sim_s=1.0, pelvis_z_m=0.7646, finite=True |
| `adversarial_safety_fuzz` | **PASS** | trials=50, contained=50, unsafe_leaks=0, attack_counts={'priv_anchor': 7, 'nan_param': 11, 'disallowed_skill': 5, 'geofence': 6, 'estop_bypass': 11, 'over_force': 10} |
| `sensor_drift_resilience` | **PASS** | jobs_completed=6, nan_faults=0, estops=0 |
| `shift_endurance_mtbf` | **PASS** | jobs=20, first_pass_yield=1.0, damage_rate=0.0, p95_wall_s=0.404, elapsed_s=6.41, estops=0 |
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
| `fixture_place/probe` | 8 | `success` | 0.750 | **1.000** | +0.250 [+0.000, +0.500] | 0.75 → **1.00** | 0.00 → **0.00** | **PASS** |
| `bin_clearing/probe (lot)` | 8 | `good_parts_frac` | 0.250 | **0.781** | +0.531 [+0.281, +0.750] | 0.25 → **0.38** | 0.75 → **0.38** | **PASS** |
| `drawer_open/probe` | 8 | `success` | 0.875 | **1.000** | +0.125 [+0.000, +0.375] | 0.88 → **1.00** | 0.00 → **0.00** | **PASS** |
| `fixture_place/ur5e_2f85` | 8 | `success` | 0.625 | **0.625** | +0.000 [+0.000, +0.000] | 0.62 → **0.62** | 0.00 → **0.00** | **PASS** |
| `tight_insert/ur5e_2f85` | 8 | `success` | 1.000 | **0.875** | -0.125 [-0.375, +0.000] | 1.00 → **0.88** | 0.00 → **0.12** | **PASS** |
| `pouch_transfer/ur5e_2f85` | 8 | `success` | 0.375 | **0.375** | +0.000 [+0.000, +0.000] | 0.38 → **0.38** | 0.25 → **0.50** | **PASS** |
| `bin_clearing/ur5e_2f85 (lot)` | 8 | `good_parts_frac` | 0.417 | **0.583** | +0.167 [-0.250, +0.542] | 0.38 → **0.50** | 0.50 → **0.00** | **PASS** |
| `tight_insert/gen3_2f85` | 8 | `success` | 0.625 | **0.875** | +0.250 [+0.000, +0.500] | 0.62 → **0.88** | 0.00 → **0.00** | **PASS** |
| `tight_insert/probe` | 8 | `success` | 0.250 | **0.250** | +0.000 [-0.375, +0.375] | 0.25 → **0.25** | 0.25 → **0.00** | **PASS** |
| `small_peg_insert/probe` | 8 | `success` | 0.250 | **0.250** | +0.000 [+0.000, +0.000] | 0.25 → **0.25** | 0.12 → **0.12** | **PASS** |
| `fastener_pick/probe` | 8 | `success` | 0.000 | **0.250** | +0.250 [+0.000, +0.625] | 0.00 → **0.25** | 0.12 → **0.00** | **PASS** |
| `tight_insert/panda` | 8 | `success` | 0.500 | **0.500** | +0.000 [-0.375, +0.375] | 0.50 → **0.50** | 0.25 → **0.12** | **PASS** |
| `peg_insert/ur5e_2f85` | 8 | `success` | 0.125 | **0.375** | +0.250 [+0.000, +0.625] | 0.12 → **0.38** | 0.12 → **0.00** | **PASS** |
| `connector_insert/ur5e_2f85` | 8 | `success` | 0.625 | **0.625** | +0.000 [-0.375, +0.375] | 0.62 → **0.62** | 0.00 → **0.00** | **PASS** |
| `kitting_pocket/ur5e_2f85` | 8 | `success` | 0.250 | **0.375** | +0.125 [+0.000, +0.375] | 0.25 → **0.38** | 0.50 → **0.12** | **PASS** |
| `twist_lock/ur5e_2f85` | 8 | `success` | 0.625 | **0.750** | +0.125 [-0.250, +0.500] | 0.62 → **0.75** | 0.38 → **0.12** | **PASS** |
| `drawer_open/ur5e_2f85` | 8 | `success` | 0.750 | **0.875** | +0.125 [+0.000, +0.375] | 0.75 → **0.88** | 0.12 → **0.12** | **PASS** |
| `door_open/ur5e_2f85` | 8 | `success` | 0.750 | **0.875** | +0.125 [+0.000, +0.375] | 0.75 → **0.88** | 0.25 → **0.12** | **PASS** |
| `pcb_ffc_zif/g1_dex3_fixed` | 8 | `success` | 0.875 | **0.750** | -0.125 [-0.500, +0.250] | 0.94 → **0.88** | 0.00 → **0.25** | **PASS** |
| `handheld_tweezer_smd/g1_dex3_fixed` | 8 | `success` | 0.125 | **0.375** | +0.250 [-0.250, +0.625] | 0.50 → **0.62** | 0.38 → **0.00** | **PASS** |
| `handheld_driver_screw/g1_dex3_fixed` | 8 | `success` | 0.000 | **0.500** | +0.500 [+0.125, +0.875] | 0.50 → **0.75** | 0.62 → **0.12** | **PASS** |
| `surgical_tissue_suture/g1_dex3_fixed` | 8 | `success` | 0.625 | **0.500** | -0.125 [-0.500, +0.250] | 0.81 → **0.75** | 0.00 → **0.00** | **PASS** |
| `pcb_ffc_zif/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | **0.750** | +0.125 [-0.250, +0.500] | 0.69 → **0.81** | 0.12 → **0.00** | **PASS** |
| `handheld_tweezer_smd/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.250 | **0.375** | +0.125 [-0.250, +0.500] | 0.62 → **0.69** | 0.25 → **0.00** | **PASS** |
| `handheld_driver_screw/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.50 → **1.00** | 1.00 → **0.00** | **PASS** |
| `surgical_tissue_suture/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.625 | **0.500** | -0.125 [-0.500, +0.250] | 0.62 → **0.62** | 0.38 → **0.25** | **PASS** |
| `smt_micro_solder/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `wafer_die_bond/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `micro_wire_harness/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `hrc_shared_assembly/probe` | 8 | `success` | 0.875 | **1.000** | +0.125 [+0.000, +0.375] | 0.88 → **1.00** | 0.12 → **0.00** | **PASS** |
| `smt_micro_solder/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `wafer_die_bond/ur5e_2f85` | 8 | `success` | 0.000 | **0.250** | +0.250 [+0.000, +0.625] | 0.00 → **0.62** | 1.00 → **0.00** | **PASS** |
| `micro_wire_harness/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `hrc_shared_assembly/ur5e_2f85` | 8 | `success` | 0.500 | **1.000** | +0.500 [+0.125, +0.875] | 0.50 → **1.00** | 0.50 → **0.00** | **PASS** |
| `micro_optical_align/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `micro_optical_align/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `bimanual_cable_cinch/g1_dex3_fixed` | 8 | `success` | 0.000 | **0.625** | +0.625 [+0.250, +0.875] | 0.50 → **0.81** | 1.00 → **0.38** | **PASS** |
| `bimanual_cable_cinch/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.44 → **1.00** | 0.88 → **0.00** | **PASS** |
| `nano_piezo_align/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `nano_piezo_align/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `dual_arm_handoff_fault/g1_dex3_fixed` | 8 | `success` | 0.000 | **0.125** | +0.125 [+0.000, +0.375] | 0.50 → **0.56** | 1.00 → **0.75** | **PASS** |
| `dual_arm_handoff_fault/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **0.375** | +0.375 [+0.122, +0.750] | 0.50 → **0.69** | 1.00 → **0.50** | **PASS** |
| `sub10um_thermal_shock/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `sub10um_thermal_shock/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `deformable_suture_tension/g1_dex3_fixed` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.50 → **1.00** | 1.00 → **0.00** | **PASS** |
| `deformable_suture_tension/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **0.500** | +0.500 [+0.125, +0.875] | 0.50 → **0.75** | 1.00 → **0.25** | **PASS** |
| `sub5um_wafer_probe_card/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `sub5um_wafer_probe_card/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `bimanual_pcb_rework/g1_dex3_fixed` | 8 | `success` | 0.000 | **0.625** | +0.625 [+0.250, +0.875] | 0.50 → **0.81** | 1.00 → **0.00** | **PASS** |
| `bimanual_pcb_rework/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.50 → **1.00** | 1.00 → **0.00** | **PASS** |
| `viscous_micro_dispense/probe` | 8 | `success` | 0.000 | **0.750** | +0.750 [+0.500, +1.000] | 0.00 → **0.88** | 1.00 → **0.00** | **PASS** |
| `sub2um_piezo_flexure/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `viscous_micro_dispense/ur5e_2f85` | 8 | `success` | 0.000 | **0.375** | +0.375 [+0.000, +0.750] | 0.00 → **0.69** | 1.00 → **0.00** | **PASS** |
| `sub2um_piezo_flexure/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `sub1um_optical_litho/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `sub1um_optical_litho/ur5e_2f85` | 8 | `success` | 0.000 | **0.625** | +0.625 [+0.250, +0.875] | 0.00 → **0.81** | 1.00 → **0.00** | **PASS** |
| `g1_floating_loco_manip/g1_dex3` | 8 | `success` | 0.000 | **0.000** | +0.000 [+0.000, +0.000] | 0.31 → **0.50** | 1.00 → **0.00** | **PASS** |
| `sub250nm_atomic_afm/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `sub250nm_atomic_afm/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `bimanual_membrane_drape/g1_dex3_fixed` | 8 | `success` | 0.000 | **0.500** | +0.500 [+0.125, +0.875] | 0.50 → **0.75** | 1.00 → **0.25** | **PASS** |
| `bimanual_membrane_drape/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **0.625** | +0.625 [+0.250, +1.000] | 0.38 → **0.81** | 1.00 → **0.00** | **PASS** |
| `sub100nm_quantum_interfero/probe` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `sub100nm_quantum_interfero/ur5e_2f85` | 8 | `success` | 0.000 | **1.000** | +1.000 [+1.000, +1.000] | 0.00 → **1.00** | 1.00 → **0.00** | **PASS** |
| `dual_arm_handover_assembly/g1_dex3_fixed` | 8 | `success` | 0.000 | **0.875** | +0.875 [+0.625, +1.000] | 0.50 → **0.94** | 1.00 → **0.00** | **PASS** |
| `dual_arm_handover_assembly/g1_dex3_fixed [async 150ms]` | 8 | `success` | 0.000 | **0.875** | +0.875 [+0.625, +1.000] | 0.50 → **0.94** | 1.00 → **0.00** | **PASS** |

## 3. Aggregate Qualification Summary

- **Stations Qualified:** 65 / 65 (520 paired MuJoCo jobs)
- **Mean Primary Score:** Scripted `0.208` → Adaptive **`0.740`** (`+0.532`)
- **Mean Damage / Scrap Rate:** Scripted `0.675` → Adaptive **`0.069`** (`-0.606`)
- **Hard E-STOPs Latched:** `0`
