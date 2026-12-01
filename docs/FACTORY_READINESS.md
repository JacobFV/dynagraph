# Factory Readiness Architecture & Operations Guide

`physmem.factory` wraps dynagraph's typed physical memory, industrial MuJoCo stations, and world-model planners inside a deterministic, safety-supervised workcell runtime designed for hardware-in-the-loop (HIL) validation and factory-floor integration.

> **Honest Scope.** All closed-loop qualification results in this repository run in MuJoCo simulation (and deterministic HIL mock drivers). Physical robot deployment still requires connecting a certified real-time robot driver to `CellDriver`, hardware E-stop wiring (ISO 13849 / ISO 10218), and on-cell calibration.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    MES["MES / SCADA / Operator"] -->|HTTP JSON| API["FactoryAPIServer"]
    DT["Digital Twin / External Sensors"] -->|POST /anchor| MEM
    API --> CELL["FactoryCell Orchestrator"]
    CELL --> POL["FactoryPolicy (Adaptive / Competence-Gated Model)"]
    CELL --> MEM["FactoryMemoryManager (WorldBelief + Bayesian Lot Memory)"]
    CELL --> REG["ModelRegistry (SHA-256 + VAL Competence Gate)"]
    POL --> SAF["SafetySupervisor (Geofence, Force/Speed Caps, FSM, Watchdog)"]
    SAF -->|Validated SkillCall| HAL["CellDriver HAL (SimCellDriver / MockHardwareDriver / Physical Driver)"]
    HAL -->|Actor-Legal ObservationEvents| SAF
    SAF -->|Audited Events| MEM
    CELL --> TEL["TelemetryLogger (JSONL Audit + OEE KPIs)"]
```

### Core Modules (`src/physmem/factory/`)

| Module | Responsibility |
|---|---|
| `config.py` | Declarative YAML/JSON cell configuration (`FactoryCellConfig`, `SafetyEnvelopeConfig`, `PolicyConfig`, `ModelArtifactConfig`, `TelemetryConfig`) with static validation |
| `safety.py` | Finite state machine (`INIT → PREFLIGHT → READY → RUNNING → HOLD / FAULT / ESTOP → RECOVERY`), workspace geofence, NaN/Inf rejection, speed/force/crush clamping, wall-clock watchdog, collision/fault lockout, and actor-boundary E-stop |
| `memory.py` | Wraps `WorldBelief` (`actor_boundary=True`, SE(3)/SE(2) frame chains, provenance, retraction) + conjugate log-normal Bayesian lot crush posterior with JSON snapshot persistence |
| `hal.py` | `CellDriver` protocol with `SimCellDriver` (MuJoCo `StationEnv` + `EnvAdapter`/`LotEnvAdapter`) and `MockHardwareDriver` (MuJoCo-free HIL & fault injection) |
| `registry.py` | Cryptographic SHA-256 checkpoint verification, finite-weight checks, dry-run smoke latency test, validation trust-table gating, and automatic runtime fallback |
| `policy.py` | Actor-legal adaptive cell policy (Bayesian lot crush protection, force-ramp insertion, slip-reactive grip ceilings) + competence-gated `PhysMemV2` residual planner anchored on safe baselines |
| `tactile_s1.py` | Two-timescale System 1 tactile/impedance regulator (`TypedPhysicsEnvelope` → `TypedTactileRegulator`) decoding slow (~0.3 Hz) `PhysMemV2` typed latent beliefs `(z_mu, z_logvar)` into 50–250 Hz reactive force/torque/speed ceilings |
| `telemetry.py` | Append-only JSONL audit logs + OEE/KPI aggregation (First-Pass Yield, Good-Parts Fraction, Scrap/Damage Rate, p50/p95 Cycle Time, Availability, Throughput, 95% bootstrap CIs) |
| `runtime.py` | `FactoryCell` shift/job orchestrator with preflight verification, live step execution, operator E-stop & signed recovery |
| `server.py` | Zero-dependency threaded HTTP/JSON control plane (`GET /health`, `/status`, `/metrics`, `/belief`, `/audit`; `POST /preflight`, `/reset`, `/step`, `/run_job`, `/estop`, `/recover`, `/anchor`) |
| `fat.py` | Automated Factory Acceptance Test (FAT) qualification suite with JSON and Markdown report generation |

---

## 2. Safety State Machine & Interlocks

Every `SkillCall` passes through `SafetySupervisor.validate_call()` **before** reaching the driver, and every `StepOut` passes through `SafetySupervisor.inspect_step()` **after** execution:

- **Hard Rejections (never clamped):**
  - E-stop latched or cell not in `READY`/`RUNNING`
  - Disallowed skill name
  - Non-finite (`NaN`/`Inf`) numeric parameter
  - Absolute world coordinate outside `[workspace_min, workspace_max]`
- **Envelope Clamping (configurable to reject via `clamp_instead_of_reject: false`):**
  - End-effector speed, approach speed, lift speed, press speed bounded by the tighter of cell config and robot `EmbodimentSpec`
  - Grip force bounded by cell ceiling, robot limit, and live lot/entity crush LCB ceiling
  - Insertion/push downward force bounded by `max_down_force_n`
- **Hard E-STOP Triggers (latched until explicit operator identity signs off via `recover(operator=...)`):**
  - Any `ObservationEvent` or external anchor with `Provenance.PRIVILEGED_LABEL` (actor-boundary enforcement)
  - Any physics integrity violation (`integrity_violations > 0`)
  - Operator or API E-stop command (`POST /estop`)
- **Fault Lockouts (`FAULT` state):**
  - Numerical/dynamics instability (`unstable`, `BADQACC`, `ejection`)
  - Step wall-clock watchdog exceeded (`max_step_wall_s`)
  - Collision limit exceeded (`max_collisions_per_episode`)
  - Consecutive skill failures reached (`max_consecutive_faults`)

---

## 3. Quick-Start Operations Runbook

### Pre-Shift Preflight
```bash
physmem factory preflight --config configs/factory_cell.yaml
```

### Run a Production Shift
```bash
physmem factory run --config configs/factory_cell.yaml --jobs 10 --out results/factory/shift.json
```

### Run the Factory Acceptance Test (FAT)
```bash
# Mixed industrial qualification (probe gantry + real MuJoCo arms: UR5e, Gen3)
physmem factory fat --suite standard --seeds 8 --workers 4 --out results/factory

# 15-cell multi-arm Fine Manipulation qualification (UR5e, Gen3, Panda, probe)
physmem factory fat --suite fine --seeds 10 --workers 8 --out results/factory/fine

# 8-cell SOTA 2026 Unitree G1 + dual 7-DoF Dex3-1 Dexterous Humanoid qualification (sync + RoboDyna async 150 ms)
physmem factory fat --suite dexterous --seeds 8 --workers 8 --out results/factory/dexterous

# Fast CI qualification (probe gantry + safety/security/determinism gates)
physmem factory fat --probe-only --seeds 4 --out results/factory
```

### Validate a Neural Model Checkpoint Before Deployment
```bash
physmem factory validate-checkpoint --path <checkpoint.pt> --sha256 <expected_sha256>
```

### Start the MES/SCADA HTTP Control Plane
```bash
physmem factory serve --config configs/factory_cell.yaml --host 127.0.0.1 --port 8080
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Liveness/readiness probe (`200 OK` when healthy, `503` on E-stop/fault) |
| `/status` | `GET` | Cell state, safety summary, driver health, model registry status, KPIs |
| `/metrics` | `GET` | Aggregated shift OEE metrics |
| `/belief` | `GET` | Live `WorldBelief` snapshot, entity/lot crush posteriors, sensor health |
| `/audit` | `GET` | Recent safety supervisor audit log entries |
| `/preflight` | `POST` | Execute pre-shift checks |
| `/reset` | `POST` | Start a new job/lot (`{"seed": 0, "lot_id": "lot-01"}`) |
| `/step` | `POST` | Execute one closed-loop decision + safety + actuation cycle |
| `/run_job` | `POST` | Run a full job to completion |
| `/anchor` | `POST` | Inject calibrated digital-twin / sensor anchor (`403` on `PRIVILEGED_LABEL`) |
| `/estop` | `POST` | Latch emergency stop and command `driver.safe_stop()` |
| `/recover` | `POST` | Clear `FAULT`/`ESTOP` with operator identity (`{"operator": "eng-1", "reason": "..."}`) |

---

## 4. Physical Robot Integration Checklist (Sim-to-Real)

To move a workcell from MuJoCo simulation to physical factory hardware:

1. **Implement `CellDriver`** (`src/physmem/factory/hal.py`) backed by your robot's real-time interface (e.g., UR RTDE, Franka FCI, ROS 2 `ros2_control` + MoveIt/impedance controller).
2. **Hardware Safety Layer:** Treat `SafetySupervisor` as a supervisory software guard only; maintain an independent SIL-3 / PL-e hardware safety PLC, light curtains, and physical E-stop circuit.
3. **Sensor Calibration:** Register calibrated camera/sensor-to-base `Frame3` transforms via `FactoryMemoryManager.register_frame()` and verify wrist F/T gravity compensation and taring at shift start.
4. **HIL Qualification:** Run `FactoryCell` against your driver in dry-run / reduced-speed teach mode, verify all safety interlocks (`_gate_safety_interlocks`), and sign off on the generated `fat_report.md`.
5. **Model Promotion:** Never enable `policy.mode: learned_gated` on a physical cell until the checkpoint passes `validate-checkpoint` (pinned SHA-256) and exceeds `competence_min_auc` on physical-cell validation logs; keep `fallback_on_model_error: true`.

---

## 5. Latest Qualification Snapshot (Simulation / HIL)

### Mixed Industrial Suite (`standard`)
Archived from `physmem factory fat --suite standard --seeds 8 --workers 4 --out results/factory` in [`results/factory/fat_report.md`](../results/factory/fat_report.md) ([JSON](../results/factory/fat_report.json), 143.2 s):

- **Verdict:** **PASS** (3/3 safety/security/determinism gates, 8/8 stations across 64 paired MuJoCo jobs, 0 hard E-STOPs)
- **Mean Primary Score:** Scripted `0.652` → Adaptive **`0.710`** (`+0.057`)
- **Mean Damage / Scrap Rate:** Scripted `0.188` → Adaptive **`0.109`** (`-0.078`, −42% scrap)
- **Lot-Memory & Deformable Highlights:** `bin_clearing/probe (lot)` `0.469 → 0.844` (damage `0.50 → 0.12`), `bin_clearing/ur5e_2f85 (lot)` `0.125 → 0.458` (damage `0.50 → 0.12`), `tight_insert/gen3_2f85` `0.875 → 1.000` (damage `0.12 → 0.00`), `pouch_transfer/ur5e_2f85` lifted `0.250 → 0.375`

### Fine Manipulation Suite (`fine`, 15 cells × 10 seeds across 4 robots)
Archived from `physmem factory fat --suite fine --seeds 10 --workers 6 --out results/factory/fine` in [`results/factory/fine/fat_report.md`](../results/factory/fine/fat_report.md) ([JSON](../results/factory/fine/fat_report.json), 470.2 s):

- **Verdict:** **PASS** (3/3 core gates, **15/15 stations** across **150 paired MuJoCo jobs**, 0 hard E-STOPs)
- **Mean Primary Score:** Scripted `0.600` → Adaptive **`0.727`** (`+0.127`, +21% relative)
- **Mean Damage / Scrap Rate:** Scripted `0.187` → Adaptive **`0.060`** (`-0.127`, −68% scrap; 10/15 cells at `0.00` damage)
- **Standout Fine-Motor Cells:** `drawer_open/probe` & `drawer_open/ur5e_2f85` `1.000` (`0.00` dmg), `fixture_place/probe` `0.900`, `tight_insert/gen3_2f85` `0.900`, `tight_insert/ur5e_2f85` `0.800`, `connector_insert/ur5e_2f85` `0.800`, `fixture_place/ur5e_2f85` `0.800` (`0.00` dmg), `twist_lock/ur5e_2f85` `0.800` (`0.00` dmg), `door_open/ur5e_2f85` `0.500 → 0.800`, `kitting_pocket/ur5e_2f85` `0.100 → 0.600` (`+0.500 [+0.200, +0.800]`, dmg `0.70 → 0.10`)

### SOTA 2026 Dexterous Humanoid Suite (`dexterous`, Unitree G1 + Dual 7-DoF Dex3-1, Sync + RoboDyna Async 150 ms)
Archived from `physmem factory fat --suite dexterous --seeds 8 --workers 8 --out results/factory/dexterous` in [`results/factory/dexterous/fat_report.md`](../results/factory/dexterous/fat_report.md) ([JSON](../results/factory/dexterous/fat_report.json)); full Nov 2026 frontier analysis in [`docs/SOTA_2026_DEXTEROUS.md`](SOTA_2026_DEXTEROUS.md):

- **Verdict:** **PASS** (4/4 core gates including floating-base `humanoid_wbc_balance` `pelvis_z = 0.7646 m`, **8/8 stations** across **64 paired MuJoCo jobs**, **0 hard E-STOPs**, elapsed `81.7 s`)
- **Mean Primary Score:** Scripted `0.234` → Adaptive **`0.578`** (`+0.344`, 2.47× yield), mean damage **`0.141`**
- **Highlights:** `handheld_driver_screw` `0.000 → 0.750` (sync, `0.00` strip dmg) & `0.000 → 0.875` (async 150 ms, `0.00` strip dmg); `handheld_tweezer_smd [async 150ms]` `0.000 → 0.625` (`+0.625`, `0.12` dmg); `pcb_ffc_zif` `0.625` (sync & async, dmg `0.12`); `surgical_tissue_suture` `0.500` async.

### Full-Stack Learned `PhysMemV2` Typed-Memory Qualification (`v3` & `v4` with Recurrent Belief Refinement `n_refine=2`)
Trained on NVIDIA GB10 GPU (`bfloat16` AMP, 3-seed `PhysMemV2(variant='typed', phys=True)` ensemble + compute-matched `generic` & `nomem` 3-way ablation, schema `physmem-v2-model-6`: 17 skills, 13 typed latent slots, 32 channels including 6 continuous per-finger tactile normal/shear/slip streams, 28 physics margins) and verified via `ModelRegistry` (SHA-256 + dual-tier VAL trust table):

- **Round 3 (`v3`, `n_refine=0`, `5.44M` params/model, 16 cells × 8 seeds = 128 paired TEST jobs)** in [`results/factory/learned_v3/fullstack_report.md`](../results/factory/learned_v3/fullstack_report.md):
  - **15 / 15 families (100%) FULL trusted** (`AUC >= 0.72`).
  - **Mean Primary Score:** Scripted `0.441` → Adaptive `0.661` → **`PhysMemV2` v3 `0.694`** (`+0.253` vs scripted, **`+0.033` ahead of adaptive**). Mean damage **`0.109`** (−68% vs scripted `0.344`, −22% vs adaptive `0.141`).
  - **Unitree G1 Dex3-1 8-cell Mean:** **`0.766`** (2.58× scripted `0.297`), hitting **`1.000` (`0.00` dmg)** on `pcb_ffc_zif` sync & `handheld_driver_screw [async 150ms]`, **`0.875`** on `handheld_driver_screw` sync, **`0.750` (`0.00` dmg)** on `handheld_tweezer_smd [async 150ms]`, **383 neural calls, 0 fallbacks, 0 E-STOPs**.
- **Round 4 (`v4`, `BeliefRefiner (n_refine=2)` True Recurrent Belief Refinement, `6.20M` params/model, expanded 20 cells × 8 seeds = 160 paired TEST jobs + 6-cell Closed-Loop 3-Way Ablation)** in [`results/factory/learned_v4/fullstack_report.md`](../results/factory/learned_v4/fullstack_report.md):
  - **Offline VAL Peaks:** `kitting_pocket` `0.909` (Damage AUC **`0.984`**), `handheld_tweezer_smd` Damage AUC **`0.975`**, `handheld_driver_screw` Damage AUC **`0.964`**, `pouch_transfer` `0.965` (Damage AUC `0.944`), `bin_clearing` `0.949` (Damage AUC `0.944`, Prog RMSE `0.132`), `door_open` Damage AUC `0.926` (`S1-guard` tier active!).
  - **20-Cell Held-Out TEST Aggregate:** Scripted `0.416` → Adaptive `0.610` → **`PhysMemV2` v4 `0.618`** (`+0.202` vs scripted, `+0.008` vs adaptive), damage **`0.125`** (−60% vs scripted `0.312`), lifting `handheld_tweezer_smd [async 150ms]` to **`0.875` (`0.00` dmg, `+0.250` vs adaptive)** and deformable `pouch_transfer/ur5e_2f85` to **`0.375` (`0.00` dmg, `+0.125` vs adaptive)**.
  - **Head-to-Head Closed-Loop Held-Out TEST 3-Way Ablation (6 cells, identical seeds):**
    - **`Typed + BeliefRefiner (n_refine=2)`: `0.802`** vs **`Generic`: `0.745` (`+0.057`)** vs **`NoMem`: `0.734` (`+0.068`)**!
    - Largest closed-loop wins for Typed Physical Memory: `handheld_tweezer_smd [async 150ms]` **`0.875` vs `0.625` Generic / `0.500` NoMem (`0.00` dmg)**, `fixture_place/probe` **`0.875` vs `0.625` / `0.625`**, `bin_clearing/probe (lot)` **`0.812` vs `0.719` / `0.781`**.
- **Round 6 (`v6`, Tier-2 2027 100 µm SMT/Wafer + Micro-Harness + ISO/TS 15066 HRC Safety, `schema physmem-v2-model-7`, `21` skills, `32` physics margins, `7.82M` params/model, `n_refine=2`, 24 cells × 8 seeds = 192 paired TEST jobs)** in [`results/factory/learned_v6/fullstack_report.md`](../results/factory/learned_v6/fullstack_report.md) (see [`docs/FRONTIER_2027_BENCHMARKS.md`](FRONTIER_2027_BENCHMARKS.md)):
  - **19 / 19 task families (100%) FULL trusted** (`VAL AUC >= 0.72`), including `micro_wire_harness` `0.993` (dmg `0.983`), `wafer_die_bond` `0.971` (dmg **`1.000`**), `smt_micro_solder` `0.890` (dmg `0.925`), `hrc_shared_assembly` `0.809`, `handheld_tweezer_smd` dmg **`1.000`**, `handheld_driver_screw` dmg `0.973`.
  - **24-Cell Held-Out TEST Aggregate:** Scripted `0.398` → Adaptive `0.670` → **`PhysMemV2` v6 `0.670`** (`+0.271` vs scripted), achieving an **all-time low `0.088` damage/scrap rate** (−76.4% vs scripted `0.375`, −26.1% vs adaptive `0.120`), **632 verified neural inference calls, 0 fallbacks, 0 hard E-STOPs**.
  - **Standouts:** Deformable `pouch_transfer/ur5e_2f85` doubled to **`0.500` (`0.00` dmg, `+0.250` vs adaptive)**; `smt_micro_solder/probe` **`0.875` (`0.00` dmg, beats `Generic`/`NoMem` `0.750`)**; `handheld_tweezer_smd [async 150ms]` **`0.875` (`0.00` dmg, beats `Generic` `0.750` / `NoMem` `0.625`)**; `handheld_driver_screw [async 150ms]`, `micro_wire_harness/probe`, `hrc_shared_assembly/probe`, and `drawer_open/probe` all **`1.000` (`0.00` dmg)**.

### Tier-2 2027 Frontier & Adversarial Reliability FAT (`frontier`, 8 cells × 8 seeds + 3 Stress Gates)
Archived from `physmem factory fat --suite frontier --seeds 8 --workers 8 --out results/factory/frontier` in [`results/factory/frontier/fat_report.md`](../results/factory/frontier/fat_report.md) ([JSON](../results/factory/frontier/fat_report.json), 69.0 s):
- **Verdict:** **PASS** (**6/6** core + adversarial + drift + endurance gates PASS, **8/8** stations PASS, **0** hard E-STOPs)
- **Stress Gates:** `adversarial_safety_fuzz` **50/50 contained (0 leaks)**; `sensor_drift_resilience` **6/6 jobs (0 NaN, 0 E-STOPs)**; `shift_endurance_mtbf` **20/20 = 100% yield on 100 µm SMT soldering (0.0% dmg, p95 = 0.293 s)**.
- **Mean Primary Score:** Scripted `0.266` → Adaptive **`0.828`** (`+0.562`), Damage **`0.703` → `0.000`** (zero scrap across all 64 paired jobs).

### Tier-3 2027 Ultra-Frontier FAT (`tier3`, 50 µm Photonics + Bimanual G1 Cable Cinch + 9 Gates) & 21-Family `PhysMemV2` v7
Archived in [`results/factory/tier3/fat_report.md`](../results/factory/tier3/fat_report.md) (35.4 s) and [`results/factory/learned_v7/fullstack_report.md`](../results/factory/learned_v7/fullstack_report.md):
- **Tier-3 FAT Verdict:** **PASS** (**9/9** gates including `ood_midshift_regime_shift` `1.0 / 1.0` yield `0` dmg and `replay_and_tamper_security` PASS; **4/4** stations: mean primary `0.000 → 0.812`, damage `1.000 → 0.156`, **`1.000` (`0.00` cracks)** at **50 µm** on `micro_optical_align` across **both** `probe` and `ur5e_2f85`).
- **`PhysMemV2` v7 (`schema physmem-v2-model-8`, `23` skills, `34` physics margins, `7.82M` params/model, `n_refine=2`, 27 cells × 8 seeds = 216 paired TEST jobs):**
  - **20/21 FULL trusted + 1 S1-guard (`door_open` dmg `0.930`)** — `micro_optical_align` **`1.000 / 1.000`**, `wafer_die_bond` **`0.994 / 1.000`**, `smt_micro_solder` **`0.869 / 0.983`**, `bimanual_cable_cinch` **`0.939 / 0.884`**.
  - **27-Cell Held-Out TEST Aggregate:** Scripted `0.354` → Adaptive `0.679` → **`PhysMemV2` v7 `0.673`** (`+0.319` vs scripted), **all-time low `0.079` (`7.87%`) damage/scrap rate** (−82.3% vs scripted, −29.2% vs adaptive), **679 verified neural calls, 0 fallbacks, 0 hard E-STOPs**, hitting **`1.000` (`0.00` dmg)** on `micro_optical_align/probe` (50 µm), `wafer_die_bond/probe` (100 µm), `micro_wire_harness/probe`, `hrc_shared_assembly/probe`, `drawer_open/probe`, and `handheld_driver_screw [async 150ms]`, plus all-time records on `surgical_tissue_suture/g1_dex3_fixed` (**`0.750`**, `+0.125` vs adaptive) and `pouch_transfer/ur5e_2f85` (**`0.500`**, `+0.250` vs adaptive).
  - **10-Cell Closed-Loop 3-Way Ablation:** **`Typed + BeliefRefiner (n_refine=2)` `0.812`** > **`Generic` `0.809`** > **`NoMem` `0.791`**.

### Tier-4 2027 Autonomous Frontier FAT (`tier4`, 25 µm Thermal-Drift MEMS + Bimanual G1 Blackout Handoff + 10 Gates) & 23-Family `PhysMemV2` v8
Archived in [`results/factory/tier4/fat_report.md`](../results/factory/tier4/fat_report.md) (38.6 s) and [`results/factory/learned_v8/fullstack_report.md`](../results/factory/learned_v8/fullstack_report.md):
- **Tier-4 FAT Verdict:** **PASS** (**10/10** gates including `byzantine_sensor_chaos` PASS; **4/4** stations: mean primary `0.000 → 0.438`, **mean damage `1.000 → 0.000` (`-1.000`, zero scrap across all 32 paired jobs)**).
- **`PhysMemV2` v8 (`schema physmem-v2-model-9`, `25` skills, `36` physics margins, `7.83M` params/model, `n_refine=2`, 30 cells × 8 seeds = 240 paired TEST jobs):**
  - **22/23 FULL trusted + 1 S1-guard (`door_open` dmg `0.931`)** — `dual_arm_handoff_fault` **`0.916 / 0.996`**, `nano_piezo_align` **`0.775 / 1.000`**, `micro_optical_align` **`1.000 / 1.000`**, `wafer_die_bond` **`0.994 / 1.000`**.
  - **30-Cell Held-Out TEST Aggregate:** Scripted `0.319` → Adaptive `0.640` → **`PhysMemV2` v8 `0.631`** (`+0.312` vs scripted), setting a **new all-time low `0.071` (`7.08%`) damage/scrap rate** (−85.8% vs scripted `0.500`, −29.2% vs adaptive `0.100`), **748 verified neural calls, 0 fallbacks, 0 hard E-STOPs**.
- **`PhysMemV2` v9 (Flagship 23-Family Foundation Model: `11.65M` params/model, `d=320`, `n_refine=3` 3-Pass Recurrent Belief Refinement, `11.7k` On-Policy DAgger Rows)** in [`results/factory/learned_v9/fullstack_report.md`](../results/factory/learned_v9/fullstack_report.md):
  - **22/23 FULL trusted + 1 S1-guard (`door_open` dmg `0.919`)**, Typed Brier beating Generic on **16/23** families (`hrc_shared_assembly` `1.000`, `micro_optical_align` `1.000/1.000`, `wafer_die_bond` `0.996/1.000` with silicon fracture recovery **`r = 0.930`**, `smt_micro_solder` `0.910/0.985`, `dual_arm_handoff_fault` `0.928/0.941`, `bimanual_cable_cinch` `0.934`).
  - **30-Cell Held-Out TEST Aggregate (240 paired jobs):** Scripted `0.319` → Adaptive `0.640` → **`PhysMemV2` v9 `0.647`** (**`+0.329` vs scripted**, **`+0.007` ahead of adaptive!**), mean damage **`0.075`** (−85.0% vs scripted, −25.0% vs adaptive), **`748` verified neural calls, `0` fallbacks, `0` hard E-STOPs**.
  - **12-Cell Closed-Loop Held-Out TEST 3-Way Ablation:** **`Typed + BeliefRefiner (n_refine=3)` `0.729`** > **`NoMem` `0.721` (`+0.008`)** > **`Generic` `0.695` (`+0.034`)** — beating scripted, adaptive, generic, and nomem simultaneously across the full 23-family stack.

### Tier-5 2027 Sub-10 µm Thermal-Shock & Surgical Suture FAT (`tier5`, 11 Gates) & 25-Family `PhysMemV2` v10 (`100%` Full Trust)
Archived in [`results/factory/tier5/fat_report.md`](../results/factory/tier5/fat_report.md) (55.8 s) and [`results/factory/learned_v10/fullstack_report.md`](../results/factory/learned_v10/fullstack_report.md):
- **Tier-5 FAT Verdict:** **PASS** (**11/11** gates including `active_voi_lot_efficiency` `75.0%` probe reduction & `0.875` vs `0.625` yield at `0.000` dmg; **4/4** stations: mean primary `0.000 → 0.875`, damage `1.000 → 0.062`, hitting **`1.000` (`0.00` cracks)** at **10 µm** on BOTH `probe` and `ur5e_2f85`).
- **`PhysMemV2` v10 (`schema physmem-v2-model-10`, `27` skills, `38` physics margins, `11.65M` params/model, `d=320`, `n_refine=3`, 33 cells × 8 seeds = 264 paired TEST jobs across ALL 25 families):**
  - **25 / 25 task families (`100%`) FULL trusted (`VAL AUC >= 0.72`)** — `sub10um_thermal_shock` **`1.000 / 1.000`**, `micro_optical_align` **`1.000 / 1.000`**, `wafer_die_bond` **`0.991 / 1.000`**, `micro_wire_harness` **`0.988 / 0.983`**, `hrc_shared_assembly` **`0.984`**, `deformable_suture_tension` **`0.952 / 0.909`**, `bimanual_cable_cinch` **`0.947 / 0.887`**, `dual_arm_handoff_fault` **`0.937 / 1.000`**.
  - **33-Cell Held-Out TEST Aggregate (`264` paired jobs):** Scripted `0.290` → Adaptive `0.657` → **`PhysMemV2` v10 `0.659`** (`+0.370` vs scripted, **`+0.002` ahead of adaptive**), setting a **new all-time low `0.068` (`6.82%`) damage/scrap rate** (−87.5% vs scripted `0.545`, −25.0% vs adaptive `0.091`), **`801` verified neural calls, `0` fallbacks, `0` hard E-STOPs**.
  - **14-Cell Closed-Loop Held-Out TEST 3-Way Ablation:** **`Typed + BeliefRefiner (n_refine=3)` `0.748`** > **`NoMem` `0.732` (`+0.016`)** > **`Generic` `0.703` (`+0.045`)**.

### Tier-6 2027 Sub-5 µm Wafer Probe-Card, Bimanual G1 Thermal PCB Rework (`tier6`, 12 Gates) & 27-Family `PhysMemV2` v11
Archived in [`results/factory/tier6/fat_report.md`](../results/factory/tier6/fat_report.md) (53.7 s) and [`results/factory/learned_v11/fullstack_report.md`](../results/factory/learned_v11/fullstack_report.md):
- **Tier-6 FAT Verdict:** **PASS** (**12/12** gates including `multi_fault_self_recovery` `yield=0.750`, `0` dmg, `4/4` geofence blocks, `1` clean fault recovery; **4/4** stations: mean primary `0.000 → 0.844`, damage `1.000 → 0.156`, hitting **`1.000` (`0.00` crushes)** at **`5 µm`** on BOTH `probe` and `ur5e_2f85`).
- **`PhysMemV2` v11 (`schema physmem-v2-model-11`, `29` skills, `40` physics margins, `11.66M` params/model, `d=320`, `n_refine=3`, 36 cells × 8 seeds = 288 paired TEST jobs across ALL 27 families):**
  - **25 / 27 FULL trusted + 2 S1-guard (`door_open`, `nano_piezo_align`)** — `sub5um_wafer_probe_card` **`0.996 / 1.000`**, `bimanual_pcb_rework` **`0.980`**, `sub10um_thermal_shock` **`1.000 / 1.000`**, `micro_optical_align` **`1.000 / 1.000`**.
  - **36-Cell Held-Out TEST Aggregate (`288` paired jobs):** Scripted `0.266` → Adaptive `0.655` → `PhysMemV2` v11 `0.644` (`+0.379` vs scripted), damage **`0.083`** (−85.7% vs scripted, −20.0% vs adaptive), **`872` neural calls, `0` hard E-STOPs**.
  - **Record 16-Cell Closed-Loop Held-Out TEST 3-Way Ablation:** **`Typed + BeliefRefiner (n_refine=3)` `0.744`** > **`Generic` `0.697` (`+0.047`)** > **`NoMem` `0.689` (`+0.055`)**, led by `deformable_suture_tension [async 150ms]` (**`0.750` (`0.00` dmg) vs `0.125` (`0.50` dmg) Generic/NoMem**).


### Tier-7 2027 Sub-2 µm Piezo-Flexure, Non-Newtonian Micro-Dispensing (`tier7`, 13 Gates), 29-Family `PhysMemV2` v12 (`100%` Full Trust) & Unified `--suite all` Certification (`54/54` PASS)
Archived in [`results/factory/tier7/fat_report.md`](../results/factory/tier7/fat_report.md) (71.2 s), [`results/factory/learned_v12/fullstack_report.md`](../results/factory/learned_v12/fullstack_report.md), and [`results/factory/all/fat_report.md`](../results/factory/all/fat_report.md) (849.6 s):
- **Tier-7 FAT Verdict:** **PASS** (**13/13** gates including `cross_morphology_fleet_safety` verifying 5 additional robot morphologies `aloha`, `tidybot`, `ur5e_suction`, `z1`, `gantry_vacuum` with `0` E-STOPs; **4/4** stations: mean primary `0.000 → 0.844`, **`0.000` scrap across all 32 jobs**, hitting **`1.000` (`0.00` cracks)** at **`2 µm`** on BOTH `probe` and `ur5e_2f85`).
- **`PhysMemV2` v12 (`schema physmem-v2-model-12`, `31` skills, `42` physics margins, `11.67M` params/model, `d=320`, `n_refine=3`, Pareto-Safe Epistemic MPC, 38 cells × 8 seeds = 304 paired TEST jobs across ALL 29 families):**
  - **29 / 29 task families (`100%`) FULL trusted (`VAL AUC >= 0.72`)** — `sub2um_piezo_flexure` **`1.000 / 1.000`**, `sub10um_thermal_shock` **`1.000 / 1.000`**, `nano_piezo_align` **`1.000 / 1.000`**, `micro_optical_align` **`1.000 / 1.000`**, `sub5um_wafer_probe_card` **`0.979 / 1.000`**, `viscous_micro_dispense` **`0.923 / 1.000`**.
  - **38-Cell Held-Out TEST Aggregate (`304` paired jobs):** Scripted `0.252` → Adaptive `0.696` → **`PhysMemV2` v12 `0.696`** (`+0.444` vs scripted = `2.77×`), damage **`0.095`** (−84.2% vs scripted `0.605`, −19.4% vs adaptive `0.118`), **`882` verified neural calls, `0` fallbacks, `0` hard E-STOPs**.
  - **18-Cell Closed-Loop 3-Way Ablation:** **`Typed (n_refine=3)` `0.814`** > **`NoMem` `0.812`** > **`Generic` `0.809`** (new all-time high).
- **Unified Full-Stack `--suite all` FAT (`results/factory/all/fat_report.md`, 849.6 s):** **PASS** (**13/13** gates + **54/54** stations across **432 paired MuJoCo jobs** from `standard` through `tier7`, mean primary `0.251 → 0.734` (`+0.483`), damage `0.609 → 0.079` (`-87.0%`), **`0` Hard E-STOPs**).


### Tier-8 2027 800 nm Optical Lithography, Floating-Base G1 WBC (`tier8`, 14 Gates), 31-Family `PhysMemV2` v13 & Zero-Shot Unseen-Robot Transfer
Archived in [`results/factory/tier8/fat_report.md`](../results/factory/tier8/fat_report.md) (250.2 s) and [`results/factory/learned_v13/fullstack_report.md`](../results/factory/learned_v13/fullstack_report.md):
- **Tier-8 FAT Verdict:** **PASS** (**14/14** gates including Gate #14 `neural_epistemic_voi` verifying 2-step EVPI × `info`-head VOI planning; **3/3** stations: mean primary `0.000 → 0.708`, **`0.000` scrap across all 24 jobs**, hitting **`1.000` on `probe`** and **`0.875` on 6-DoF `ur5e_2f85`** at **`800 nm`** under hysteresis + thermal drift + harmonic floor vibration).
- **`PhysMemV2` v13 (`schema physmem-v2-model-13`, `33` skills, `44` physics margins, `11.67M` params/model, `d=320`, `n_refine=3`, 40 cells × 8 seeds = 320 paired TEST jobs across ALL 31 families):**
  - **29 / 31 FULL trusted + 1 S1-guard (`door_open` dmg `0.892`)** — `sub1um_optical_litho` **`1.000`**, `g1_floating_loco_manip` dmg **`0.947`**.
  - **40-Cell Held-Out TEST Aggregate (`320` paired jobs):** Scripted `0.239` → Adaptive `0.671` → **`PhysMemV2` v13 `0.674`** (`+0.435` vs scripted = `2.82×`, **`+0.004` ahead of adaptive**), scrap **`0.094`** (−85.0% vs scripted, −16.6% vs adaptive), **`925` verified neural calls, `0` Hard E-STOPs**.
  - **Zero-Shot Unseen-Robot Transfer (`94` calls, `0` fallbacks, `0` E-STOPs):** **`sub1um_optical_litho/panda` `0.625`** (`+0.625` vs scripted, **`+0.125` ahead of adaptive!**), **`drawer_open/tidybot` `0.875`** (`0.00` dmg, 100% unseen mobile manipulator), **`drawer_open/z1` `0.500`** (`0.00` dmg, 100% unseen 6-DoF arm), `fixture_place/panda` `0.625` (`0.00` dmg).
- **`PhysMemV2` v14 Pareto-VOI (On-Policy DAgger + Tightened Pareto-VOI MPC, `results/factory/learned_v14_pareto/fullstack_report.md`):**
  - **`30 / 31` FULL trusted** (`sub2um_piezo_flexure`/`sub10um_thermal_shock`/`nano_piezo_align`/`micro_optical_align` `1.000/1.000`, `sub1um_optical_litho` `0.997/1.000`, `g1_floating_loco_manip` `0.938/0.911`, `door_open` `0.726` FULL).
  - **40-Cell Held-Out TEST (`320` jobs):** Scripted `0.239` → Adaptive `0.674` → **`PhysMemV2` v14 Pareto-VOI `0.678`** (`+0.439` vs scripted = `2.84×`, **`+0.005` ahead of adaptive**), scrap **`10.0%`**, **`925` calls, `0` fallbacks, `0` Hard E-STOPs**, hitting **`1.000` (`0.00` dmg) on 12 frontier cells** including `800 nm`, `2 µm`, `5 µm`, `10 µm`, `25 µm`, `50 µm`, `100 µm`, and `viscous_micro_dispense` (`+0.125` vs adp).
  - **20-Cell Closed-Loop 3-Way Ablation:** **`Typed (n_refine=3)` `0.805`** > **`Generic` `0.772` (`+0.033`)** > **`NoMem` `0.772` (`+0.033`)**.
  - **Record Zero-Shot Unseen-Robot Transfer (`0.688` mean, `+0.031` ahead of adaptive, `0` fallbacks):** **`sub1um_optical_litho/panda` `0.750`** (`+0.250` ahead of adaptive!), `drawer_open/tidybot` `0.875`, `drawer_open/z1` `0.500`, `fixture_place/panda` `0.625` (`0.00` dmg).


### Tier-9 2027 250 nm Atomic-Force Tip Lock, Bimanual Compliant Membrane (`tier9`, 14 Gates) & 33-Family `PhysMemV2` v15 (`3.06×` Over Scripted, `+0.045` 22-Cell Typed Lead)
Archived in [`results/factory/tier9/fat_report.md`](../results/factory/tier9/fat_report.md) (77.9 s) and [`results/factory/learned_v15/fullstack_report.md`](../results/factory/learned_v15/fullstack_report.md):
- **Tier-9 FAT Verdict:** **PASS** (**14/14** gates + **4/4** stations: mean primary `0.000 → 0.844`, scrap `1.000 → 0.031`, hitting **`1.000` (`0.00` tip breaks)** at **`250 nm`** on BOTH `probe` and 6-DoF `ur5e_2f85`, and `0.750` sync / `0.625` async on G1 `bimanual_membrane_drape`).
- **`PhysMemV2` v15 (`schema physmem-v2-model-14`, `35` skills, `46` physics margins, `11.68M` params/model, `d=320`, `n_refine=3`, 43 cells × 8 seeds = 344 paired TEST jobs across ALL 33 families):**
  - **`32 / 33` FULL trusted + `1` S1-guard (`door_open` dmg `0.863`) = 0 untrusted families** (`sub250nm_atomic_afm` `1.000/1.000`, `sub1um_optical_litho` `1.000`, `sub2um_piezo_flexure` `1.000/1.000`, `g1_floating_loco_manip` `0.923/1.000`, `bimanual_membrane_drape` `0.846/0.908`, `twist_lock` `0.862`).
  - **43-Cell Held-Out TEST (`344` paired jobs):** Scripted `0.222` → Adaptive `0.682` → **`PhysMemV2` v15 `0.681`** (`+0.459` vs scripted = **`3.06×`**), scrap **`9.3%`** (−85.7% vs scripted, −18.0% vs adaptive), **`983` verified calls, `0` fallbacks, `0` Hard E-STOPs**.
  - **22-Cell Closed-Loop 3-Way Ablation (`176` paired jobs):** **`Typed (n_refine=3)` `0.801`** > **`NoMem` `0.759` (`+0.043`)** > **`Generic` `0.756` (`+0.045`)**.
- **Unified `--suite all` Full-Stack Certification (`results/factory/all_tier9/fat_report.md`, 408.5 s):** **PASS** (**14/14** gates + **61/61** stations across **488 paired MuJoCo jobs** from `standard` through `tier9`, mean primary `0.222 → 0.727` (`+0.505`, `3.27×`), damage `0.654 → 0.074` (`-88.7%`), **`0` Hard E-STOPs**; full repo `pytest`: `295 passed, 8 skipped`).



### Tier-10 2027 100 nm Quantum Optical Cavity (`3,500×` Finer Than Vision), Coordinated Dual-Arm Physical-Memory Handover (`tier10`, 14 Gates), `PhysMemV2` v16 & Unified `65 / 65` Certification
Archived in [`results/factory/tier10/fat_report.md`](../results/factory/tier10/fat_report.md) (99.7 s), [`results/factory/learned_v16/fullstack_report.md`](../results/factory/learned_v16/fullstack_report.md), and [`results/factory/all_tier10/fat_report.md`](../results/factory/all_tier10/fat_report.md) (583.1 s):
- **Tier-10 FAT Verdict:** **PASS** (**14/14** gates + **4/4** stations: mean primary `0.031 → 0.906` (`+0.875`), scrap `96.9% → 3.1%` (−96.8%), hitting **`1.000` on `probe`** (`3.3–13.3 nm`) and **`0.875–1.000` on 6-DoF `ur5e_2f85`** (`5.0–20.4 nm`, `0.00` sapphire mirror breaks) at **`100 nm`** via a 100 Hz 3-sample RLS quadratic-harmonic predictor + PI-lead servo, and **`1.000` sync / `0.750–0.875` async** on G1 `dual_arm_handover_assembly`).
- **`PhysMemV2` v16 (`schema physmem-v2-model-14`, `11.68M` params/model, `d=320`, `n_refine=3`, 6,500 steps on deadlock-proof on-policy DAgger `fullstack_v16`, 43 cells × 8 seeds = 344 paired TEST jobs):**
  - **`32 / 33` FULL trusted + `1` S1-guard (`door_open` dmg `0.909`) = 0 untrusted families** (`sub2um` `1.000/1.000`, `sub250nm` `0.999/1.000`, `micro_optical` `0.997/1.000`, `sub10um` `0.992/1.000`, `sub1um` `0.987/1.000`, `bimanual_membrane_drape` `0.922/0.864`).
  - **43-Cell Held-Out TEST (`344` jobs):** Scripted `0.222` → Adaptive `0.682` → **`PhysMemV2` v16 `0.679`** (`3.05×` over scripted), scrap **`9.9%`**, **`983` verified calls, `0` fallbacks, `0` Hard E-STOPs** (`pouch_transfer` `0.500` `+0.250` vs adp; `viscous_micro_dispense` `1.000` `+0.125` vs adp; `handheld_driver_screw [async]` `1.000` `+0.125` vs adp).
  - **22-Cell Closed-Loop 3-Way Ablation (`176` jobs):** **`Typed (n_refine=3)` `0.791`** > **`Generic` `0.764` (`+0.027`)** > **`NoMem` `0.736` (`+0.055`, all-time record Typed vs NoMem lead)** (`bimanual_membrane_drape [async]` `0.750` vs `0.250`/`0.250` `+0.500`!).
  - **All-Time Record 5-Cell Zero-Shot Unseen-Robot Transfer (`0.700` mean = `+0.125` ahead of adaptive `0.575`, `0` fallbacks, `0` E-STOPs):** **`sub1um_optical_litho/panda` `0.750` (`+0.250` vs adp)**, **`sub250nm_atomic_afm/panda` `0.625` (`+0.375` vs adp!)**, `drawer_open/tidybot` `0.875`, `fixture_place/panda` `0.750`, `drawer_open/z1` `0.500`.
- **Unified `--suite all` Full-Stack Certification (`results/factory/all_tier10/fat_report.md`, 583.1 s):** **PASS** (**14/14** gates + **65/65** stations across **520 paired MuJoCo jobs** from `standard` through `tier10`, mean primary `0.208 → 0.740` (`+0.532`, **`3.56×`**), damage `67.5% → 6.9%` (**`-89.8%`**), **`0` Hard E-STOPs**; full repo `pytest`: **`303 passed, 0 failed, 8 skipped`**).
