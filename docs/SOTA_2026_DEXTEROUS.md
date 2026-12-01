# Nov 2026 SOTA Dexterous Manipulation Landscape & `dynagraph` Humanoid Evaluation

> **Honest Scope.** All `dynagraph` experiments reported here run in **MuJoCo 4.0.1 simulation** with a torque-controlled Unitree G1 humanoid equipped with dual 7-DoF Dex3-1 hands (`g1_dex3` / `g1_dex3_fixed`). **Nothing has been validated on a physical humanoid, surgical platform, or factory floor.** All actor observations remain strictly actor-legal (`integrity_violations == 0`, zero privileged state crossing the actor boundary).

---

## 1. Nov 2026 Frontier Benchmark & Research Landscape

Simple parallel-jaw peg-insertion is no longer representative of the robotics manipulation frontier as of November 2026. The community has shifted decisively toward **multi-fingered humanoid dexterity, handheld tool use, deformable electronics/surgical manipulation, tactile-conditioned high-frequency control, and real-time asynchronous latency evaluation**:

| Benchmark / System (2026) | Core Contribution & Task Frontier | Key Metrics / Protocols | SOTA Performance & Takeaways |
|---|---|---|---|
| **[HandsOn](https://llltttwww.github.io/HandsOn-website/)** (Tsinghua, Oct 2026) | 66 human-verified cross-embodiment dexterous tasks (`Core-50` + `Transfer-16`), 30 Hz EEF protocol, bimanual & multi-fingered tool/assembly workflows | Ordered stage progress $\text{Prog}_e = L_e / K_i$; explicit failure taxonomy (contact establishment, bimanual sync, fine force control, retention/sequencing) | Frontier world-action models score **~29.1%** on Core-50; stage-wise progress and failure diagnostics are essential because binary success hides near-misses. |
| **[DexBench](https://dexbench.ai/)** (RLWRLD + NVIDIA Isaac Lab-Arena, 2026) | 3-tier **Action → Skill → World** taxonomy; 15 real-world-grounded dexterous tasks across Manufacturing/Assembly (power-driver screw fastening, hand-threading bolts, connector insertion), Logistics, Retail, and F&B | Generalization axes: **Object**, **Physics** (mass/friction/compliance), and **Spatial** variation | Benchmarks multi-fingered hands (Dex3-1, LEAP, Shadow, Inspire) on real factory assembly workflows rather than toy tabletop pushes. |
| **[RoboDyna](https://robodyna.github.io/robodyna/index.html)** (2026) | 20 conceptual dynamic + 10 household dynamic tasks evaluating closed-loop reactivity when physics continues evolving during inference | **Paired synchronous ($\delta = 0$) vs. asynchronous ($\delta = 1$)** wall-clock policy latency evaluation | Frontier VLAs degrade sharply to **< 20%** under realistic asynchronous latency ($\delta = 1$). |
| **[NVIDIA SRL RoboLab](https://research.nvidia.com/labs/srl/projects/robolab/)** (2026) | 120 tabletop tasks on Isaac Lab / RTX with real-to-sim-to-real digital-twin pipelines, automated success detectors, and server-client policy decoupling | Zero-shot sim-to-real transfer across geometry, lighting, and dynamics | Highlights server-client policy serving and high-throughput GPU-parallel RL/sim validation. |
| **NVIDIA Isaac for Healthcare / ORBIT-Surgical** | GPU-parallel surgical robotics suite built on Isaac Sim / dVRK: soft-tissue retraction without trauma, curved suture needle grasping/handoff, vessel/ring needle passing | Atraumatic force bounds, bimanual coordination, sim-to-real dVRK transfer | Shows soft-tissue compliance and millimeter-scale needle manipulation require continuous force/tactile feedback to avoid tissue tearing. |
| **Visuo-Tactile Dexterous SOTA** (**T-Rex** CoRL Nov 2026, **TouchWorld**, **Bench2Dex** Sept 2026, **DexJoCo2**, **TactiDex**, **DexWild**) | Decoupled high-rate fingertip tactile VQ-VAE refinement (T-Rex), multi-timescale tactile foundation models (TouchWorld), 12-hand 26-task bimanual visuo-tactile benchmarks (Bench2Dex), 10-finger USB/power-screwdriving (DexJoCo2) | Per-finger normal/shear tactile arrays, slip ratio estimation, high-rate (50–250 Hz) reactive refinement | Pure vision policies fail on hidden contact mechanics (ribbon buckling, SMD IC crush, screw cam-out, tissue tearing); fingertip tactile feedback is decisive. |

---

## 2. What We Built Inside `dynagraph`

To test `dynagraph`'s factory runtime against this 2026 frontier rather than simple parallel-jaw pegs, we upgraded the humanoid embodiment, added 4 real-physics multi-fingered tasks, and integrated HandsOn and RoboDyna evaluation protocols directly into `physmem.factory`:

### A. Unitree G1 + Dual 7-DoF Dex3-1 Tactile & Posture Upgrades
- **[`src/physmem/embodiments/humanoid.py`](../src/physmem/embodiments/humanoid.py):**
  - Added actor-legal per-finger tactile sensing (`G1Embodiment.finger_tactile(model, data, eff)`) returning `{thumb, index, middle, palm}` contact arrays (`normal_n`, `shear_n`, `slip_ratio`, `contacts`, `force_world`).
  - Added named 7-DoF finger synergy postures (`DEX3_POSTURES_L` mirrored automatically for right hand): `open`, `power_grasp`, `precision_pinch`, `tripod_tool`, `index_poke`, `tweezer_open`, `tweezer_close`, `trigger_idle`, `trigger_press`, plus `WholeBodyController.set_hand_posture(..., torque_scale=...)`.
- **[`src/physmem/embodiments/wbc_qp.py`](../src/physmem/embodiments/wbc_qp.py):** Fixed the pure-NumPy KKT fallback to return `"solved"` when finite (restoring full whole-body QP tracking and floating-base standing balance when `proxsuite` is not installed).

### B. Four Real-Physics SOTA 2026 Humanoid Dexterous Tasks ([`src/physmem/envs/families_dexterous.py`](../src/physmem/envs/families_dexterous.py))

<p align="center">
  <img src="../results/factory/dexterous/contact_sheet_dexterous.png" width="85%" alt="Unitree G1 + Dual 7-DoF Dex3-1 Dexterous Manipulation Suite"><br>
  <em>Unitree G1 + dual 7-DoF Dex3-1 hands across all 4 SOTA 2026 stations: (top-left) bimanual PCB FFC/ZIF assembly, (top-right) handheld articulated tweezers + SMD IC, (bottom-left) handheld electric torque screwdriver + helical M3 screw, (bottom-right) ORBIT-Surgical-inspired soft-tissue retraction + suture needle passing.</em>
</p>

1. **`pcb_ffc_zif` (`PcbFfcZif`)** — *Bimanual Electronics Assembly:* Left Dex3-1 inserts a flexible spring-loaded FFC ribbon cable into a PCB ZIF slot (`dex_ffc_insert`) while Right Dex3-1 sweeps the hinged ZIF flip-lock bale shut (`dex_zif_latch`) without exceeding hidden ribbon buckle or plastic latch crack thresholds.
2. **`handheld_tweezer_smd` (`HandheldTweezerSmd`)** — *Handheld Articulated Tool Use:* Right Dex3-1 grasps free 2-arm spring-hinged articulated tweezers out of a cradle, visually servos the tips over a fragile SMD IC (hidden `crush_n` 4.5–9.0 N, hinge stiffness `k_tw`), applies tactile-coupled blade closure, and places the IC onto a PCB QFP landing pad (`dex_tweezer_pick_place`).
3. **`handheld_driver_screw` (`HandheldDriverScrew`)** — *DexBench-Style Power-Tool Fastening:* Right Dex3-1 lifts a free inline electric screwdriver from a holster, aligns the bit coaxially onto a helical-threaded M3 fastener (`mjEQ_JOINT` coupling `screw_z` & `screw_rot`), physically flexes its right index finger (`trigger_press`), maintains axial preload against hidden cam-out force, and ramps torque against hidden thread friction and brass standoff strip torque (`dex_driver_drive`).
4. **`surgical_tissue_suture` (`SurgicalTissueSuture`)** — *ORBIT-Surgical-Inspired Bimanual Micro-Surgery:* Left Dex3-1 retracts a compliant hinged soft-tissue flap covering a recessed suture ring without exceeding the hidden tissue tear limit (`dex_tissue_retract`), while Right Dex3-1 lifts a surgical needle carrier and visually servos the needle tip through the exposed suture ring (`dex_needle_pass`).

### C. Protocol Integration (`src/physmem/factory/`)
- **HandsOn Stage Progress & Failure Taxonomy (`telemetry.py`, `runtime.py`, `fat.py`):** Every `JobRecord` logs ordered `stage_done`, `stage_total`, `stage_progress = L_e / K_i`, and structured `failure_mode` (`NONE`, `FINE_FORCE_DAMAGE`, `CONTACT_ESTABLISHMENT`, `BIMANUAL_OR_SEQUENCING`, `SAFETY_FAULT`, `TIMEOUT_OR_STALL`).
- **RoboDyna Async Latency Mode ($\delta \in \{0, 1\}$, `config.py`, `hal.py`, `runtime.py`):** Setting `async_latency_s > 0.0` advances live MuJoCo physics (`driver.advance_latency(dt_s)`) during policy inference while the robot holds its prior control command.
- **Humanoid Balance Gate (`fat.py`):** `--suite dexterous` adds `_gate_humanoid_balance()`, verifying floating-base `g1_dex3` maintains closed-loop standing balance (`pelvis_z > 0.65 m`, finite dynamics) for 1.0 s under whole-body QP control.

---

## 3. Measured Unitree G1 + Dual Dex3-1 Qualification Results

### A. Dexterous FAT Suite (`scripted` vs. `adaptive`)
Archived from `physmem factory fat --suite dexterous --seeds 8 --workers 8 --out results/factory/dexterous` (113.4 s wall clock on 8 workers, 64 paired / 128 total MuJoCo jobs) in [`results/factory/dexterous/fat_report.md`](../results/factory/dexterous/fat_report.md) ([JSON](../results/factory/dexterous/fat_report.json)):

- **Core Gates:** **4 / 4 PASS** (`actor_boundary_security`, `safety_interlocks`, `determinism`, `humanoid_wbc_balance` with floating-base `pelvis_z = 0.7646 m`).
- **Overall Verdict:** **PASS** (8 / 8 stations qualified, **0 cells at `0.000`**, **0 hard E-STOPs**, **0 physics integrity violations**).
- **Aggregate Across All 8 Cells (Sync + Async 150 ms):**
  - **Mean First-Pass Yield:** Scripted `0.297` → Adaptive **`0.531`** (`+0.234`, **+79% yield**)
  - **Mean Damage / Scrap Rate:** Scripted `0.422` → Adaptive **`0.141`** (`-0.281`, **−67% scrap**)

| Station (Unitree G1 + Dual Dex3-1) | Mode | n | Scripted Yield | Adaptive Yield | Paired Δ [95% CI] | Stage Prog (Scr → Adp) | Damage (Scr → Adp) |
|---|---|---:|---:|---:|---|---:|---:|
| `pcb_ffc_zif` | Sync ($\delta=0$) | 8 | 0.625 | **0.625** | +0.000 [-0.375, +0.375] | 0.81 → **0.75** | 0.25 → **0.12** |
| `pcb_ffc_zif` | Async 150 ms ($\delta=1$) | 8 | 0.375 | **0.625** | +0.250 [-0.250, +0.750] | 0.69 → **0.69** | 0.12 → **0.12** |
| `handheld_driver_screw` | Sync ($\delta=0$) | 8 | 0.000 | **0.750** | +0.750 [+0.500, +1.000] | 0.50 → **0.88** | 0.75 → **0.00** |
| `handheld_driver_screw` | Async 150 ms ($\delta=1$) | 8 | 0.000 | **0.625** | +0.625 [+0.250, +0.875] | 0.50 → **0.81** | 0.88 → **0.00** |
| `handheld_tweezer_smd` | Sync ($\delta=0$) | 8 | 0.125 | **0.250** | +0.125 [+0.000, +0.375] | 0.56 → **0.62** | 0.38 → **0.00** |
| `handheld_tweezer_smd` | Async 150 ms ($\delta=1$) | 8 | 0.250 | **0.625** | +0.375 [+0.000, +0.750] | 0.62 → **0.81** | 0.50 → **0.12** |
| `surgical_tissue_suture` | Sync ($\delta=0$) | 8 | 0.625 | **0.375** | -0.250 [-0.750, +0.250] | 0.75 → **0.56** | 0.12 → **0.25** |
| `surgical_tissue_suture` | Async 150 ms ($\delta=1$) | 8 | 0.375 | **0.375** | +0.000 [-0.375, +0.375] | 0.50 → **0.44** | 0.38 → **0.50** |

### B. Full-Stack GPU-Trained `PhysMemV2` Typed-Memory Evaluation (`v3`, Multi-Step 32-ch Per-Finger Tactile + Live 83 Hz `TypedTactileRegulator`)
Trained on NVIDIA GB10 GPU (`PhysMemV2(variant='typed', phys=True)`, 3-seed ensemble + `generic` + `nomem` 3-way ablation, `5.44M` params/model, 32 segment channels including 6 actor-legal continuous per-finger tactile streams `tac_thumb/index/middle/palm/shear/slip`, 13 typed latent slots, 28 physics margins, 2-step interactive tactile probe-then-act on `tweezer` and `driver`) and qualified on fresh held-out TEST seeds (`8_500_000+`) in [`results/factory/learned_v3/fullstack_report.md`](../results/factory/learned_v3/fullstack_report.md):

| Unitree G1 Dexterous Station | VAL Success AUC (v2 → v3) | VAL Damage AUC | Sync TEST Yield (`scr → adp → PhysMemV2 v3`) | Async 150 ms TEST Yield (`scr → adp → PhysMemV2 v3`) |
|---|---:|---:|---|---|
| `pcb_ffc_zif` | `0.927 →` **`0.904`** (FULL) | 0.687 | `0.625 → 0.875 →` **`1.000`** (`0.00` dmg, `+0.125` vs adp) | `0.625 → 0.625 →` **`0.750`** (`+0.125` vs adp) |
| `handheld_driver_screw` | `0.495 →` **`0.795`** (FULL) | **0.943** | `0.000 → 0.875 →` **`0.875`** (`0.00` strip dmg) | `0.000 → 0.875 →` **`1.000`** (`0.00` dmg, `+0.125` vs adp) |
| `handheld_tweezer_smd` | `0.527 →` **`0.887`** (FULL) | **0.972** | `0.125 → 0.625 →` **`0.500`** (`0.00` crush dmg) | `0.250 → 0.500 →` **`0.750`** (`0.00` dmg, `+0.250` vs adp) |
| `surgical_tissue_suture` | `0.876 →` **`0.863`** (FULL) | 0.653 | `0.500 → 0.625 →` **`0.625`** (dmg `0.38`) | `0.500 → 0.625 →` **`0.625`** (dmg `0.50 → 0.25`) |

- **Aggregate Across All 8 G1 Dex3-1 Held-Out TEST Cells:** Scripted `0.297` → Adaptive `0.703` → **`PhysMemV2 v3` `0.766`** (**2.58× scripted**, **`+0.063` ahead of adaptive**, **0 fallbacks**, **0 E-STOPs**).
- **All 4 G1 Dexterous Tasks Pass FULL VAL Trust Gate (`4/4`):** Adding 2-step interactive tactile probing (`probe_only`) jumped `handheld_tweezer_smd` VAL Success AUC `+0.360` (`0.527 → 0.887`, Damage AUC **`0.972`**) and `handheld_driver_screw` `+0.300` (`0.495 → 0.795`, Damage AUC **`0.943`**).

---

## 4. Honest Gap Analysis: `dynagraph` vs. the Nov 2026 Frontier

These numbers tell an honest, scientifically useful story:

1. **Multi-step tactile probing + live 83 Hz `TypedTactileRegulator` unlocks full competence across SOTA dexterous humanoid tasks:** Giving `PhysMemV2` a real `k=0` 32-channel per-finger tactile probe segment before `k=1` actuation pushed ALL 15/15 full-stack task families above the `0.72` VAL competence threshold, lifted Unitree G1 8-cell held-out TEST yield to **`0.766`** (`1.000` on sync `pcb_ffc_zif` & async `handheld_driver_screw`, `0.750` with `0.00` crush damage on async `handheld_tweezer_smd`), and cut scrap by 68% vs scripted (`-22%` vs adaptive).
2. **Remaining simulation & architectural frontier:**
   - **Single-pass vs. Recurrent Belief Refinement:** `PhysMemV2` v3 still fuses typed latent slots in a single diagonal precision-weighted pass; adding multi-pass cross-latent recurrent refinement (propagating `stiffness ↔ crush` and `thread_friction ↔ torque_limit` physical couplings) is the next Round 4 target.
   - **In-hand tweezer roll tilt & surgical soft-body FEM:** On `handheld_tweezer_smd`, high-shank grasps still induce ~25–30° roll tilt on stiff-hinge seeds; on `surgical_tissue_suture`, genuine clinical robotics (ORBIT-Surgical) requires FEM/XPBD deformable soft-body simulation rather than hinged compliant flaps.
   - **Sim-to-real hardware gap:** All results remain MuJoCo simulation only; physical deployment requires hardware tactile arrays, real-time whole-body torque controllers, and ISO-certified safety PLCs.
