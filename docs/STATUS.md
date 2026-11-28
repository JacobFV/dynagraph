# Project status and orientation (as of 2026-11-28)

Start here if you are new to the project. This page tells you where everything is. The *why* and the full history
are in [`RESEARCH_LOG.md`](RESEARCH_LOG.md), an append-only dated log of every effort, decision and incident. Per-track
results are in the track docs linked below.

## Integration worktree

The working branch is `research/dynagraph-integration`. It combines the committed
V3 model, environment and external-benchmark branches. Frozen environment trees
remain the source for replaying registered results.

- V3 arm I2 failed the registered action-sign criterion on fresh seeds in all
  three runs. The motion and outcome checks passed on length 1–3 chains.
  [Causal results](V3_GENERAL.md#0f-selected-arm-on-fresh-test2-seeds)
- The Inkling engineering path reads a graph-masked memory, writes named
  properties each pass and reconstructs the native messages from those writes.
  It accepts scheduled anchors resolved through calibrated spatial frame and
  interaction paths. Tests use a small architecture-matched model.
  [Engineering design](V3_GENERAL.md#system-i-engineering-path)
- Velocity supervision improves the initial-state estimate from 568.9 to
  8.6 mm/s mean absolute error. The calibrated learned rollout reaches 0.670
  action-sign agreement on VAL. The known-mechanism simulator rollout with
  learned estimates reaches 0.819 on VAL and 0.829 on 200 fresh length-1–3
  chains, clearing all four primary checks on both. The classical analytic
  reference has lower factual error on the fresh episodes. On 200 held-out
  four-box chains, action direction scores 0.786 and the realized-outcome
  interval includes zero.
  The pinned Inkling snapshot completes all 64 pilot updates with finite
  gradients, exact language-state preservation on the probe, and
  20.66 GiB peak allocated. Validation final-position error improves
  from 160.42 to 146.36 mm while trajectory error rises from 74.04 to
  101.03 mm.
  [Development results and protocol](V3_PAIRED.md)
- Round 6 S-lot is complete on the gantry, Panda, UR5e and held-out Gen3. The
  cached estimator and typed model have paired intervals spanning zero in
  all four cells. Eight frozen envs-r7.1 replays completed for significant
  typed-versus-ACT comparisons.
  [Lot results](../results/v2/closed_loop/robot_table_r9lot.md)
- The new domains are frozen under the local tag
  `envs-v3-frozen-20261127`, with a 95-case stability report.
  [Environment freeze](ENVS.md)
- The 192-video Physion++ mass test scores 0.517 with observed tracks,
  0.514 with extrapolated tracks and 0.729 with full trajectories.
  DexYCB actor features are processed through VAL subject 06.
  [External benchmark results](EXT.md)
- The 256-token System II check, aligned MODEL-V2 reference evaluation, and
  exploratory rule diagnostic are complete.
  [System I/II follow-ups](INKLING_SYS12.md#integration-readout-from-the-256-token-run)

## 1. What the project is

The aim is to show that a looped transformer core (Inkling-2-Mini) can hold an **explicit, editable, typed physical
belief state**: entity × property class, i.e. mass, friction, stiffness, pose, force, agency. Recurrent passes would
update that state in line with rigid-body, Coulomb-friction and Hookean structure. The state would be fed by several
modalities: vision, third-person tracks, proprioception, force/touch and digital-twin anchors. It should drive
decisions in **one general model** across domains and embodiments, and the bar is general real-world performance. See
README "Abstract" and "Distance to the thesis", and [`V3_GENERAL.md`](V3_GENERAL.md) §0.

**All closed-loop robot results use MuJoCo simulation.** The external track includes real human-hand observations.

## 2. Reading order

1. `README.md`: abstract, honest status, main findings.
2. `docs/RESEARCH_LOG.md`: chronological record. Read the first ~60 lines for the arc, then the 2026-11-26/27 entries.
3. The doc for the track you will work on (table below).
4. `docs/COORDINATION.md` (science rules) and §6 below (compute rules on the shared box).
5. `paper/`: LaTeX draft (`make` uses tectonic). `\pending{}` and `\todo{}` mark unfinished results.

## 3. Branch and track map

The table maps the original track worktrees to their current results on the integration branch.

| track | branch (local worktree) | doc | state |
|---|---|---|---|
| v1 sprint (compact models, G1) | `main` | `findings.md`, `G1.md`, `DATA.md` | done |
| v2 environments (industrial stations) | `main`; frozen trees `envs-r7` (`../dynagraph-envs-r7`) | `ENVS.md` | done (r7.1 frozen) |
| v2 robots | `main` | `ROBOTS.md` | done |
| MODEL-V2 (v2 world model + planner, rounds 1–6) | `main` | `MODEL_V2.md` (§13b results, §14 status) | Round 6 main and lot secondary complete |
| INKLING System I/II (mode token) | `main` | `INKLING_SYS12.md` | Closed loop and three follow-ups complete |
| V3-MODEL (per-pass typed belief store, causal test) | `v3-model` (`../dynagraph-v3`) | `V3_GENERAL.md` and `V3_PAIRED.md` | Frozen matrix, hybrid confirmation and Inkling pilot complete |
| ENVS-V3 (cloth, cable, pour, granular, stack, handover, G1 terrain) | `envs-v3` (`../dynagraph-envs-v3`) | `docs/ENVS.md` | Frozen source tag, ceilings and stability report complete |
| EXT (Physion/Physion++, CLEVRER, SAM2 tracks, human hands) | `ext` (`../dynagraph-ext`) | `docs/EXT.md` | Physion++ mass readout and DexYCB VAL features complete |

The 27 November handoff snapshots preserve the original PIDs and log locations in the track docs and Git history.

## 4. Results so far (one line each; numbers and CIs are in the track docs)

- **v1:** structure helped prediction under occlusion and delay, but the typed friction slot was not causally used.
  No learned model beat a prior stub in the G1 closed loop.
- **MODEL-V2, round 5** (pre-registered): typed memory beats generic memory on all 4 robots, including the held-out
  Gen3. Lot memory beats probe-then-act on the gantry under a shared budget, +0.09 [+0.03, +0.16]. There is no win
  over probe-then-act on the arms.
- **MODEL-V2, round 6** (pre-registered; envs-r7.1, 8 cells, n = 30; `MODEL_V2.md` §13b) is **a null against the
  scripted baselines**:
  - No learned planner beats the best scripted baseline (force-ramp, nominal or PTA) in any cell, including
    held-out Gen3. Typed is significantly worse on tight_insert UR5e (−0.20).
  - Typed beats our ACT in 8 of 8 cells (7 of 8 budget-matched), but only because our ACT scores about 0. It is a weak
    baseline, not evidence against imitation.
  - Typed vs generic at matched data and compute: one significant win, one significant loss, the rest not significant.
  - The four-robot lot secondary is complete. The paired typed-minus-cached
    intervals include zero in every cell.
- **INKLING:**
  - The pretrained core is about the same as a random-init core offline.
  - System II logits are bit-identical to the base model. Ungated training would destroy language (perplexity 52.8).
  - Closed loop, 3 cells: no wins. Pouch transfer shows significant losses, traced to the pre-registered System I
    probe rule.
  - System II prefix states inside a System I call are bit-identical to the base model (gate check (d), 4/4 cases).
  - Gen3 offline damage AUC: MODEL-V2 0.778 vs System I 0.68–0.71.
  - With the same rule, native System I trails the single-seed MODEL-V2 reference
    on UR5e bin clearing by 0.111 good parts per lot. The UR5e pouch interval
    touches zero.
- **V3-MODEL** (the centerpiece):
  - The pre-registered looped belief store (LBS-law) **fails** the causal test on TEST: edit-direction agreement is
    0.52, i.e. chance.
  - The exploratory arm I (counterfactual do()-pairs, non-bypass rollout) passes A1, A2 and A4 on VAL and fails A3:
    action sign 0.63, against a 0.80 bar. Classical scores 0.73–0.79 and the oracle 0.82.
  - All three learned I2 seeds miss A3 on `test2`. The compact simulator-backed
    actor passes A1–A4 on `test3`. On held-out length 4, it misses A3 and A4.
- **ENVS-V3** (v31, n = 20, oracle minus nominal):
  - Decision-relevant: stack_overhang +0.15 to +0.40, handover +0.15 to +0.45, pour +0.60 on the probe robot only (the
    arms fail pour under every policy).
  - Competence/generalization only (no latent gap): cable_route ±0.05, cloth_fold −0.05 to +0.10 (Panda cannot pinch
    the tab), g1_push_terrain (the floating G1 reaches 0.10–0.20 under every policy, so it is controller-limited).
  - The granular_dose calibration and stability scan are archived with the source freeze.
- **EXT:**
  - Physion loader built and the official OCP protocol reproduced.
  - SAM2 object tracks are sub-pixel.
  - MediaPipe hands: recall 0.88, 7.1 px, 27 mm.
  - The H6 (humans) pre-registration draft has controls C1–C3.

## 5. Completed runs and artifact locations

Each track has its own directory on gb10-direct. The integration runs,
legacy System I/II follow-ups, and frozen comparisons listed here are complete.
Only `scripts/sync.sh` and `scripts/remote.sh` target `~/dynagraph` by default.

| Run | gb10-direct directory | Collected results |
|---|---|---|
| Round 6 S-lot | `~/dynagraph` | [Four-robot lot table](../results/v2/closed_loop/robot_table_r9lot.md) |
| Legacy System I/II follow-ups | `~/dynagraph_sys12` | [Language, aligned references and rule diagnostic](INKLING_SYS12.md#integration-readout-from-the-256-token-run) |
| Frozen V3 comparisons | `~/dynagraph_v3` | [Test2 comparison](V3_GENERAL.md#0f-selected-arm-on-fresh-test2-seeds) |
| V3 simulator confirmation | `~/dynagraph_integration` | [Protocol, outcomes and raw-data locations](V3_PAIRED.md#fresh-confirmation-outcomes) |
| Full Inkling smoke, pilot and reload | `~/dynagraph_integration` | [Runbook and archived metrics](V3_PAIRED.md#pinned-inkling-engineering-pilot) |
| New-domain freeze | `~/dynagraph_envs_v3` | [Calibration and source freeze](ENVS.md) |
| Physion++ mass and DexYCB | `~/dynagraph_ext` and laptop | [External benchmark results](EXT.md) |

The `~/dynagraph_r*`, `_dev*`, `_m6run*` and `_ab` directories on gb10 are frozen per-round trees kept for
reproducibility. Don't edit them.

## 6. Shared-box rules (gb10-direct is shared with other tenants; these are binding)

- All heavy compute runs on gb10-direct, not on the laptop.
- **Our total share:** ≤ 6 niced CPU compute processes across all tracks, and < 30 GB RAM. Up to 60 GB is allowed for
  Inkling runs, announced in advance to the other tenant's agent. Count compute workers, not raw python PIDs.
- **Small GPU jobs:** `scripts/v2/gpu_small.sh` (flock `~/dynagraph/.gpu_small.lock`), one at a time, each < 6 GB,
  with a hard allocator cap set before launch. Each job starts only once `free -g` shows at least 40 GB available.
  The ledger is `~/dynagraph/logs/gpu_small_ledger.log`.
- **Heavy GPU jobs:** `scripts/gpu_heavy.sh` (`.gpu_heavy.lock`, ledger `logs/gpu_ledger.log`).
- Never touch `~/oo`, `~/cwfid`, `~/opt`, `~/brain` or the VMs. **Never** use `pkill -f`, `pgrep -f` to kill, or
  `killall`; kill only PIDs you recorded in your own pid files.
- The disk is about 96% full (77 GB free). New data on gb10 must stay ≤ 15 GB in total. Large datasets stay on the
  laptop, and only preprocessed subsets go to gb10.
- If another tenant asks for room, accommodate them. Pause, then check every 30 min whether the box is still busy.

## 7. Science conventions (non-negotiable)

- Pre-register every test (hypotheses, metrics, thresholds, seeds) in a commit **on its own**, before running it.
  Errata are new commits.
- Paired evaluation, n ≥ 30, 95% bootstrap CIs. Tune on VAL only, and disclose every VAL attempt.
- The labelled oracle is a ceiling only. No privileged simulator state crosses the actor boundary.
- Held out: the Kinova Gen3 robot, the `drawer_open` family, and in V3 the 4-box chains and the `test2` seeds.
- Paired videos are rendered only for significant wins.
- Never upload checkpoints or datasets to external services. Respect dataset licenses and record sha256 in manifests.
- Log every event in `RESEARCH_LOG.md`: append with `cat >>` and never rewrite.

## 8. Open decisions for the PI

1. Dataset registrations for H6 (humans): MANO, ARCTIC, GRAB, SMPL-X, HOT3D, ContactPose, H2O, OakInk.
2. Kubric MOVi and ComPhy: their data licenses are unstated.
3. Any physical robot or force/touch hardware for a real-world track.
4. When to merge `research/dynagraph-integration` into `main`.

## 9. Open research work

- Bring the fully learned Inkling actor through A1–A4 on fresh chains and compare it with the classical
  estimator under matched dynamics. Use the pilot's poor mass/friction recovery and increased trajectory error
  to guide VAL work.
- Check generalization of the decision benefit on longer chains and across passive observation, manipulation
  domains and robot embodiments. The original scope also includes models of other agents and multi-rate control.
- Resolve H6 dataset registrations and freeze the human-hand benchmark. Physion v1 readouts for the remaining
  scenarios are open.
- Arrange physical-robot and force/touch hardware for a real-world evaluation.
