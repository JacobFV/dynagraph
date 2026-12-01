"""Parallel actor-legal multi-embodiment dataset collector for full-stack PhysMemV2 training.

Collects strictly actor-legal interaction segments + entity frames (with evaluator-only latent
labels stored separately for offline training supervision, NEVER passed to any forward pass) across:
  - Industrial & fine manipulation arms: probe, ur5e_2f85, gen3_2f85, panda
  - Unitree G1 + dual 7-DoF Dex3-1 humanoid hands: g1_dex3_fixed across all 4 SOTA dexterous tasks

Strict train/val/test seed separation:
  - TRAIN seeds: 1_000_000 + offset
  - VAL   seeds: 7_000_000 + offset
  - NEVER touches held-out FAT TEST seeds (8_100_000+, 8_200_000+, 8_300_000+).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from physmem.envs import make_env
from physmem.factory.config import FactoryCellConfig, ModelArtifactConfig, PolicyConfig, TelemetryConfig
from physmem.factory.memory import FactoryMemoryManager
from physmem.factory.policy import FactoryPolicy
from physmem.factory.registry import ModelRegistry
from physmem.factory.hal import SimCellDriver
from physmem.models.v2 import env_adapter as A
from physmem.models.v2 import spec as S
from physmem.models.v2.tensorize import arrays_hash, build_family_arrays, concat_arrays
from physmem.v2 import api


# Full-stack (family, robot, lot_mode, task_params) portfolio
FULLSTACK_CELLS: list[tuple[str, str, bool, dict]] = [
    # 1. SOTA 2026 Dexterous Humanoid (Unitree G1 + dual 7-DoF Dex3-1)
    ("pcb_ffc_zif", "g1_dex3_fixed", False, {}),
    ("handheld_tweezer_smd", "g1_dex3_fixed", False, {}),
    ("handheld_driver_screw", "g1_dex3_fixed", False, {}),
    ("surgical_tissue_suture", "g1_dex3_fixed", False, {}),
    # 2. Industrial & Fine Manipulation across multi-embodiment arms + probe
    ("bin_clearing", "probe", True, {"n_parts": 4, "budget": 12}),
    ("bin_clearing", "ur5e_2f85", True, {"n_parts": 3, "budget": 10, "shapes": ("box", "cylinder")}),
    ("fixture_place", "probe", False, {}),
    ("fixture_place", "ur5e_2f85", False, {}),
    ("tight_insert", "probe", False, {}),
    ("tight_insert", "ur5e_2f85", False, {}),
    ("tight_insert", "gen3_2f85", False, {}),
    ("tight_insert", "panda", False, {}),
    ("peg_insert", "ur5e_2f85", False, {}),
    ("small_peg_insert", "probe", False, {}),
    ("connector_insert", "ur5e_2f85", False, {}),
    ("pouch_transfer", "ur5e_2f85", False, {}),
    ("drawer_open", "probe", False, {}),
    ("drawer_open", "ur5e_2f85", False, {}),
    ("door_open", "ur5e_2f85", False, {}),
    ("twist_lock", "ur5e_2f85", False, {}),
    ("kitting_pocket", "ur5e_2f85", False, {}),
    # 3. Tier-2 2027 Ultra-Precision (100 um SMT solder, wafer die bond), Micro-Harness & ISO/TS 15066 HRC Safety
    ("smt_micro_solder", "probe", False, {}),
    ("smt_micro_solder", "ur5e_2f85", False, {}),
    ("wafer_die_bond", "probe", False, {}),
    ("wafer_die_bond", "ur5e_2f85", False, {}),
    ("micro_wire_harness", "probe", False, {}),
    ("micro_wire_harness", "ur5e_2f85", False, {}),
    ("hrc_shared_assembly", "probe", False, {}),
    ("hrc_shared_assembly", "ur5e_2f85", False, {}),
    # 4. Tier-3 2027 50 um Active Photonic Alignment & Bimanual Unitree G1 Cable-Tie Cinching
    ("micro_optical_align", "probe", False, {}),
    ("micro_optical_align", "ur5e_2f85", False, {}),
    ("bimanual_cable_cinch", "g1_dex3_fixed", False, {}),
    # 5. Tier-4 2027 25 um Thermal-Drift MEMS Interferometry & Bimanual G1 Tactile Handoff Under Blackout
    ("nano_piezo_align", "probe", False, {}),
    ("nano_piezo_align", "ur5e_2f85", False, {}),
    ("dual_arm_handoff_fault", "g1_dex3_fixed", False, {}),
    # 6. Tier-5 2027 10 um Closed-Loop Thermal-Shock Nanomanipulation & Atraumatic Surgical Suture Tensioning
    ("sub10um_thermal_shock", "probe", False, {}),
    ("sub10um_thermal_shock", "ur5e_2f85", False, {}),
    ("deformable_suture_tension", "g1_dex3_fixed", False, {}),
    # 7. Tier-6 2027 5 um Wafer Probe-Card Kelvin Contact & Bimanual G1 Thermal+Tweezer PCB Rework
    ("sub5um_wafer_probe_card", "probe", False, {}),
    ("sub5um_wafer_probe_card", "ur5e_2f85", False, {}),
    ("bimanual_pcb_rework", "g1_dex3_fixed", False, {}),
    # 8. Tier-7 2027 Non-Newtonian Viscous Micro-Dispensing & Sub-2 um Piezo-Flexure Nanopositioning
    ("viscous_micro_dispense", "probe", False, {}),
    ("viscous_micro_dispense", "ur5e_2f85", False, {}),
    ("sub2um_piezo_flexure", "probe", False, {}),
    ("sub2um_piezo_flexure", "ur5e_2f85", False, {}),
    # 9. Tier-8 2027 800 nm Optical Lithography Alignment & Floating-Base Unitree G1 WBC Loco-Manipulation
    # (tidybot, z1, and sub1um/fixture on panda are strictly HELD OUT for Zero-Shot Cross-Morphology Transfer!)
    ("sub1um_optical_litho", "probe", False, {}),
    ("sub1um_optical_litho", "ur5e_2f85", False, {}),
    ("g1_floating_loco_manip", "g1_dex3", False, {}),
    # 10. Tier-9 2027 250 nm Atomic-Force Tip Positioning & Bimanual Compliant Membrane Alignment
    ("sub250nm_atomic_afm", "probe", False, {}),
    ("sub250nm_atomic_afm", "ur5e_2f85", False, {}),
    ("bimanual_membrane_drape", "g1_dex3_fixed", False, {}),
    # 11. Tier-10 2027 100 nm Quantum Optical-Cavity Lock & Coordinated Dual-Arm Physical-Memory Handover
    ("sub100nm_quantum_interfero", "probe", False, {}),
    ("sub100nm_quantum_interfero", "ur5e_2f85", False, {}),
    ("dual_arm_handover_assembly", "g1_dex3_fixed", False, {}),
]

_NO_JITTER = {"dx", "dy", "dz", "x", "y", "z", "x0", "y0", "x1", "y1", "yaw", "dyaw", "close_yaw", "phi", "theta", "probe_only"}


def _jitter_call(call: api.SkillCall, rng: np.random.Generator, scale: float = 0.45) -> api.SkillCall:
    params = {}
    for k, v in call.params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in _NO_JITTER:
            lo = max(1e-4, 1.0 - scale) if v > 0 else 1.0 - scale
            hi = 1.0 + scale
            nv = float(v) * float(rng.uniform(lo, hi))
            if k == "squeeze_alpha":
                nv = float(np.clip(nv, 0.06, 1.0))
            elif k == "torque_scale":
                nv = float(np.clip(nv, 0.15, 0.98))
            elif k in ("torque_start_nm", "torque_max_nm"):
                nv = float(np.clip(nv, 0.05, 0.46))
            elif k == "grip_force":
                nv = float(np.clip(nv, 2.5, 90.0))
            params[k] = nv
        else:
            params[k] = v
    return replace(call, params=params)


class _EpisodeTimeout(TimeoutError):
    pass


def _alarm_handler(_signum, _frame):
    raise _EpisodeTimeout("episode wall-clock timeout")


def _collect_chunk(args: tuple) -> tuple[str, str, str, list, np.ndarray, int]:
    fam, robot, lot_mode, task_params, split, seeds, model_bundle, ep_timeout_s = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    if ep_timeout_s and ep_timeout_s > 0 and hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm_handler)
    drv = SimCellDriver(fam, lot_mode=lot_mode)
    reg = None
    if model_bundle is not None:
        ckpts, sha_map, trust_path = model_bundle
        reg = ModelRegistry(
            ModelArtifactConfig(
                checkpoint_paths=tuple(ckpts),
                sha256_manifest=dict(sha_map),
                trust_path=trust_path,
                device="cpu",
                require_verified_hash=True,
            ),
            min_auc=0.72,
            max_inference_ms=2500.0,
        )
        reg.load()
    eps = []
    fails = 0
    emb_vec = None
    for sd in seeds:
        try:
            if ep_timeout_s and ep_timeout_s > 0 and hasattr(signal, "SIGALRM"):
                signal.alarm(int(ep_timeout_s))
            rng = np.random.default_rng(int(sd) * 31 + (0 if split == "train" else 777))
            # Mix behavior modes for broad positive + negative + on-policy DAgger coverage:
            # When model_bundle is provided: 50% on-policy PhysMemV2 DAgger, 35% adaptive/jittered, 15% scripted/random
            mode_roll = int(rng.integers(0, 10))
            mem = FactoryMemoryManager(episode_id=f"{fam}-{split}-{sd}", lot_id=f"lot-{sd}" if lot_mode else None)
            if reg is not None and mode_roll < 5:
                pol_mode = "learned_gated"
            elif mode_roll < 8:
                pol_mode = "adaptive"
            else:
                pol_mode = "scripted"
            pol = FactoryPolicy(
                PolicyConfig(mode=pol_mode, use_lot_memory=lot_mode, max_inference_ms=2500.0),
                mem,
                registry=reg if pol_mode == "learned_gated" else None,
            )
            task = api.TaskSpec(fam, "", int(sd), robot, split, dict(task_params))
            ev0 = drv.reset(task)
            mem.ingest(ev0, now=drv.adapter.now)
            if emb_vec is None:
                emb_vec = S.embodiment_vector(drv.capabilities())
            steps = []
            hist: list[S.Interaction] = []
            max_steps = min(int(getattr(drv.env, "budget", 12)), 12)
            for k in range(max_steps):
                prop = pol.propose(drv, hist, rng)
                call = prop.call
                if call is None:
                    break
                # Add controlled parameter exploration so PhysMemV2 sees both safe/successful and boundary outcomes!
                p_exp = 0.40 if split == "train" else 0.30
                if (pol_mode == "learned_gated" and rng.random() < 0.30) or (
                    pol_mode == "adaptive" and (mode_roll in (5, 6) or rng.random() < p_exp)
                ):
                    call = _jitter_call(call, rng, scale=0.40)
                elif mode_roll == 9 and rng.random() < 0.5:
                    cands = drv.env.candidate_skills(None, 4, rng)
                    if cands:
                        call = cands[int(rng.integers(len(cands)))]
                frame = drv.adapter.frame(call.target)
                out, inter, _ = drv.execute(call)
                mem.ingest(out.events, now=drv.adapter.now)
                if inter is not None:
                    hist.append(inter)
                    inter_lbl = replace(inter, labels=dict(out.result.log.get("latents", {})))
                    steps.append(dict(frame=frame, inter=inter_lbl))
                if out.done or out.success:
                    break
            if steps:
                eps.append((fam, robot, steps))
        except _EpisodeTimeout:
            fails += 1
            print(f"[collect-timeout] {fam}/{robot} {split} sd={sd} exceeded {ep_timeout_s}s; resetting driver", flush=True)
            try:
                drv.close()
            except Exception:
                pass
            drv = SimCellDriver(fam, lot_mode=lot_mode)
        except Exception as exc:  # noqa: BLE001
            fails += 1
            print(f"[collect-err] {fam}/{robot} {split} sd={sd}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)
    if emb_vec is None:
        emb_vec = S.embodiment_vector(A.robot_spec(robot))
    return fam, split, robot, eps, emb_vec, fails


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect full-stack multi-embodiment actor-legal dataset for PhysMemV2")
    ap.add_argument("--out", default="results/factory/data/fullstack_v1")
    ap.add_argument("--n-train", type=int, default=24, help="Train episodes per (family, robot) cell")
    ap.add_argument("--n-val", type=int, default=8, help="Val episodes per (family, robot) cell")
    ap.add_argument("--dex-mult", type=int, default=2, help="Multiplier for dexterous humanoid cells")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--seed-offset", type=int, default=0, help="Disjoint seed offset for new DAgger rounds")
    ap.add_argument("--policy-model-dir", default=None, help="Optional verified PhysMemV2 model dir for on-policy DAgger")
    ap.add_argument("--merge-from", default=None, help="Optional base dataset dir to concatenate with new episodes")
    ap.add_argument("--ep-timeout-s", type=int, default=45, help="Per-episode wall-clock SIGALRM timeout in seconds (0=off)")
    args = ap.parse_args()

    model_bundle = None
    if args.policy_model_dir:
        mdir = Path(args.policy_model_dir)
        sha_map = json.loads((mdir / "sha256_manifest.json").read_text(encoding="utf-8"))
        trust_path = str(mdir / "trust.json")
        # Use typed seed 0 for fast CPU on-policy DAgger collection (3x faster per worker while exploring full policy!)
        ckpts = sorted(str(p) for p in (mdir / "checkpoints").glob("physmem_v2_fullstack_typed_s0.pt"))
        assert ckpts, f"No typed s0 checkpoint found in {mdir}/checkpoints"
        model_bundle = (ckpts, sha_map, trust_path)
        print(f"[collect] On-policy DAgger enabled with {ckpts[0]}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    jobs = []
    _hard_boost = {"door_open": 2, "peg_insert": 2, "twist_lock": 2, "kitting_pocket": 2, "connector_insert": 2}
    for ci, (fam, rob, lot, tp) in enumerate(FULLSTACK_CELLS):
        mult = args.dex_mult if rob == "g1_dex3_fixed" else _hard_boost.get(fam, 1)
        for split, base, n in (
            ("train", 2_000_000 + args.seed_offset + ci * 10_000, args.n_train * mult),
            ("val", 7_400_000 + args.seed_offset + ci * 10_000, args.n_val * mult),
        ):
            seeds = list(range(base, base + n))
            for i in range(0, len(seeds), args.chunk):
                jobs.append((fam, rob, lot, tp, split, seeds[i : i + args.chunk], model_bundle, args.ep_timeout_s))

    t0 = time.monotonic()
    acc: dict[tuple[str, str], list] = {}
    embs: dict[str, np.ndarray] = {}
    total_fails = 0
    done_jobs = 0
    print(f"[collect] Launching {len(jobs)} chunks across {len(FULLSTACK_CELLS)} cells on {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_collect_chunk, j) for j in jobs]
        for fut in as_completed(futs):
            fam, split, rob, eps, emb, fails = fut.result()
            acc.setdefault((fam, split), []).extend(eps)
            embs[rob] = emb
            total_fails += fails
            done_jobs += 1
            if done_jobs % 20 == 0 or done_jobs == len(jobs):
                print(f"[collect] {done_jobs}/{len(jobs)} chunks done ({time.monotonic() - t0:.1f}s, fails={total_fails})", flush=True)

    manifest: dict = {
        "_meta": {
            "schema": S.V2_MODEL_SCHEMA,
            "n_skills": len(S.SKILLS),
            "n_latents": S.N_LATENT,
            "n_param": S.N_PARAM,
            "n_train_per_cell": args.n_train,
            "n_val_per_cell": args.n_val,
            "dex_mult": args.dex_mult,
            "seed_offset": args.seed_offset,
            "policy_model_dir": args.policy_model_dir,
            "merge_from": args.merge_from,
            "failures": total_fails,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
    }
    for (fam, split), eps in sorted(acc.items()):
        if not eps:
            continue
        arr = build_family_arrays(eps, lambda r: embs[r], np.random.default_rng(args.seed_offset))
        if args.merge_from:
            base_fn = os.path.join(args.merge_from, f"{fam}_{split}.npz")
            if os.path.isfile(base_fn):
                z0 = np.load(base_fn, allow_pickle=False)
                base_arr = {k: z0[k] for k in z0.files}
                arr = concat_arrays([base_arr, arr])
        fn = os.path.join(args.out, f"{fam}_{split}.npz")
        np.savez(fn, **arr)
        rob_counts = {str(r): int((arr["robot"] == r).sum()) for r in np.unique(arr["robot"])}
        n_eps_total = int(len(np.unique(arr["ep_index"])))
        manifest[f"{fam}_{split}"] = {
            "episodes": n_eps_total,
            "rows": int(len(arr["k"])),
            "robots": rob_counts,
            "success_rate": round(float(arr["events"][:, 0].mean()), 3),
            "damage_rate": round(float(arr["events"][:, 6].mean()), 3),
            "hash": arrays_hash(arr),
        }
        print(
            f"  {fam:24s} {split:5s}: eps={n_eps_total:3d} rows={len(arr['k']):4d} "
            f"succ={manifest[f'{fam}_{split}']['success_rate']:.2f} "
            f"dmg={manifest[f'{fam}_{split}']['damage_rate']:.2f} robots={rob_counts}",
            flush=True,
        )

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[collect] Saved full-stack dataset to {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
