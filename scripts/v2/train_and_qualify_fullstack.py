"""Train full-stack PhysMemV2 typed-memory ensemble on GPU, calibrate VAL competence gates,
verify SHA-256 manifest via ModelRegistry, and run paired closed-loop full-stack qualification
(scripted vs. adaptive vs. learned_gated PhysMemV2) on held-out TEST seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from physmem.factory.config import (
    FactoryCellConfig,
    ModelArtifactConfig,
    PolicyConfig,
    TelemetryConfig,
)
from physmem.factory.registry import ModelRegistry, file_sha256, verify_checkpoint
from physmem.factory.runtime import FactoryCell
from physmem.factory.telemetry import bootstrap_ci
from physmem.models.v2 import spec as S
from physmem import v2_train as _v2_train_mod
from physmem.v2_train import _auc, evaluate, load_model, load_stores, train as v2_train_fn


# Full-stack held-out TEST qualification matrix (industrial + fine + SOTA dexterous humanoid sync & async)
QUAL_CELLS: list[tuple[str, str, bool, dict, float]] = [
    # SOTA 2026 Dexterous Humanoid (Unitree G1 + dual 7-DoF Dex3-1)
    ("pcb_ffc_zif", "g1_dex3_fixed", False, {}, 0.0),
    ("pcb_ffc_zif", "g1_dex3_fixed", False, {}, 0.15),
    ("handheld_tweezer_smd", "g1_dex3_fixed", False, {}, 0.0),
    ("handheld_tweezer_smd", "g1_dex3_fixed", False, {}, 0.15),
    ("handheld_driver_screw", "g1_dex3_fixed", False, {}, 0.0),
    ("handheld_driver_screw", "g1_dex3_fixed", False, {}, 0.15),
    ("surgical_tissue_suture", "g1_dex3_fixed", False, {}, 0.0),
    ("surgical_tissue_suture", "g1_dex3_fixed", False, {}, 0.15),
    # Industrial & Fine Manipulation (arms + probe + lot-mode)
    ("bin_clearing", "probe", True, {"n_parts": 4, "budget": 12}, 0.0),
    ("bin_clearing", "ur5e_2f85", True, {"n_parts": 3, "budget": 12, "shapes": ("box", "cylinder")}, 0.0),
    ("fixture_place", "probe", False, {}, 0.0),
    ("fixture_place", "ur5e_2f85", False, {}, 0.0),
    ("tight_insert", "gen3_2f85", False, {}, 0.0),
    ("tight_insert", "ur5e_2f85", False, {}, 0.0),
    ("peg_insert", "ur5e_2f85", False, {}, 0.0),
    ("drawer_open", "probe", False, {}, 0.0),
    ("pouch_transfer", "ur5e_2f85", False, {}, 0.0),
    ("kitting_pocket", "ur5e_2f85", False, {}, 0.0),
    ("connector_insert", "ur5e_2f85", False, {}, 0.0),
    ("door_open", "ur5e_2f85", False, {}, 0.0),
    # Tier-2 2027 Ultra-Precision (100 um SMT solder, wafer die bond), Micro-Harness & ISO/TS 15066 HRC Safety
    ("smt_micro_solder", "probe", False, {}, 0.0),
    ("wafer_die_bond", "probe", False, {}, 0.0),
    ("micro_wire_harness", "probe", False, {}, 0.0),
    ("hrc_shared_assembly", "probe", False, {}, 0.0),
    # Tier-3 2027 50 um Photonic Active Alignment & Bimanual Unitree G1 Cable-Tie Cinching
    ("micro_optical_align", "probe", False, {}, 0.0),
    ("bimanual_cable_cinch", "g1_dex3_fixed", False, {}, 0.0),
    ("bimanual_cable_cinch", "g1_dex3_fixed", False, {}, 0.15),
    # Tier-4 2027 25 um Thermal-Drift MEMS Interferometry & Bimanual G1 Tactile Handoff Under Blackout
    ("nano_piezo_align", "probe", False, {}, 0.0),
    ("dual_arm_handoff_fault", "g1_dex3_fixed", False, {}, 0.0),
    ("dual_arm_handoff_fault", "g1_dex3_fixed", False, {}, 0.15),
    # Tier-5 2027 10 um Thermal-Shock Nanomanipulation & Atraumatic Surgical Suture Tensioning
    ("sub10um_thermal_shock", "probe", False, {}, 0.0),
    ("deformable_suture_tension", "g1_dex3_fixed", False, {}, 0.0),
    ("deformable_suture_tension", "g1_dex3_fixed", False, {}, 0.15),
    # Tier-6 2027 5 um Wafer Probe-Card Kelvin Contact & Bimanual G1 Thermal+Tweezer PCB Rework
    ("sub5um_wafer_probe_card", "probe", False, {}, 0.0),
    ("bimanual_pcb_rework", "g1_dex3_fixed", False, {}, 0.0),
    ("bimanual_pcb_rework", "g1_dex3_fixed", False, {}, 0.15),
    # Tier-7 2027 Non-Newtonian Viscous Micro-Dispensing & Sub-2 um Piezo-Flexure Nanopositioning
    ("viscous_micro_dispense", "probe", False, {}, 0.0),
    ("sub2um_piezo_flexure", "probe", False, {}, 0.0),
    # Tier-8 2027 800 nm Optical Lithography Alignment & Floating-Base Unitree G1 WBC Loco-Manipulation
    ("sub1um_optical_litho", "probe", False, {}, 0.0),
    ("g1_floating_loco_manip", "g1_dex3", False, {}, 0.0),
    # Tier-9 2027 250 nm Atomic-Force Tip Positioning & Bimanual Compliant Membrane Alignment
    ("sub250nm_atomic_afm", "probe", False, {}, 0.0),
    ("bimanual_membrane_drape", "g1_dex3_fixed", False, {}, 0.0),
    ("bimanual_membrane_drape", "g1_dex3_fixed", False, {}, 0.15),
    # Tier-10 2027 100 nm Quantum Optical-Cavity Lock & Coordinated Dual-Arm Physical-Memory Handover
    ("sub100nm_quantum_interfero", "probe", False, {}, 0.0),
    ("dual_arm_handover_assembly", "g1_dex3_fixed", False, {}, 0.0),
    ("dual_arm_handover_assembly", "g1_dex3_fixed", False, {}, 0.15),
]

# Zero-Shot Unseen-Robot & Cross-Morphology Transfer Evaluation (100% UNSEEN morphologies/combos during training!)
ZEROSHOT_ROBOT_CELLS: list[tuple[str, str, bool, dict, float]] = [
    ("drawer_open", "tidybot", False, {}, 0.0),           # 100% unseen mobile manipulator
    ("drawer_open", "z1", False, {}, 0.0),                # 100% unseen compact 6-DoF arm
    ("sub1um_optical_litho", "panda", False, {}, 0.0),    # unseen 7-DoF Franka at 800 nm litho!
    ("sub250nm_atomic_afm", "panda", False, {}, 0.0),     # unseen 7-DoF Franka at 250 nm AFM!
    ("sub100nm_quantum_interfero", "panda", False, {}, 0.0),  # unseen 7-DoF Franka at 100 nm quantum cavity!
    ("fixture_place", "panda", False, {}, 0.0),           # unseen 7-DoF Franka fragile placement
]

# Closed-loop 3-way ablation subset (typed vs. generic vs. nomem on identical held-out TEST seeds)
ABLATION_CELLS: list[tuple[str, str, bool, dict, float]] = [
    ("pcb_ffc_zif", "g1_dex3_fixed", False, {}, 0.0),
    ("pcb_ffc_zif", "g1_dex3_fixed", False, {}, 0.15),
    ("handheld_tweezer_smd", "g1_dex3_fixed", False, {}, 0.15),
    ("handheld_driver_screw", "g1_dex3_fixed", False, {}, 0.15),
    ("bimanual_cable_cinch", "g1_dex3_fixed", False, {}, 0.15),
    ("dual_arm_handoff_fault", "g1_dex3_fixed", False, {}, 0.15),
    ("bin_clearing", "probe", True, {"n_parts": 4, "budget": 12}, 0.0),
    ("fixture_place", "probe", False, {}, 0.0),
    ("smt_micro_solder", "probe", False, {}, 0.0),
    ("wafer_die_bond", "probe", False, {}, 0.0),
    ("micro_optical_align", "probe", False, {}, 0.0),
    ("nano_piezo_align", "probe", False, {}, 0.0),
    ("sub10um_thermal_shock", "probe", False, {}, 0.0),
    ("deformable_suture_tension", "g1_dex3_fixed", False, {}, 0.15),
    ("sub5um_wafer_probe_card", "probe", False, {}, 0.0),
    ("bimanual_pcb_rework", "g1_dex3_fixed", False, {}, 0.15),
    ("viscous_micro_dispense", "probe", False, {}, 0.0),
    ("sub2um_piezo_flexure", "probe", False, {}, 0.0),
    ("sub1um_optical_litho", "probe", False, {}, 0.0),
    ("g1_floating_loco_manip", "g1_dex3", False, {}, 0.0),
    ("sub250nm_atomic_afm", "probe", False, {}, 0.0),
    ("bimanual_membrane_drape", "g1_dex3_fixed", False, {}, 0.15),
    ("sub100nm_quantum_interfero", "probe", False, {}, 0.0),
    ("dual_arm_handover_assembly", "g1_dex3_fixed", False, {}, 0.15),
]


@torch.no_grad()
def eval_ensemble_val(ckpts: list[str], data_dir: str, device: torch.device) -> dict:
    """Compute ensemble VAL success AUC, damage AUC, Brier, progress RMSE, and typed latent recovery."""
    va = load_stores(data_dir, "val", device)
    models = [load_model(p, device)[0] for p in ckpts]
    per_fam: dict[str, dict] = {}
    for fam, st in sorted(va.items()):
        idx_all = torch.arange(st.n, device=device)
        p_succ_ens, p_dmg_ens, prog_ens = [], [], []
        y_succ, y_dmg, y_prog = [], [], []
        for i in range(0, st.n, 512):
            idx = idx_all[i : i + 512]
            b, lab = st.gather(idx)
            ps, pd, pr = [], [], []
            for m in models:
                d = m.decode(m(b))
                ps.append(d["success"])
                pd.append(d["p"][:, S.OUT_EVENTS.index("damage")])
                pr.append(d["cont"][:, S.OUT_CONT.index("progress")])
            p_succ_ens.append(torch.stack(ps).mean(0))
            p_dmg_ens.append(torch.stack(pd).mean(0))
            prog_ens.append(torch.stack(pr).mean(0))
            y_succ.append(lab.events[:, 0])
            y_dmg.append(lab.events[:, S.OUT_EVENTS.index("damage")])
            y_prog.append(lab.cont[:, S.OUT_CONT.index("progress")])
        ps_np = torch.cat(p_succ_ens).float().cpu().numpy()
        pd_np = torch.cat(p_dmg_ens).float().cpu().numpy()
        pr_np = torch.cat(prog_ens).float().cpu().numpy()
        ys_np = torch.cat(y_succ).float().cpu().numpy()
        yd_np = torch.cat(y_dmg).float().cpu().numpy()
        yp_np = torch.cat(y_prog).float().cpu().numpy()

        s_auc = _auc(ps_np, ys_np)
        d_auc = _auc(pd_np, yd_np)
        s_brier = float(np.mean((ps_np - ys_np) ** 2))
        prog_rmse = float(np.sqrt(np.mean((pr_np - yp_np) ** 2)))

        # Per-model latent recovery & individual metrics from seed 0
        ev0 = evaluate(models[0], {fam: st}).get(fam, {})
        lat_corrs = {k: round(float(v), 3) for k, v in ev0.items() if ":corr@" in k and np.isfinite(v)}
        # Effective competence score: use success AUC when both classes appear, else damage AUC, else 1 - brier
        eff_auc = s_auc if np.isfinite(s_auc) else (d_auc if np.isfinite(d_auc) else max(0.0, 1.0 - s_brier))
        per_fam[fam] = {
            "n_rows": int(st.n),
            "success_rate": round(float(ys_np.mean()), 3),
            "damage_rate": round(float(yd_np.mean()), 3),
            "success_auc": None if not np.isfinite(s_auc) else round(float(s_auc), 4),
            "damage_auc": None if not np.isfinite(d_auc) else round(float(d_auc), 4),
            "auc": round(float(eff_auc), 4),
            "success_brier": round(s_brier, 4),
            "progress_rmse": round(prog_rmse, 4),
            "latent_corrs": lat_corrs,
        }
    return per_fam


def _eval_qual_cell(args: tuple) -> dict:
    # Prevent PyTorch OpenMP thread oversubscription/deadlock across spawned MuJoCo workers
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    fam, robot, lot_mode, tp, async_s, seeds, ckpts, sha_map, trust_path, min_auc = args
    results_by_mode = {}
    for mode in ("scripted", "adaptive", "learned_gated"):
        model_cfg = (
            ModelArtifactConfig(
                checkpoint_paths=tuple(ckpts),
                sha256_manifest=dict(sha_map),
                trust_path=trust_path,
                device="cpu",
                require_verified_hash=True,
            )
            if mode == "learned_gated"
            else ModelArtifactConfig()
        )
        cfg = FactoryCellConfig(
            cell_id=f"qual-{fam}-{robot}-{mode}",
            robot=robot,
            family=fam,
            split="test",
            lot_mode=lot_mode,
            async_latency_s=float(async_s),
            task_params=dict(tp),
            policy=PolicyConfig(
                mode=mode,
                use_lot_memory=mode != "scripted",
                competence_min_auc=min_auc,
                max_inference_ms=4000.0,
            ),
            model=model_cfg,
            telemetry=TelemetryConfig(write_jsonl=False),
        )
        cell = FactoryCell(cfg)
        try:
            r = cell.run_shift(seeds, auto_recover_faults=True)
            results_by_mode[mode] = {
                "metrics": r["metrics"],
                "jobs": r["jobs"],
                "safety": r["safety"],
                "registry": cell.registry.status(),
            }
        finally:
            cell.close()

    primary_key = "good_parts_frac" if fam == "bin_clearing" else "success"
    vals = {}
    dmgs = {}
    for mode in ("scripted", "adaptive", "learned_gated"):
        by_sd = {int(j["seed"]): j for j in results_by_mode[mode]["jobs"]}
        vals[mode] = np.array([float(by_sd[s][primary_key]) if s in by_sd else 0.0 for s in seeds])
        dmgs[mode] = np.array([float(by_sd[s]["damaged"]) if s in by_sd else 0.0 for s in seeds])

    d_vs_scr = bootstrap_ci(vals["learned_gated"] - vals["scripted"])
    d_vs_adp = bootstrap_ci(vals["learned_gated"] - vals["adaptive"])
    dmg_vs_scr = bootstrap_ci(dmgs["learned_gated"] - dmgs["scripted"])
    label = f"{fam}/{robot}" + (" (lot)" if lot_mode else "") + (f" [async {int(round(async_s * 1000))}ms]" if async_s > 0 else "")
    reg = results_by_mode["learned_gated"]["registry"]
    print(
        f"[QUAL] {label:44s} | scr={vals['scripted'].mean():.3f} adp={vals['adaptive'].mean():.3f} "
        f"learned={vals['learned_gated'].mean():.3f} (d_scr={d_vs_scr[0]:+.3f}, d_adp={d_vs_adp[0]:+.3f}) | "
        f"dmg={dmgs['scripted'].mean():.2f}->{dmgs['learned_gated'].mean():.2f} | "
        f"inf_calls={reg['inference_calls']} fb={reg['fallback_count']}",
        flush=True,
    )
    return {
        "cell": label,
        "family": fam,
        "robot": robot,
        "lot_mode": lot_mode,
        "async_latency_s": float(async_s),
        "primary_metric": primary_key,
        "n": len(seeds),
        "scripted": results_by_mode["scripted"]["metrics"],
        "adaptive": results_by_mode["adaptive"]["metrics"],
        "learned_gated": results_by_mode["learned_gated"]["metrics"],
        "delta_learned_vs_scripted": {"mean": round(d_vs_scr[0], 4), "ci95": [round(d_vs_scr[1], 4), round(d_vs_scr[2], 4)]},
        "delta_learned_vs_adaptive": {"mean": round(d_vs_adp[0], 4), "ci95": [round(d_vs_adp[1], 4), round(d_vs_adp[2], 4)]},
        "delta_damage_vs_scripted": {"mean": round(dmg_vs_scr[0], 4), "ci95": [round(dmg_vs_scr[1], 4), round(dmg_vs_scr[2], 4)]},
        "registry": reg,
        "estop_latched": bool(results_by_mode["learned_gated"]["safety"].get("estop_latched")),
    }


def _eval_ablation_cell(args: tuple) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    fam, robot, lot_mode, tp, async_s, seeds, ckpt_map, sha_map, trust_path, min_auc = args
    primary_key = "good_parts_frac" if fam == "bin_clearing" else "success"
    out_m = {}
    for tag in ("typed", "generic", "nomem"):
        cfg = FactoryCellConfig(
            cell_id=f"abl-{fam}-{robot}-{tag}",
            robot=robot,
            family=fam,
            split="test",
            lot_mode=lot_mode,
            async_latency_s=float(async_s),
            task_params=dict(tp),
            policy=PolicyConfig(
                mode="learned_gated",
                use_lot_memory=True,
                competence_min_auc=min_auc,
                max_inference_ms=4000.0,
            ),
            model=ModelArtifactConfig(
                checkpoint_paths=tuple(ckpt_map[tag]),
                sha256_manifest=dict(sha_map),
                trust_path=trust_path,
                device="cpu",
                require_verified_hash=True,
            ),
            telemetry=TelemetryConfig(write_jsonl=False),
        )
        cell = FactoryCell(cfg)
        try:
            r = cell.run_shift(seeds, auto_recover_faults=True)
            mk = "good_parts_frac_mean" if primary_key == "good_parts_frac" else "first_pass_yield"
            out_m[tag] = {
                "score": round(float(r["metrics"].get(mk, 0.0)), 4),
                "damage": round(float(r["metrics"]["damage_scrap_rate"]), 4),
                "inf_calls": int(cell.registry.status()["inference_calls"]),
            }
        finally:
            cell.close()
    label = f"{fam}/{robot}" + (" (lot)" if lot_mode else "") + (f" [async {int(round(async_s * 1000))}ms]" if async_s > 0 else "")
    print(
        f"[ABL-CL] {label:44s} | typed={out_m['typed']['score']:.3f} (dmg {out_m['typed']['damage']:.2f}) | "
        f"generic={out_m['generic']['score']:.3f} (dmg {out_m['generic']['damage']:.2f}) | "
        f"nomem={out_m['nomem']['score']:.3f} (dmg {out_m['nomem']['damage']:.2f})",
        flush=True,
    )
    return {"cell": label, "family": fam, "robot": robot, "n": len(seeds), **out_m}


def render_markdown(rep: dict) -> str:
    lines = [
        "# Full-Stack `PhysMemV2` Typed-Memory Qualification Report",
        "",
        f"- **Timestamp (UTC):** {rep['timestamp_utc']}",
        f"- **Model Architecture:** `PhysMemV2(variant='typed', phys=True, n_refine={rep.get('n_refine', 0)})` (3-seed ensemble, schema `{rep['schema']}`, {rep['n_params']:,} params/model)",
        f"- **Training Device:** `{rep['train_device']}` (CUDA GB10 `bfloat16` AMP)",
        f"- **Competence Trust Gate (VAL AUC >= {rep['min_auc']:.2f}):** {rep['trusted_count']} / {len(rep['val_metrics'])} families trusted",
        "",
        "## 1. Offline VAL World-Model Metrics & 3-Way Ablation (Typed vs. Generic vs. NoMem)",
        "",
        "| Family | VAL Rows | Typed Ens Success AUC | Typed Ens Damage AUC | Typed Brier | Generic Brier | NoMem Brier | Typed Prog RMSE | Trust Tier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    generic = rep.get("val_metrics_generic", {})
    nomem = rep.get("val_metrics_nomem", {})
    for fam, m in sorted(rep["val_metrics"].items()):
        gm = generic.get(fam, {})
        nm = nomem.get(fam, {})
        sa = "-" if m["success_auc"] is None else f"{m['success_auc']:.3f}"
        da = "-" if m["damage_auc"] is None else f"{m['damage_auc']:.3f}"
        gmb = "-" if "success_brier" not in gm else f"{gm['success_brier']:.4f}"
        nmb = "-" if "success_brier" not in nm else f"{nm['success_brier']:.4f}"
        t_entry = rep["trust"].get(fam, {})
        tr = "**FULL**" if t_entry.get("trusted") else ("S1-guard" if t_entry.get("damage_trusted") else "fallback")
        lines.append(
            f"| `{fam}` | {m['n_rows']} | **{sa}** | {da} | `{m['success_brier']:.4f}` | `{gmb}` | `{nmb}` | `{m['progress_rmse']:.3f}` | {tr} |"
        )

    lines += [
        "",
        "## 2. Paired Closed-Loop Held-Out TEST Qualification (`scripted` vs. `adaptive` vs. `learned_gated`)",
        "",
        "| Cell | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Δ vs Adaptive | Damage (Scr → Learned) | Inf Calls |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rep["cells"]:
        mk = "good_parts_frac_mean" if r["primary_metric"] == "good_parts_frac" else "first_pass_yield"
        sv = r["scripted"].get(mk, 0.0)
        av = r["adaptive"].get(mk, 0.0)
        lv = r["learned_gated"].get(mk, 0.0)
        ds = r["delta_learned_vs_scripted"]["mean"]
        da = r["delta_learned_vs_adaptive"]["mean"]
        sd = r["scripted"]["damage_scrap_rate"]
        ld = r["learned_gated"]["damage_scrap_rate"]
        ic = r["registry"]["inference_calls"]
        lines.append(
            f"| `{r['cell']}` | {r['n']} | `{r['primary_metric']}` | {sv:.3f} | {av:.3f} | **{lv:.3f}** | "
            f"{ds:+.3f} | {da:+.3f} | {sd:.2f} → **{ld:.2f}** | {ic} |"
        )
    agg = rep["aggregate"]
    lines += [
        "",
        "## 3. Aggregate Full-Stack Summary",
        "",
        f"- **Cells Evaluated:** {agg['cells_total']} ({agg['total_paired_jobs']} paired held-out TEST jobs across arms, probe & Unitree G1 Dex3-1)",
        f"- **Mean Primary Score:** Scripted `{agg['mean_scripted']:.3f}` → Adaptive `{agg['mean_adaptive']:.3f}` → **`PhysMemV2 learned_gated` `{agg['mean_learned']:.3f}`** (`{agg['mean_delta_vs_scripted']:+.3f}` vs scripted, `{agg['mean_delta_vs_adaptive']:+.3f}` vs adaptive)",
        f"- **Mean Damage / Scrap Rate:** Scripted `{agg['mean_scripted_damage']:.3f}` → Adaptive `{agg['mean_adaptive_damage']:.3f}` → **`PhysMemV2 learned_gated` `{agg['mean_learned_damage']:.3f}`**",
        f"- **Total Verified Neural Inference Calls:** `{agg['total_inference_calls']}` (Fallbacks: `{agg['total_fallbacks']}`, E-STOPs: `{agg['estop_count']}`)",
        "",
    ]
    abl = rep.get("closed_loop_ablation") or []
    if abl:
        lines += [
            "## 4. Closed-Loop Held-Out TEST 3-Way Ablation (`Typed` vs. `Generic` vs. `NoMem`)",
            "",
            "| Cell | n | Typed Score (Dmg) | Generic Score (Dmg) | NoMem Score (Dmg) | Δ Typed vs Generic | Δ Typed vs NoMem |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for a in abl:
            ts, td = a["typed"]["score"], a["typed"]["damage"]
            gs, gd = a["generic"]["score"], a["generic"]["damage"]
            ns, nd = a["nomem"]["score"], a["nomem"]["damage"]
            lines.append(
                f"| `{a['cell']}` | {a['n']} | **{ts:.3f}** ({td:.2f}) | {gs:.3f} ({gd:.2f}) | {ns:.3f} ({nd:.2f}) | {ts - gs:+.3f} | {ts - ns:+.3f} |"
            )
        mt = float(np.mean([a["typed"]["score"] for a in abl]))
        mg = float(np.mean([a["generic"]["score"] for a in abl]))
        mn = float(np.mean([a["nomem"]["score"] for a in abl]))
        lines.append(f"| **Mean ({len(abl)} cells)** | - | **{mt:.3f}** | {mg:.3f} | {mn:.3f} | **{mt - mg:+.3f}** | **{mt - mn:+.3f}** |")
        lines.append("")
    zs = rep.get("zeroshot_robot_transfer") or []
    if zs:
        lines += [
            "## 5. Zero-Shot Cross-Morphology Transfer (Unseen Robot Embodiments)",
            "",
            "| Cell (Unseen Robot) | n | Metric | Scripted | Adaptive | Learned `PhysMemV2` | Δ vs Scripted | Damage (Scr → Lrn) | Calls |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in zs:
            mk = "good_parts_frac_mean" if r["primary_metric"] == "good_parts_frac" else "first_pass_yield"
            sv = r["scripted"].get(mk, 0.0)
            av = r["adaptive"].get(mk, 0.0)
            lv = r["learned_gated"].get(mk, 0.0)
            sd = r["scripted"]["damage_scrap_rate"]
            ld = r["learned_gated"]["damage_scrap_rate"]
            ic = r["registry"]["inference_calls"]
            lines.append(
                f"| `{r['cell']}` | {r['n']} | `{r['primary_metric']}` | {sv:.3f} | {av:.3f} | **{lv:.3f}** | "
                f"{lv - sv:+.3f} | {sd:.2f} → **{ld:.2f}** | {ic} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/factory/data/fullstack_v1")
    ap.add_argument("--model-dir", default="results/factory/models")
    ap.add_argument("--out-dir", default="results/factory/learned")
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--n-seeds-ens", type=int, default=3)
    ap.add_argument("--n-refine", type=int, default=0, help="Recurrent belief refinement passes for typed PhysMemV2")
    ap.add_argument("--min-auc", type=float, default=0.72)
    ap.add_argument("--qual-seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--train-only", action="store_true", help="Train, verify, and calibrate VAL trust only (skip closed-loop TEST)")
    ap.add_argument("--ablate-closed-loop", action="store_true", help="Also run closed-loop typed vs generic vs nomem on TEST")
    args = ap.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    os.environ["V2_RESULTS"] = args.model_dir
    _v2_train_mod.RESULTS = args.model_dir
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[fullstack] Training & evaluating PhysMemV2 on device={dev} (schema={S.V2_MODEL_SCHEMA}, skills={len(S.SKILLS)}, latents={S.N_LATENT})", flush=True)

    typed_ckpts: list[str] = []
    generic_ckpts: list[str] = []
    nomem_ckpts: list[str] = []
    t_train0 = time.monotonic()
    for variant, seeds in (("typed", list(range(args.n_seeds_ens))), ("generic", [0]), ("nomem", [0])):
        for sd in seeds:
            run_id = f"physmem_v2_fullstack_{variant}_s{sd}"
            ck = os.path.join(args.model_dir, "checkpoints", f"{run_id}.pt")
            if not (args.skip_train and os.path.isfile(ck)):
                t_args = SimpleNamespace(
                    data=args.data,
                    variant=variant,
                    run=run_id,
                    seed=sd,
                    lr=args.lr,
                    d=args.d,
                    steps=args.steps,
                    bs=args.bs,
                    eval_every=max(args.steps // 3, 500),
                    log_every=max(args.steps // 6, 250),
                    drop_hist=0.10,
                    tf_prob=0.50,
                    robot_balance=True,
                    no_phys=False,
                    n_refine=args.n_refine if variant == "typed" else 0,
                    no_amp=False,
                    no_test=True,
                    eval_splits="val",
                    holdout_family=None,
                    families=None,
                    max_episodes=None,
                    init=None,
                    freeze=None,
                )
                ck = v2_train_fn(t_args)
            if variant == "typed":
                typed_ckpts.append(ck)
            elif variant == "generic":
                generic_ckpts.append(ck)
            else:
                nomem_ckpts.append(ck)
    train_s = time.monotonic() - t_train0
    print(f"[fullstack] Training complete in {train_s:.1f}s", flush=True)

    # Verify all checkpoints & write SHA-256 manifest
    sha_map: dict[str, str] = {}
    verifications = []
    n_params = 0
    for ck in typed_ckpts + generic_ckpts + nomem_ckpts:
        digest = file_sha256(ck)
        sha_map[ck] = digest
        sha_map[Path(ck).name] = digest
        ver = verify_checkpoint(ck, expected_sha256=digest, device=str(dev))
        verifications.append(ver.to_dict())
        assert ver.ok, f"Checkpoint verification failed for {ck}: {ver.errors}"
        if ck in typed_ckpts:
            n_params = ver.n_params
        print(f"[verify] {Path(ck).name}: ok={ver.ok} params={ver.n_params:,} smoke={ver.smoke_latency_ms}ms sha256={digest[:12]}...", flush=True)

    manifest_path = os.path.join(args.model_dir, "sha256_manifest.json")
    Path(manifest_path).write_text(json.dumps(sha_map, indent=2), encoding="utf-8")

    # Calibrate VAL competence trust gates (strictly on VAL split!)
    val_typed = eval_ensemble_val(typed_ckpts, args.data, dev)
    val_generic = eval_ensemble_val(generic_ckpts, args.data, dev)
    val_nomem = eval_ensemble_val(nomem_ckpts, args.data, dev)
    trust_dict = {
        fam: {
            "auc": float(m["auc"]),
            "success_auc": m["success_auc"],
            "damage_auc": m["damage_auc"],
            "trusted": bool(m["auc"] >= args.min_auc),
            "damage_trusted": bool(m["damage_auc"] is not None and float(m["damage_auc"]) >= 0.80),
        }
        for fam, m in val_typed.items()
    }
    trust_path = os.path.join(args.model_dir, "trust.json")
    Path(trust_path).write_text(json.dumps(trust_dict, indent=2), encoding="utf-8")
    trusted_count = sum(1 for v in trust_dict.values() if v["trusted"])
    dmg_trusted_count = sum(1 for v in trust_dict.values() if v["damage_trusted"])
    print(f"[trust] Trusted {trusted_count}/{len(trust_dict)} FULL (min_auc={args.min_auc}), {dmg_trusted_count}/{len(trust_dict)} S1-damage-guard (>=0.80):", flush=True)
    for fam, t in sorted(trust_dict.items()):
        print(
            f"  {fam:24s}: auc={t['auc']:.3f} dmg_auc={t['damage_auc']} full={t['trusted']} s1={t['damage_trusted']} "
            f"brier(typed/gen/nomem)={val_typed[fam]['success_brier']:.4f}/"
            f"{val_generic.get(fam, {}).get('success_brier', float('nan')):.4f}/"
            f"{val_nomem.get(fam, {}).get('success_brier', float('nan')):.4f}",
            flush=True,
        )

    if args.train_only:
        val_summary = {
            "schema": S.V2_MODEL_SCHEMA,
            "n_params": n_params,
            "trusted_count": trusted_count,
            "dmg_trusted_count": dmg_trusted_count,
            "trust": trust_dict,
            "val_typed": val_typed,
            "val_generic": val_generic,
            "val_nomem": val_nomem,
        }
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        Path(args.out_dir, "val_only_summary.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
        print(f"[fullstack] --train-only complete! Trust & checkpoints archived to {args.model_dir}", flush=True)
        return

    # Paired closed-loop held-out TEST qualification (fresh seed block 8_500_000+)
    seeds = list(range(8_500_000, 8_500_000 + args.qual_seeds))
    t_qual0 = time.monotonic()
    work = [
        (fam, rob, lot, tp, async_s, seeds, typed_ckpts, sha_map, trust_path, args.min_auc)
        for fam, rob, lot, tp, async_s in QUAL_CELLS
    ]
    rows = []
    # Use 'spawn' context so child MuJoCo/PyTorch workers never inherit a CUDA-initialized fork state
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_eval_qual_cell, work):
            rows.append(r)

    abl_rows = []
    if args.ablate_closed_loop:
        ckpt_map = {"typed": typed_ckpts, "generic": generic_ckpts, "nomem": nomem_ckpts}
        abl_work = [
            (fam, rob, lot, tp, async_s, seeds, ckpt_map, sha_map, trust_path, args.min_auc)
            for fam, rob, lot, tp, async_s in ABLATION_CELLS
        ]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(abl_work)), mp_context=mp.get_context("spawn")) as ex:
            for ar in ex.map(_eval_ablation_cell, abl_work):
                abl_rows.append(ar)

    zs_rows = []
    if ZEROSHOT_ROBOT_CELLS:
        zs_work = [
            (fam, rob, lot, tp, async_s, seeds, typed_ckpts, sha_map, trust_path, args.min_auc)
            for fam, rob, lot, tp, async_s in ZEROSHOT_ROBOT_CELLS
        ]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(zs_work)), mp_context=mp.get_context("spawn")) as ex:
            for zr in ex.map(_eval_qual_cell, zs_work):
                zs_rows.append(zr)

    mk = lambda r: "good_parts_frac_mean" if r["primary_metric"] == "good_parts_frac" else "first_pass_yield"
    sc_v = [r["scripted"].get(mk(r), 0.0) for r in rows]
    ad_v = [r["adaptive"].get(mk(r), 0.0) for r in rows]
    lr_v = [r["learned_gated"].get(mk(r), 0.0) for r in rows]
    sc_d = [r["scripted"]["damage_scrap_rate"] for r in rows]
    ad_d = [r["adaptive"]["damage_scrap_rate"] for r in rows]
    lr_d = [r["learned_gated"]["damage_scrap_rate"] for r in rows]

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "schema": S.V2_MODEL_SCHEMA,
        "train_device": str(dev),
        "train_seconds": round(train_s, 2),
        "qual_seconds": round(time.monotonic() - t_qual0, 2),
        "n_params": n_params,
        "n_refine": args.n_refine,
        "min_auc": args.min_auc,
        "trusted_count": trusted_count,
        "typed_checkpoints": typed_ckpts,
        "generic_checkpoints": generic_ckpts,
        "nomem_checkpoints": nomem_ckpts,
        "sha256_manifest_path": manifest_path,
        "trust_path": trust_path,
        "verifications": verifications,
        "trust": trust_dict,
        "val_metrics": val_typed,
        "val_metrics_generic": val_generic,
        "val_metrics_nomem": val_nomem,
        "cells": rows,
        "closed_loop_ablation": abl_rows,
        "zeroshot_robot_transfer": zs_rows,
        "aggregate": {
            "cells_total": len(rows),
            "total_paired_jobs": sum(r["n"] for r in rows),
            "mean_scripted": round(float(np.mean(sc_v)), 4),
            "mean_adaptive": round(float(np.mean(ad_v)), 4),
            "mean_learned": round(float(np.mean(lr_v)), 4),
            "mean_delta_vs_scripted": round(float(np.mean(np.array(lr_v) - np.array(sc_v))), 4),
            "mean_delta_vs_adaptive": round(float(np.mean(np.array(lr_v) - np.array(ad_v))), 4),
            "mean_scripted_damage": round(float(np.mean(sc_d)), 4),
            "mean_adaptive_damage": round(float(np.mean(ad_d)), 4),
            "mean_learned_damage": round(float(np.mean(lr_d)), 4),
            "total_inference_calls": sum(r["registry"]["inference_calls"] for r in rows),
            "total_fallbacks": sum(r["registry"]["fallback_count"] for r in rows),
            "estop_count": sum(1 for r in rows if r["estop_latched"]),
        },
    }
    Path(args.out_dir, "fullstack_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.out_dir, "fullstack_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"[fullstack] DONE! Report archived to {args.out_dir}/fullstack_report.{{json,md}}", flush=True)
    print(json.dumps(report["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
