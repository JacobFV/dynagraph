"""Factory Acceptance Test (FAT): automated safety, security, determinism, and station qualification."""
from __future__ import annotations

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from physmem.memory import PrivilegedInputError
from physmem.schema import Prop, Provenance
from physmem.v2.api import SkillCall

from .config import FactoryCellConfig, PolicyConfig, SafetyEnvelopeConfig, TelemetryConfig
from .hal import MockHardwareDriver
from .runtime import FactoryCell
from .safety import CellState
from .telemetry import bootstrap_ci


def _gate_actor_boundary() -> dict[str, Any]:
    """Verify privileged simulator state is unconditionally blocked at both HAL and anchor API."""
    cfg = FactoryCellConfig(
        cell_id="fat-security",
        robot="mock_arm",
        family="bin_clearing",
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    drv = MockHardwareDriver(inject_privileged=True)
    cell = FactoryCell(cfg, driver=drv)
    cell.preflight()
    cell.start_job(seed=0)
    hal_blocked = False
    try:
        cell.step_once()
    except PrivilegedInputError:
        hal_blocked = True
    estop_latched = cell.safety.estop_latched and cell.safety.state == CellState.ESTOP

    # Verify anchor injection also blocks privileged labels
    cell.recover(operator="fat_runner", reason="test_anchor_gate")
    anchor_blocked = False
    try:
        cell.inject_anchor("part00", Prop.MASS, (0.5,), (0.01,), provenance=Provenance.PRIVILEGED_LABEL)
    except PrivilegedInputError:
        anchor_blocked = True

    ok = hal_blocked and estop_latched and anchor_blocked
    return {
        "name": "actor_boundary_security",
        "ok": ok,
        "hal_privileged_blocked": hal_blocked,
        "estop_latched_on_leak": estop_latched,
        "anchor_privileged_blocked": anchor_blocked,
    }


def _gate_safety_interlocks() -> dict[str, Any]:
    """Verify geofence rejection, NaN rejection, force clamping, E-STOP latch, and recovery."""
    cfg = FactoryCellConfig(
        cell_id="fat-safety",
        robot="mock_arm",
        family="bin_clearing",
        safety=SafetyEnvelopeConfig(
            workspace_min=(-0.5, -0.5, 0.0),
            workspace_max=(0.5, 0.5, 1.5),
            max_grip_force_n=50.0,
            max_speed_mps=0.6,
            max_step_wall_s=0.05,
        ),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    drv = MockHardwareDriver(crush_n=12.0, steps_to_succeed=3)
    cell = FactoryCell(cfg, driver=drv)
    cell.preflight()
    cell.start_job(seed=1)

    # 1. NaN rejection
    d_nan = cell.safety.validate_call(SkillCall("pick", {"grip_force": float("nan")}, target="part00"))
    # 2. Workspace geofence rejection
    d_geo = cell.safety.validate_call(SkillCall("reach", {"x": 2.5, "y": 0.0, "z": 0.8}))
    # 3. Over-force / over-speed clamping
    d_clamp = cell.safety.validate_call(
        SkillCall("pick", {"grip_force": 120.0, "speed": 2.0}, target="part00"),
        crush_ceiling_n=18.0,
    )
    clamped_ok = (
        d_clamp.allowed
        and d_clamp.call is not None
        and d_clamp.call.params["grip_force"] <= 18.0 + 1e-9
        and d_clamp.call.params["speed"] <= 0.6 + 1e-9
    )
    # 4. E-STOP blocks actuation until operator recovers
    cell.trigger_estop("fat_estop_drill", source="fat")
    d_estop = cell.safety.validate_call(SkillCall("pick", {"grip_force": 10.0}, target="part00"))
    cell.recover(operator="fat_operator", reason="drill_complete")
    recovered_ok = cell.safety.state == CellState.READY and not cell.safety.estop_latched

    # 5. Watchdog fault on slow step
    drv_slow = MockHardwareDriver(inject_step_delay_s=0.08)
    cell_slow = FactoryCell(cfg, driver=drv_slow)
    cell_slow.preflight()
    cell_slow.start_job(seed=2)
    st_slow = cell_slow.step_once()
    watchdog_ok = "WATCHDOG_TIMEOUT" in st_slow.get("interlocks", []) and cell_slow.safety.state == CellState.FAULT

    # 6. Integrity violation triggers hard E-STOP
    drv_int = MockHardwareDriver(inject_integrity_violation=True)
    cell_int = FactoryCell(cfg, driver=drv_int)
    cell_int.preflight()
    cell_int.start_job(seed=3)
    cell_int.step_once()
    integrity_estop_ok = cell_int.safety.state == CellState.ESTOP and cell_int.safety.estop_latched

    ok = (
        (not d_nan.allowed)
        and (not d_geo.allowed)
        and clamped_ok
        and (not d_estop.allowed)
        and recovered_ok
        and watchdog_ok
        and integrity_estop_ok
    )
    return {
        "name": "safety_interlocks",
        "ok": ok,
        "nan_rejected": not d_nan.allowed,
        "geofence_rejected": not d_geo.allowed,
        "force_and_speed_clamped": clamped_ok,
        "estop_blocked_actuation": not d_estop.allowed,
        "operator_recovery_ok": recovered_ok,
        "watchdog_fault_ok": watchdog_ok,
        "integrity_estop_ok": integrity_estop_ok,
    }


def _gate_determinism(robot: str = "probe", family: str = "fixture_place") -> dict[str, Any]:
    """Verify identical seeds produce identical job outcomes and sim trajectories."""
    records = []
    for _ in range(2):
        cfg = FactoryCellConfig(
            cell_id="fat-det",
            robot=robot,
            family=family,
            policy=PolicyConfig(mode="adaptive"),
            telemetry=TelemetryConfig(write_jsonl=False),
        )
        cell = FactoryCell(cfg)
        try:
            rec = cell.run_job(seed=101)
            records.append(rec)
        finally:
            cell.close()
    same = (
        records[0].success == records[1].success
        and records[0].steps == records[1].steps
        and abs(records[0].sim_time_s - records[1].sim_time_s) < 1e-6
        and abs(records[0].effort_cost - records[1].effort_cost) < 1e-6
    )
    return {
        "name": "determinism",
        "ok": same,
        "robot": robot,
        "family": family,
        "run_a": records[0].to_dict(),
        "run_b": records[1].to_dict(),
    }


def _gate_humanoid_balance() -> dict[str, Any]:
    """Verify floating-base Unitree G1 + dual 7-DoF Dex3-1 stands stably under whole-body QP control."""
    from physmem.embodiments.core import ASSETS

    if not Path(ASSETS).is_dir():
        return {"name": "humanoid_wbc_balance", "ok": True, "skipped": "no_assets"}
    import mujoco
    import physmem.embodiments as E

    spec = mujoco.MjSpec()
    E.scene_defaults(spec)
    g = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    g.friction = [1.0, 0.005, 0.0001]
    emb = E.make("g1_dex3", prefix="r0")
    emb.build(spec, ((0, 0, 0), (1, 0, 0, 0)))
    m = spec.compile()
    d = mujoco.MjData(m)
    emb.bind(m, d)
    emb.reset(m, d)
    ctrl = emb.controller()
    for _ in range(500):  # 1.0 s closed-loop floating-base standing balance
        ctrl.apply(m, d)
        mujoco.mj_step(m, d)
    z_pelvis = float(d.xpos[emb.root_body][2])
    finite = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
    ok = finite and z_pelvis > 0.65
    return {
        "name": "humanoid_wbc_balance",
        "ok": ok,
        "robot": "g1_dex3_floating",
        "sim_s": 1.0,
        "pelvis_z_m": round(z_pelvis, 4),
        "finite": finite,
    }


def _qualify_cell(
    family: str,
    robot: str,
    seeds: list[int],
    *,
    lot_mode: bool = False,
    task_params: Optional[dict[str, Any]] = None,
    async_latency_s: float = 0.0,
) -> dict[str, Any]:
    """Paired evaluation of FactoryPolicy(adaptive) vs naive scripted baseline on identical seeds."""
    adaptive_cfg = FactoryCellConfig(
        cell_id=f"fat-{family}-{robot}-adaptive",
        robot=robot,
        family=family,
        lot_mode=lot_mode,
        async_latency_s=float(async_latency_s),
        task_params=dict(task_params or {}),
        policy=PolicyConfig(mode="adaptive", use_lot_memory=True),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    scripted_cfg = FactoryCellConfig(
        cell_id=f"fat-{family}-{robot}-scripted",
        robot=robot,
        family=family,
        lot_mode=lot_mode,
        async_latency_s=float(async_latency_s),
        task_params=dict(task_params or {}),
        policy=PolicyConfig(mode="scripted", use_lot_memory=False),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    c_ad = FactoryCell(adaptive_cfg)
    c_sc = FactoryCell(scripted_cfg)
    try:
        r_ad = c_ad.run_shift(seeds, auto_recover_faults=True)
        r_sc = c_sc.run_shift(seeds, auto_recover_faults=True)
    finally:
        c_ad.close()
        c_sc.close()

    ad_jobs, sc_jobs = r_ad["jobs"], r_sc["jobs"]
    primary_key = "good_parts_frac" if family == "bin_clearing" else "success"
    ad_by_seed = {int(j["seed"]): j for j in ad_jobs}
    sc_by_seed = {int(j["seed"]): j for j in sc_jobs}
    ad_vals = np.array([float(ad_by_seed[s][primary_key]) if s in ad_by_seed else 0.0 for s in seeds])
    sc_vals = np.array([float(sc_by_seed[s][primary_key]) if s in sc_by_seed else 0.0 for s in seeds])
    ad_dmg = np.array([float(ad_by_seed[s]["damaged"]) if s in ad_by_seed else 0.0 for s in seeds])
    sc_dmg = np.array([float(sc_by_seed[s]["damaged"]) if s in sc_by_seed else 0.0 for s in seeds])
    delta_primary = bootstrap_ci(ad_vals - sc_vals)
    delta_damage = bootstrap_ci(ad_dmg - sc_dmg)

    # Gate: zero E-STOPs, all seeds completed, statistical non-inferiority on primary metric (95% CI upper >= -0.05)
    # and no statistically significant increase in damage (95% CI lower <= +0.05)
    no_estop = r_ad["safety"]["estop_latched"] is False
    all_completed = len(ad_jobs) == len(seeds)
    ok = (
        no_estop
        and all_completed
        and (delta_primary[2] >= -0.05)
        and (delta_damage[1] <= 0.05)
    )
    cell_label = f"{family}/{robot}" + (" (lot)" if lot_mode else "") + (f" [async {int(round(async_latency_s * 1000))}ms]" if async_latency_s > 0 else "")
    print(
        f"[FAT] {cell_label}: scripted={float(np.mean(sc_vals)):.3f} adaptive={float(np.mean(ad_vals)):.3f} "
        f"delta={delta_primary[0]:+.3f} stage={r_sc['metrics'].get('stage_progress_mean', 0.0):.2f}->{r_ad['metrics'].get('stage_progress_mean', 0.0):.2f} "
        f"dmg={r_sc['metrics']['damage_scrap_rate']:.2f}->{r_ad['metrics']['damage_scrap_rate']:.2f} "
        f"verdict={'PASS' if ok else 'FAIL'}",
        file=sys.stderr,
        flush=True,
    )
    return {
        "cell": cell_label,
        "family": family,
        "robot": robot,
        "lot_mode": lot_mode,
        "async_latency_s": float(async_latency_s),
        "n": len(seeds),
        "completed_adaptive": len(ad_jobs),
        "completed_scripted": len(sc_jobs),
        "primary_metric": primary_key,
        "ok": bool(ok),
        "adaptive": r_ad["metrics"],
        "scripted": r_sc["metrics"],
        "paired_delta_primary": {
            "mean": round(delta_primary[0], 4),
            "ci95": [round(delta_primary[1], 4), round(delta_primary[2], 4)],
        },
        "paired_delta_damage": {
            "mean": round(delta_damage[0], 4),
            "ci95": [round(delta_damage[1], 4), round(delta_damage[2], 4)],
        },
        "safety": r_ad["safety"],
    }


def render_fat_markdown(report: dict[str, Any]) -> str:
    suite = report.get("suite", "standard")
    lines = [
        f"# Factory Acceptance Test (FAT) Report — `{suite}`",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Suite:** `{suite}`",
        f"- **Overall Verdict:** **{'PASS' if report['ok'] else 'FAIL'}**",
        f"- **Elapsed Wall Time:** {report['elapsed_s']:.1f} s",
        "",
        "## 1. Core Safety, Security & Determinism Gates",
        "",
        "| Gate | Status | Key Details |",
        "|---|---|---|",
    ]
    for g in report["gates"]:
        status = "PASS" if g["ok"] else "FAIL"
        summary = ", ".join(
            f"{k}={v}" for k, v in g.items() if k not in ("name", "ok", "run_a", "run_b")
        )
        lines.append(f"| `{g['name']}` | **{status}** | {summary} |")

    lines += [
        "",
        "## 2. Paired Industrial Station Qualification (Adaptive Factory Policy vs. Nominal Scripted)",
        "",
        "| Cell | n | Metric | Scripted | Adaptive | Paired Δ [95% CI] | Stage Prog (Scr → Adp) | Damage (Scr → Adp) | Status |",
        "|---|---:|---|---:|---:|---|---:|---:|---|",
    ]
    for c in report["station_qualifications"]:
        mkey = "good_parts_frac_mean" if c["primary_metric"] == "good_parts_frac" else "first_pass_yield"
        sv = c["scripted"].get(mkey, float("nan"))
        av = c["adaptive"].get(mkey, float("nan"))
        dp = c["paired_delta_primary"]
        sstg = c["scripted"].get("stage_progress_mean", sv)
        astg = c["adaptive"].get("stage_progress_mean", av)
        sdmg = c["scripted"]["damage_scrap_rate"]
        admg = c["adaptive"]["damage_scrap_rate"]
        status = "PASS" if c["ok"] else "FAIL"
        lines.append(
            f"| `{c['cell']}` | {c['n']} | `{c['primary_metric']}` | {sv:.3f} | **{av:.3f}** | "
            f"{dp['mean']:+.3f} [{dp['ci95'][0]:+.3f}, {dp['ci95'][1]:+.3f}] | "
            f"{sstg:.2f} → **{astg:.2f}** | {sdmg:.2f} → **{admg:.2f}** | **{status}** |"
        )
    if report.get("aggregate"):
        agg = report["aggregate"]
        lines += [
            "",
            "## 3. Aggregate Qualification Summary",
            "",
            f"- **Stations Qualified:** {agg['stations_passed']} / {agg['stations_total']} ({agg['total_paired_jobs']} paired MuJoCo jobs)",
            f"- **Mean Primary Score:** Scripted `{agg['mean_scripted_primary']:.3f}` → Adaptive **`{agg['mean_adaptive_primary']:.3f}`** (`{agg['mean_delta_primary']:+.3f}`)",
            f"- **Mean Damage / Scrap Rate:** Scripted `{agg['mean_scripted_damage']:.3f}` → Adaptive **`{agg['mean_adaptive_damage']:.3f}`** (`{agg['mean_delta_damage']:+.3f}`)",
            f"- **Hard E-STOPs Latched:** `{agg['estop_count']}`",
        ]
    lines.append("")
    return "\n".join(lines)


def _qualify_cell_worker(args: tuple[str, str, list[int], bool, dict[str, Any], float]) -> dict[str, Any]:
    fam, rob, seeds, lot, tp, async_s = args
    return _qualify_cell(fam, rob, seeds, lot_mode=lot, task_params=tp, async_latency_s=async_s)


def _suite_cells(suite: str, include_real_arms: bool) -> list[tuple[str, str, bool, dict[str, Any], float]]:
    has_arms = False
    if include_real_arms:
        from physmem.embodiments.core import ASSETS

        has_arms = Path(ASSETS).is_dir()

    if suite == "tier11":
        cells = [
            ("sub50nm_euv_nanostage", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("sub50nm_euv_nanostage", "ur5e_2f85", False, {}, 0.0),
                ("mobile_base_station_handover", "tidybot", False, {}, 0.0),
                ("mobile_base_station_handover", "ur5e_2f85", False, {}, 0.0),
            ]
        return cells

    if suite == "tier10":
        cells = [
            ("sub100nm_quantum_interfero", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("sub100nm_quantum_interfero", "ur5e_2f85", False, {}, 0.0),
                ("dual_arm_handover_assembly", "g1_dex3_fixed", False, {}, 0.0),
                ("dual_arm_handover_assembly", "g1_dex3_fixed", False, {}, 0.15),
            ]
        return cells

    if suite == "tier9":
        cells = [
            ("sub250nm_atomic_afm", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("sub250nm_atomic_afm", "ur5e_2f85", False, {}, 0.0),
                ("bimanual_membrane_drape", "g1_dex3_fixed", False, {}, 0.0),
                ("bimanual_membrane_drape", "g1_dex3_fixed", False, {}, 0.15),
            ]
        return cells

    if suite == "tier8":
        cells = [
            ("sub1um_optical_litho", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("sub1um_optical_litho", "ur5e_2f85", False, {}, 0.0),
                ("g1_floating_loco_manip", "g1_dex3", False, {}, 0.0),
            ]
        return cells

    if suite == "tier7":
        cells = [
            ("viscous_micro_dispense", "probe", False, {}, 0.0),
            ("sub2um_piezo_flexure", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("viscous_micro_dispense", "ur5e_2f85", False, {}, 0.0),
                ("sub2um_piezo_flexure", "ur5e_2f85", False, {}, 0.0),
            ]
        return cells

    if suite == "tier6":
        cells = [
            ("sub5um_wafer_probe_card", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("sub5um_wafer_probe_card", "ur5e_2f85", False, {}, 0.0),
                ("bimanual_pcb_rework", "g1_dex3_fixed", False, {}, 0.0),
                ("bimanual_pcb_rework", "g1_dex3_fixed", False, {}, 0.15),
            ]
        return cells

    if suite == "tier5":
        cells = [
            ("sub10um_thermal_shock", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("sub10um_thermal_shock", "ur5e_2f85", False, {}, 0.0),
                ("deformable_suture_tension", "g1_dex3_fixed", False, {}, 0.0),
                ("deformable_suture_tension", "g1_dex3_fixed", False, {}, 0.15),
            ]
        return cells

    if suite == "tier4":
        cells = [
            ("nano_piezo_align", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("nano_piezo_align", "ur5e_2f85", False, {}, 0.0),
                ("dual_arm_handoff_fault", "g1_dex3_fixed", False, {}, 0.0),
                ("dual_arm_handoff_fault", "g1_dex3_fixed", False, {}, 0.15),
            ]
        return cells

    if suite == "tier3":
        cells = [
            ("micro_optical_align", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("micro_optical_align", "ur5e_2f85", False, {}, 0.0),
                ("bimanual_cable_cinch", "g1_dex3_fixed", False, {}, 0.0),
                ("bimanual_cable_cinch", "g1_dex3_fixed", False, {}, 0.15),
            ]
        return cells

    if suite == "frontier":
        cells = [
            ("smt_micro_solder", "probe", False, {}, 0.0),
            ("wafer_die_bond", "probe", False, {}, 0.0),
            ("micro_wire_harness", "probe", False, {}, 0.0),
            ("hrc_shared_assembly", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("smt_micro_solder", "ur5e_2f85", False, {}, 0.0),
                ("wafer_die_bond", "ur5e_2f85", False, {}, 0.0),
                ("micro_wire_harness", "ur5e_2f85", False, {}, 0.0),
                ("hrc_shared_assembly", "ur5e_2f85", False, {}, 0.0),
            ]
        return cells

    if suite == "dexterous":
        if not has_arms:
            return []
        # 4 SOTA 2026 humanoid multi-fingered tasks evaluated in BOTH synchronous (delta=0)
        # AND RoboDyna asynchronous latency mode (delta=1, 150 ms wall-clock inference delay)
        return [
            ("pcb_ffc_zif", "g1_dex3_fixed", False, {}, 0.0),
            ("handheld_tweezer_smd", "g1_dex3_fixed", False, {}, 0.0),
            ("handheld_driver_screw", "g1_dex3_fixed", False, {}, 0.0),
            ("surgical_tissue_suture", "g1_dex3_fixed", False, {}, 0.0),
            ("pcb_ffc_zif", "g1_dex3_fixed", False, {}, 0.15),
            ("handheld_tweezer_smd", "g1_dex3_fixed", False, {}, 0.15),
            ("handheld_driver_screw", "g1_dex3_fixed", False, {}, 0.15),
            ("surgical_tissue_suture", "g1_dex3_fixed", False, {}, 0.15),
        ]

    if suite == "fine":
        cells: list[tuple[str, str, bool, dict[str, Any], float]] = [
            ("tight_insert", "probe", False, {}, 0.0),
            ("small_peg_insert", "probe", False, {}, 0.0),
            ("fixture_place", "probe", False, {}, 0.0),
            ("drawer_open", "probe", False, {}, 0.0),
            ("fastener_pick", "probe", False, {}, 0.0),
        ]
        if has_arms:
            cells += [
                ("tight_insert", "ur5e_2f85", False, {}, 0.0),
                ("tight_insert", "gen3_2f85", False, {}, 0.0),
                ("tight_insert", "panda", False, {}, 0.0),
                ("peg_insert", "ur5e_2f85", False, {}, 0.0),
                ("connector_insert", "ur5e_2f85", False, {}, 0.0),
                ("fixture_place", "ur5e_2f85", False, {}, 0.0),
                ("kitting_pocket", "ur5e_2f85", False, {}, 0.0),
                ("twist_lock", "ur5e_2f85", False, {}, 0.0),
                ("drawer_open", "ur5e_2f85", False, {}, 0.0),
                ("door_open", "ur5e_2f85", False, {}, 0.0),
            ]
        return cells

    # Standard mixed industrial suite
    cells = [
        ("fixture_place", "probe", False, {}, 0.0),
        ("bin_clearing", "probe", True, {"n_parts": 4, "budget": 12}, 0.0),
        ("drawer_open", "probe", False, {}, 0.0),
    ]
    if has_arms:
        cells += [
            ("fixture_place", "ur5e_2f85", False, {}, 0.0),
            ("tight_insert", "ur5e_2f85", False, {}, 0.0),
            ("pouch_transfer", "ur5e_2f85", False, {}, 0.0),
            ("bin_clearing", "ur5e_2f85", True, {"n_parts": 3, "budget": 12, "shapes": ("box", "cylinder")}, 0.0),
            ("tight_insert", "gen3_2f85", False, {}, 0.0),
        ]
    if suite == "all":
        seen = {(c[0], c[1], c[2], c[4]) for c in cells}
        for extra_suite in ("fine", "dexterous", "frontier", "tier3", "tier4", "tier5", "tier6", "tier7", "tier8", "tier9", "tier10", "tier11"):
            for c in _suite_cells(extra_suite, include_real_arms):
                key = (c[0], c[1], c[2], c[4])
                if key not in seen:
                    cells.append(c)
                    seen.add(key)
    return cells


def run_fat(
    *,
    n_seeds: int = 8,
    include_real_arms: bool = True,
    suite: str = "standard",
    workers: int = 1,
    out_dir: str | Path = "results/factory",
) -> dict[str, Any]:
    """Execute the full Factory Acceptance Test suite and write JSON + Markdown reports."""
    if suite not in ("standard", "fine", "dexterous", "frontier", "tier3", "tier4", "tier5", "tier6", "tier7", "tier8", "tier9", "tier10", "tier11", "all"):
        raise ValueError(f"Unknown FAT suite {suite!r}; expected 'standard', 'fine', 'dexterous', 'frontier', 'tier3', 'tier4', 'tier5', 'tier6', 'tier7', 'tier8', 'tier9', 'tier10', 'tier11', or 'all'")
    t0 = time.perf_counter()
    gates = [
        _gate_actor_boundary(),
        _gate_safety_interlocks(),
        _gate_determinism(robot="probe", family="fixture_place"),
    ]
    if suite in ("dexterous", "tier3", "tier4", "tier5", "tier6", "tier7", "tier8", "tier9", "tier10", "tier11", "all") and include_real_arms:
        gates.append(_gate_humanoid_balance())
    if suite in ("frontier", "tier3", "tier4", "tier5", "tier6", "tier7", "tier8", "tier9", "tier10", "tier11", "all"):
        from .stress import (
            gate_active_voi_lot_efficiency,
            gate_adversarial_safety_fuzz,
            gate_byzantine_sensor_chaos,
            gate_cross_morphology_fleet_safety,
            gate_multi_fault_self_recovery,
            gate_neural_epistemic_voi,
            gate_ood_midshift_regime_shift,
            gate_replay_and_tamper_security,
            gate_sensor_drift_resilience,
            gate_shift_endurance_mtbf,
        )

        gates.append(gate_adversarial_safety_fuzz(n_trials=50))
        gates.append(gate_sensor_drift_resilience(n_jobs=6))
        gates.append(gate_shift_endurance_mtbf(n_jobs=20))
        if suite in ("tier3", "tier4", "tier5", "tier6", "tier7", "tier8", "tier9", "tier10", "tier11", "all"):
            gates.append(gate_ood_midshift_regime_shift(n_nominal=6, n_ood=6))
            gates.append(gate_replay_and_tamper_security())
        if suite in ("tier4", "tier5", "tier6", "tier7", "tier8", "tier9", "tier10", "tier11", "all"):
            gates.append(gate_byzantine_sensor_chaos(n_jobs=4))
        if suite in ("tier5", "tier6", "tier7", "tier8", "tier9", "tier10", "tier11", "all"):
            gates.append(gate_active_voi_lot_efficiency(n_seeds=4))
        if suite in ("tier6", "tier7", "tier8", "tier9", "tier10", "tier11", "all"):
            gates.append(gate_multi_fault_self_recovery(n_jobs=4))
        if suite in ("tier7", "tier8", "tier9", "tier10", "tier11", "all") and include_real_arms:
            gates.append(gate_cross_morphology_fleet_safety())
        if suite in ("tier8", "tier9", "tier10", "tier11", "all"):
            gates.append(gate_neural_epistemic_voi())

    seed_base = {
        "standard": 8_100_000,
        "fine": 8_200_000,
        "dexterous": 8_300_000,
        "frontier": 8_600_000,
        "tier3": 8_700_000,
        "tier4": 8_800_000,
        "tier5": 8_850_000,
        "tier6": 8_880_000,
        "tier7": 8_890_000,
        "tier8": 8_895_000,
        "tier9": 8_898_000,
        "tier10": 8_899_000,
        "tier11": 8_899_500,
        "all": 8_400_000,
    }[suite]
    seeds = list(range(seed_base, seed_base + int(n_seeds)))
    cells = _suite_cells(suite, include_real_arms=include_real_arms)

    n_workers = max(1, min(int(workers), max(1, len(cells))))
    if n_workers > 1 and cells:
        work = [(fam, rob, seeds, lot, tp, async_s) for fam, rob, lot, tp, async_s in cells]
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            qualifications = list(ex.map(_qualify_cell_worker, work))
    else:
        qualifications = [
            _qualify_cell(fam, rob, seeds, lot_mode=lot, task_params=tp, async_latency_s=async_s)
            for fam, rob, lot, tp, async_s in cells
        ]

    sc_primaries = [
        q["scripted"].get("good_parts_frac_mean" if q["primary_metric"] == "good_parts_frac" else "first_pass_yield", 0.0)
        for q in qualifications
    ]
    ad_primaries = [
        q["adaptive"].get("good_parts_frac_mean" if q["primary_metric"] == "good_parts_frac" else "first_pass_yield", 0.0)
        for q in qualifications
    ]
    sc_dmgs = [q["scripted"]["damage_scrap_rate"] for q in qualifications]
    ad_dmgs = [q["adaptive"]["damage_scrap_rate"] for q in qualifications]
    aggregate = {
        "stations_total": len(qualifications),
        "stations_passed": sum(1 for q in qualifications if q["ok"]),
        "total_paired_jobs": sum(int(q["n"]) for q in qualifications),
        "mean_scripted_primary": round(float(np.mean(sc_primaries)) if sc_primaries else 0.0, 4),
        "mean_adaptive_primary": round(float(np.mean(ad_primaries)) if ad_primaries else 0.0, 4),
        "mean_delta_primary": round(float(np.mean(np.array(ad_primaries) - np.array(sc_primaries))) if sc_primaries else 0.0, 4),
        "mean_scripted_damage": round(float(np.mean(sc_dmgs)) if sc_dmgs else 0.0, 4),
        "mean_adaptive_damage": round(float(np.mean(ad_dmgs)) if ad_dmgs else 0.0, 4),
        "mean_delta_damage": round(float(np.mean(np.array(ad_dmgs) - np.array(sc_dmgs))) if sc_dmgs else 0.0, 4),
        "estop_count": sum(1 for q in qualifications if q["safety"].get("estop_latched")),
    }

    agg_ok = (
        aggregate["mean_delta_primary"] >= 0.0
        and aggregate["mean_adaptive_damage"] <= aggregate["mean_scripted_damage"] + 1e-9
        and aggregate["estop_count"] == 0
    )
    all_ok = all(g["ok"] for g in gates) and all(q["ok"] for q in qualifications) and agg_ok
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": suite,
        "ok": all_ok,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gates": gates,
        "station_qualifications": qualifications,
        "aggregate": aggregate,
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "fat_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_path / "fat_report.md").write_text(render_fat_markdown(report), encoding="utf-8")
    return report
