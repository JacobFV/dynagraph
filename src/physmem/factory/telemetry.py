"""Structured telemetry logging and industrial OEE/KPI aggregation."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import TelemetryConfig


@dataclass
class JobRecord:
    job_id: str
    cell_id: str
    family: str
    robot: str
    seed: int
    policy_mode: str
    lot_mode: bool
    success: bool
    good_parts_frac: float
    damaged: bool
    steps: int
    probes: int
    sim_time_s: float
    wall_time_s: float
    effort_cost: float
    collisions: int
    drops: int
    interlock_trips: int
    fallback_count: int
    final_state: str
    fault_reason: Optional[str] = None
    progress: float = 0.0
    stage_done: int = 0
    stage_total: int = 1
    stage_progress: float = 0.0
    failure_mode: str = "NONE"
    async_latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bootstrap_ci(values, n_resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compute_shift_metrics(jobs: list[JobRecord]) -> dict[str, Any]:
    """Aggregate job records into factory OEE / quality / throughput KPIs."""
    n = len(jobs)
    if n == 0:
        return {"n_jobs": 0}
    succ = np.array([float(j.success) for j in jobs])
    good = np.array([float(j.good_parts_frac) for j in jobs])
    dmg = np.array([float(j.damaged) for j in jobs])
    sim_t = np.array([float(j.sim_time_s) for j in jobs])
    wall_t = np.array([float(j.wall_time_s) for j in jobs])
    probes = np.array([float(j.probes) for j in jobs])
    steps = np.array([float(j.steps) for j in jobs])
    faults = np.array([float(j.final_state in ("FAULT", "ESTOP")) for j in jobs])
    trips = sum(j.interlock_trips for j in jobs)
    fallbacks = sum(j.fallback_count for j in jobs)
    total_sim_h = max(float(sim_t.sum()) / 3600.0, 1e-9)
    succ_sim_t = sim_t[succ > 0.5]
    stage_prog = np.array([float(j.stage_progress) for j in jobs])
    failure_counts: dict[str, int] = {}
    for j in jobs:
        if j.failure_mode and j.failure_mode != "NONE":
            failure_counts[j.failure_mode] = failure_counts.get(j.failure_mode, 0) + 1
    return {
        "n_jobs": n,
        "first_pass_yield": float(succ.mean()),
        "first_pass_yield_ci95": list(bootstrap_ci(succ)[1:]),
        "good_parts_frac_mean": float(np.nanmean(good)) if np.isfinite(good).any() else float("nan"),
        "stage_progress_mean": float(stage_prog.mean()),
        "damage_scrap_rate": float(dmg.mean()),
        "failure_taxonomy": failure_counts,
        "availability": float(1.0 - faults.mean()),
        "mean_steps": float(steps.mean()),
        "mean_probes_per_job": float(probes.mean()),
        "cycle_time_sim_s_p50": float(np.median(sim_t)),
        "cycle_time_sim_s_p95": float(np.percentile(sim_t, 95)),
        "success_cycle_time_s_p50": float(np.median(succ_sim_t)) if len(succ_sim_t) else None,
        "wall_time_s_mean": float(wall_t.mean()),
        "throughput_good_jobs_per_sim_hr": float(succ.sum() / total_sim_h),
        "interlock_trips_total": int(trips),
        "model_fallbacks_total": int(fallbacks),
    }


class TelemetryLogger:
    """Append-only structured JSONL audit & telemetry sink."""

    def __init__(self, cfg: TelemetryConfig, cell_id: str):
        self.cfg = cfg
        self.cell_id = cell_id
        self.events_buffer: list[dict[str, Any]] = []
        self.log_path: Optional[Path] = None
        if cfg.write_jsonl:
            out_dir = Path(cfg.log_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            self.log_path = out_dir / f"{cell_id}_{stamp}.jsonl"

    def emit(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        row = {
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ts": time.time(),
            "cell_id": self.cell_id,
            "kind": kind,
            **payload,
        }
        self.events_buffer.append(row)
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
        return row
