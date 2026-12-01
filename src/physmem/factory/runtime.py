"""FactoryCell: production closed-loop orchestrator for industrial manipulation workcells."""
from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from physmem.envs import FAMILIES, family_class
from physmem.models.v2 import spec as S
from physmem.models.v2.harness import _good_parts_fraction
from physmem.schema import Prop, Provenance
from physmem.v2.api import SkillCall, TaskSpec

from .config import FactoryCellConfig
from .hal import CellDriver, SimCellDriver
from .memory import FactoryMemoryManager
from .policy import FactoryPolicy
from .registry import ModelRegistry
from .safety import CellState, SafetySupervisor
from .telemetry import JobRecord, TelemetryLogger, compute_shift_metrics


@dataclass
class PreflightResult:
    ok: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checks": self.checks, "errors": list(self.errors)}


class FactoryCell:
    """Production workcell controller combining HAL, SafetySupervisor, Memory, Policy, and Telemetry."""

    def __init__(
        self,
        cfg: FactoryCellConfig,
        *,
        driver: Optional[CellDriver] = None,
    ):
        cfg.validate()
        self.cfg = cfg
        self.driver: CellDriver = driver or SimCellDriver(cfg.family, lot_mode=cfg.lot_mode)
        self.safety = SafetySupervisor(cfg.safety)
        self.memory = FactoryMemoryManager(episode_id=f"{cfg.cell_id}-init")
        self.registry = ModelRegistry(
            cfg.model,
            min_auc=cfg.policy.competence_min_auc,
            max_inference_ms=cfg.policy.max_inference_ms,
        )
        self.policy = FactoryPolicy(cfg.policy, self.memory, self.registry)
        self.telemetry = TelemetryLogger(cfg.telemetry, cfg.cell_id)
        self.history: list[S.Interaction] = []
        self.jobs: list[JobRecord] = []
        self._active_task: Optional[TaskSpec] = None
        self._active_rng: Optional[np.random.Generator] = None
        self._active_step = 0
        self._active_done = True

    # ------------------------------------------------------------------ lifecycle & preflight
    def preflight(self) -> PreflightResult:
        """Run deterministic pre-shift readiness checks before enabling actuation."""
        self.safety.transition(CellState.PREFLIGHT, reason="preflight_start")
        checks: dict[str, dict[str, Any]] = {}
        errors: list[str] = []

        # 1. Host & physics runtime
        try:
            import mujoco
            import torch

            checks["runtime"] = {
                "ok": True,
                "host": platform.node(),
                "torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "mujoco": mujoco.__version__,
            }
        except Exception as exc:  # noqa: BLE001
            checks["runtime"] = {"ok": False, "error": repr(exc)}
            errors.append(f"Runtime check failed: {exc!r}")

        # 2. Task family & robot assets check
        if isinstance(self.driver, SimCellDriver):
            fam_ok = self.cfg.family in FAMILIES
            assets_ok = True
            assets_path = None
            if not self.cfg.robot.startswith("probe"):
                from physmem.embodiments.core import ASSETS

                assets_path = str(ASSETS)
                assets_ok = Path(ASSETS).is_dir()
            checks["cell_config"] = {
                "ok": fam_ok and assets_ok,
                "family": self.cfg.family,
                "robot": self.cfg.robot,
                "assets_dir": assets_path,
                "assets_present": assets_ok,
            }
            if not fam_ok:
                errors.append(f"Unknown task family: {self.cfg.family}")
            if not assets_ok:
                errors.append(f"Robot assets directory missing: {assets_path}")
        else:
            checks["cell_config"] = {"ok": True, "driver": type(self.driver).__name__, "robot": self.cfg.robot}

        # 3. Model registry verification (if checkpoints configured)
        if self.cfg.model.checkpoint_paths:
            loaded = self.registry.load()
            all_ok = all(v.ok for v in self.registry.verifications)
            checks["models"] = {
                "ok": all_ok,
                "loaded": loaded,
                "count": len(self.registry.planners),
                "verifications": [v.to_dict() for v in self.registry.verifications],
            }
            if not all_ok:
                if self.cfg.policy.fallback_on_model_error:
                    checks["models"]["warning"] = "One or more checkpoints failed verification; fallback policy active"
                else:
                    errors.append("Checkpoint verification failed and fallback_on_model_error is False")
        else:
            checks["models"] = {"ok": True, "loaded": False, "mode": self.cfg.policy.mode}

        # 4. Driver health check
        health = self.driver.health()
        checks["driver"] = {
            "ok": True,
            "driver": health.driver,
            "robot": health.robot,
            "details": health.details,
        }

        ok = len(errors) == 0
        if ok:
            self.safety.transition(CellState.READY, reason="preflight_passed")
        else:
            self.safety.transition(CellState.FAULT, reason="; ".join(errors))
        res = PreflightResult(ok=ok, checks=checks, errors=errors)
        self.telemetry.emit("preflight", res.to_dict())
        return res

    def _make_task(self, seed: int, task_params: Optional[dict[str, Any]] = None) -> TaskSpec:
        params = dict(self.cfg.task_params)
        if self.cfg.dressing:
            params.setdefault("dressing", self.cfg.dressing)
        if task_params:
            params.update(task_params)
        cat = family_class(self.cfg.family).category if self.cfg.family in FAMILIES else "bulk"
        return TaskSpec(
            family=self.cfg.family,
            category=cat,
            seed=int(seed),
            robot=self.cfg.robot,
            split=self.cfg.split,
            params=params,
        )

    def start_job(
        self,
        seed: int = 0,
        *,
        lot_id: Optional[str] = None,
        task_params: Optional[dict[str, Any]] = None,
        keep_lot_memory: bool = True,
    ) -> dict[str, Any]:
        """Reset workcell for a new job/lot and ingest initial sensor observations."""
        if self.safety.state == CellState.INIT:
            pre = self.preflight()
            if not pre.ok:
                raise RuntimeError(f"Preflight failed: {pre.errors}")
        if self.safety.state in (CellState.ESTOP, CellState.FAULT):
            raise RuntimeError(f"Workcell in {self.safety.state.value}; explicit recover() required before starting job")
        if self.safety.state == CellState.READY:
            self.safety.transition(CellState.RUNNING, reason=f"job_start_seed_{seed}")

        self.safety.reset_episode_counters()
        task = self._make_task(seed, task_params)
        job_id = f"{self.cfg.cell_id}-{self.cfg.family}-s{seed}"
        effective_lot = lot_id or (f"lot-{seed}" if self.cfg.lot_mode else None)
        self.memory.reset_job(job_id, lot_id=effective_lot, keep_lot_memory=keep_lot_memory)
        self.policy.reset_job()
        self.history.clear()

        init_events = self.driver.reset(task)
        obs = self.driver.observe()
        self.memory.ingest(init_events, now=float(obs.get("now", 0.0)), lot_entities=obs.get("lot_ids") or None)

        self._active_task = task
        self._active_rng = np.random.default_rng(seed * 100003 + 17)
        self._active_step = 0
        self._active_done = False
        info = {"job_id": job_id, "seed": seed, "lot_id": effective_lot, "init_events": len(init_events)}
        self.telemetry.emit("job_start", info)
        return info

    def step_once(self, explicit_call: Optional[SkillCall] = None) -> dict[str, Any]:
        """Execute a single closed-loop decision + safety check + actuation + belief update cycle."""
        if self._active_task is None or self._active_rng is None:
            raise RuntimeError("No active job; call start_job() first")
        if self.safety.state != CellState.RUNNING:
            return {"executed": False, "done": True, "reason": f"Cell state is {self.safety.state.value}"}

        if explicit_call is not None:
            crush_cap = None
            if explicit_call.target is not None:
                crush_cap = self.memory.recommended_crush_ceiling(
                    explicit_call.target,
                    use_lot=self.cfg.policy.use_lot_memory and self.cfg.lot_mode,
                    safety_factor=self.cfg.policy.crush_safety_factor,
                    z_quantile=self.cfg.policy.crush_z_quantile,
                )
            proposal_call = explicit_call
            proposal_source = "explicit"
            is_probe = False
            used_fallback = False
            inference_ms = 0.0
        else:
            prop = self.policy.propose(self.driver, self.history, self._active_rng)
            proposal_call = prop.call
            proposal_source = prop.source
            is_probe = prop.is_probe
            crush_cap = prop.crush_ceiling_n
            used_fallback = prop.used_fallback
            inference_ms = prop.inference_ms

        if proposal_call is None:
            self._active_done = True
            return {"executed": False, "done": True, "reason": "policy_complete"}

        # Pre-actuation safety validation
        decision = self.safety.validate_call(
            proposal_call,
            crush_ceiling_n=crush_cap,
            embodiment_spec=self.driver.capabilities(),
        )
        if not decision.allowed or decision.call is None:
            self.driver.safe_stop()
            self._active_done = True
            row = {
                "step": self._active_step,
                "executed": False,
                "done": True,
                "safety_severity": decision.severity,
                "reasons": decision.reasons,
                "skill": proposal_call.skill,
            }
            self.telemetry.emit("step_rejected", row)
            return row

        # RoboDyna async protocol (delta=1): advance physics during wall-clock inference latency before actuation
        if self.cfg.async_latency_s > 0.0 and hasattr(self.driver, "advance_latency"):
            self.driver.advance_latency(self.cfg.async_latency_s)

        # Actuate through HAL
        out, inter, wall_s = self.driver.execute(decision.call)
        self._active_step += 1

        # Post-actuation safety audit (raises PrivilegedInputError & latches E-STOP on boundary leak)
        trips = self.safety.inspect_step(out, wall_s, out.events, is_probe=is_probe)

        # Ingest actor-legal observations into typed WorldBelief + lot posteriors
        obs = self.driver.observe()
        self.memory.ingest(out.events, now=float(obs.get("now", 0.0)), lot_entities=obs.get("lot_ids") or None)
        self.memory.record_outcome(decision.call.target, out.result.ok, out.result.status, out.metrics)
        if inter is not None:
            self.history.append(inter)

        faulted = self.safety.state in (CellState.FAULT, CellState.ESTOP)
        if faulted:
            self.driver.safe_stop()
        done = bool(out.done or faulted)
        self._active_done = done

        step_info = {
            "step": self._active_step,
            "executed": True,
            "skill": decision.call.skill,
            "target": decision.call.target,
            "source": proposal_source,
            "is_probe": is_probe,
            "used_fallback": used_fallback,
            "inference_ms": round(inference_ms, 2),
            "clamped": decision.clamped,
            "ok": bool(out.result.ok),
            "status": out.result.status,
            "duration_s": float(out.result.duration_s),
            "wall_s": round(wall_s, 4),
            "effort_cost": float(out.result.effort.cost()),
            "progress": float(out.metrics.get("progress", 0.0) or 0.0),
            "damaged": bool(float(out.metrics.get("damaged", 0) or 0) > 0),
            "success": bool(out.success),
            "done": done,
            "interlocks": [t.code for t in trips],
            "cell_state": self.safety.state.value,
        }
        self.telemetry.emit("step", step_info)
        return step_info

    def run_job(
        self,
        seed: int = 0,
        *,
        lot_id: Optional[str] = None,
        task_params: Optional[dict[str, Any]] = None,
        keep_lot_memory: bool = False,
    ) -> JobRecord:
        """Run a complete seeded job or multi-part lot to completion or safety halt."""
        t0 = time.perf_counter()
        info = self.start_job(seed=seed, lot_id=lot_id, task_params=task_params, keep_lot_memory=keep_lot_memory)
        obs = self.driver.observe()
        max_steps = self.cfg.max_steps_per_job or int(obs.get("budget", 20))

        probes = 0
        effort_total = 0.0
        collisions = 0
        drops = 0
        interlocks = 0
        fallbacks = 0
        damaged = False
        success = False
        progress = 0.0
        fault_reason = None

        for _ in range(max_steps):
            st = self.step_once()
            if not st.get("executed", False):
                if st.get("reasons"):
                    fault_reason = "; ".join(st["reasons"])
                break
            probes += int(st.get("is_probe", False))
            effort_total += float(st.get("effort_cost", 0.0))
            interlocks += len(st.get("interlocks", ()))
            fallbacks += int(st.get("used_fallback", False))
            damaged = damaged or bool(st.get("damaged", False))
            progress = float(st.get("progress", progress))
            if st.get("success", False):
                success = True
            if st.get("done", False):
                break

        wall_total = time.perf_counter() - t0
        sim_t = float(self.driver.health().sim_time)
        stage_done = int(success and not damaged)
        stage_total = 1
        if isinstance(self.driver, SimCellDriver):
            collisions = int(self.driver.env.metrics_acc.get("collisions", 0))
            drops = int(self.driver.env.metrics_acc.get("drops", 0))
            good_frac = _good_parts_fraction(self.driver.adapter) if self.cfg.family == "bin_clearing" else float(success)
            if not np.isfinite(good_frac):
                good_frac = float(success)
            extra_m = self.driver.env.metrics_extra() if hasattr(self.driver.env, "metrics_extra") else {}
            if "stage_done" in extra_m and "stage_total" in extra_m:
                stage_done = int(extra_m["stage_done"])
                stage_total = max(1, int(extra_m["stage_total"]))
        else:
            good_frac = float(success)
        stage_prog = float(stage_done) / float(max(stage_total, 1))

        final_state = self.safety.state.value
        if self.safety.state == CellState.RUNNING:
            self.safety.transition(CellState.READY, reason="job_complete")
        elif self.safety.state in (CellState.FAULT, CellState.ESTOP) and fault_reason is None:
            fault_reason = self.safety.estop_reason or (
                self.safety.interlocks[-1].message if self.safety.interlocks else "cell_fault"
            )

        # HandsOn-aligned structured failure taxonomy
        job_ok = bool(success and not damaged)
        if job_ok:
            failure_mode = "NONE"
        elif final_state in ("FAULT", "ESTOP"):
            failure_mode = "SAFETY_FAULT"
        elif damaged:
            failure_mode = "FINE_FORCE_DAMAGE"
        elif stage_done == 0 and progress < 0.25:
            failure_mode = "CONTACT_ESTABLISHMENT"
        elif stage_total > 1 and stage_done > 0:
            failure_mode = "BIMANUAL_OR_SEQUENCING"
        else:
            failure_mode = "TIMEOUT_OR_STALL"

        rec = JobRecord(
            job_id=info["job_id"],
            cell_id=self.cfg.cell_id,
            family=self.cfg.family,
            robot=self.cfg.robot,
            seed=int(seed),
            policy_mode=self.cfg.policy.mode,
            lot_mode=self.cfg.lot_mode,
            success=job_ok,
            good_parts_frac=float(good_frac),
            damaged=damaged,
            steps=self._active_step,
            probes=probes,
            sim_time_s=sim_t,
            wall_time_s=round(wall_total, 4),
            effort_cost=round(effort_total, 4),
            collisions=collisions,
            drops=drops,
            interlock_trips=interlocks,
            fallback_count=fallbacks,
            final_state=final_state,
            fault_reason=fault_reason,
            progress=progress,
            stage_done=stage_done,
            stage_total=stage_total,
            stage_progress=round(stage_prog, 4),
            failure_mode=failure_mode,
            async_latency_s=float(self.cfg.async_latency_s),
        )
        self.jobs.append(rec)
        self.telemetry.emit("job_complete", rec.to_dict())
        return rec

    def run_shift(
        self,
        seeds: list[int],
        *,
        task_params: Optional[dict[str, Any]] = None,
        auto_recover_faults: bool = False,
    ) -> dict[str, Any]:
        """Run a multi-job production shift and return aggregated OEE KPIs + job records."""
        shift_jobs: list[JobRecord] = []
        for s in seeds:
            if self.safety.state == CellState.FAULT and auto_recover_faults:
                self.recover(operator="shift_supervisor", reason="auto_recover_between_jobs")
            elif self.safety.state in (CellState.ESTOP, CellState.FAULT):
                break
            shift_jobs.append(self.run_job(s, task_params=task_params, keep_lot_memory=False))
        summary = compute_shift_metrics(shift_jobs)
        out = {
            "cell_id": self.cfg.cell_id,
            "family": self.cfg.family,
            "robot": self.cfg.robot,
            "policy_mode": self.cfg.policy.mode,
            "lot_mode": self.cfg.lot_mode,
            "metrics": summary,
            "safety": self.safety.summary(),
            "models": self.registry.status(),
            "jobs": [j.to_dict() for j in shift_jobs],
        }
        self.telemetry.emit("shift_complete", {"metrics": summary, "safety": self.safety.summary()})
        return out

    # ------------------------------------------------------------------ operator controls
    def trigger_estop(self, reason: str, source: str = "operator") -> dict[str, Any]:
        self.driver.safe_stop()
        trip = self.safety.trigger_estop(reason, source=source)
        row = {"code": trip.code, "message": trip.message, "source": source}
        self.telemetry.emit("estop", row)
        return row

    def recover(self, operator: str, reason: str = "operator_reset") -> dict[str, Any]:
        self.safety.recover(operator=operator, reason=reason)
        if hasattr(self.driver, "clear_stop"):
            self.driver.clear_stop()
        row = {"state": self.safety.state.value, "operator": operator, "reason": reason}
        self.telemetry.emit("recover", row)
        return row

    def inject_anchor(
        self,
        entity_id: str,
        prop: Prop,
        value: tuple[float, ...],
        variance: tuple[float, ...],
        *,
        source_id: str = "digital_twin",
        frame_id: str = "world",
        provenance: Provenance = Provenance.SENSOR,
        authoritative: bool = False,
    ) -> dict[str, Any]:
        ev = self.memory.inject_anchor(
            entity_id,
            prop,
            value,
            variance,
            source_id=source_id,
            frame_id=frame_id,
            provenance=provenance,
            authoritative=authoritative,
        )
        row = {"event_id": ev.event_id, "entity_id": entity_id, "prop": prop.name, "source_id": source_id}
        self.telemetry.emit("anchor_injected", row)
        return row

    def status(self) -> dict[str, Any]:
        return {
            "cell_id": self.cfg.cell_id,
            "family": self.cfg.family,
            "robot": self.cfg.robot,
            "policy_mode": self.cfg.policy.mode,
            "state": self.safety.state.value,
            "safety": self.safety.summary(),
            "driver": self.driver.health().__dict__,
            "models": self.registry.status(),
            "jobs_completed": len(self.jobs),
            "metrics": compute_shift_metrics(self.jobs),
        }

    def close(self) -> None:
        self.driver.close()
