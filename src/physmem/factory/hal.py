"""Hardware Abstraction Layer (HAL) for simulation and physical robot workcells."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np

from physmem.envs import make_env
from physmem.models.v2 import spec as S
from physmem.models.v2.env_adapter import EnvAdapter
from physmem.models.v2.lot import LotEnvAdapter
from physmem.schema import ObservationEvent, Prop, Provenance
from physmem.v2.api import EffortMeter, EmbodimentSpec, SkillCall, SkillResult, StepOut, TaskSpec


@dataclass
class CellHealth:
    ok: bool
    driver: str
    robot: str
    sim_time: float
    sensor_ok: bool
    details: dict[str, Any] = field(default_factory=dict)


class CellDriver(Protocol):
    """Unified hardware/simulation driver interface enforcing the actor-legal boundary."""

    def capabilities(self) -> EmbodimentSpec: ...
    def reset(self, task: TaskSpec) -> list[ObservationEvent]: ...
    def observe(self) -> dict[str, Any]: ...
    def execute(self, call: SkillCall) -> tuple[StepOut, Optional[S.Interaction], float]: ...
    def advance_latency(self, dt_s: float) -> None: ...
    def safe_stop(self) -> None: ...
    def health(self) -> CellHealth: ...
    def close(self) -> None: ...


class SimCellDriver:
    """MuJoCo StationEnv driver behind a strict actor-legal boundary."""

    def __init__(self, family: str, *, lot_mode: bool = False):
        self.family = family
        self.lot_mode = lot_mode
        self.env = make_env(family)
        self.adapter: EnvAdapter = LotEnvAdapter(self.env) if lot_mode else EnvAdapter(self.env)
        self.task: Optional[TaskSpec] = None
        self._stopped = False

    def capabilities(self) -> EmbodimentSpec:
        spec = self.adapter.embodiment_spec()
        if spec is not None:
            return spec
        return EmbodimentSpec(
            name=self.task.robot if self.task else "probe",
            kind="arm",
            effectors=("hand",),
            gripper="parallel",
            reach_m=1.0,
            payload_kg=20.0,
            max_ee_speed=1.0,
            max_ee_force=250.0,
            dof=6,
            floating_base=False,
            source="sim-default",
        )

    def reset(self, task: TaskSpec) -> list[ObservationEvent]:
        self.task = task
        self._stopped = False
        # Clear any per-episode robot pick-failure cache so multi-job shifts never leak stale failures across jobs
        if hasattr(self.env, "_rb_pick_fail"):
            self.env._rb_pick_fail = {}
        return list(self.adapter.reset(task))

    def observe(self) -> dict[str, Any]:
        return {
            "now": self.adapter.now,
            "goal": self.env.goal(),
            "held": getattr(self.env, "held", None),
            "lot_ids": set(getattr(self.adapter, "lot_ids", ())),
            "n_calls": getattr(self.env, "n_calls", 0),
            "budget": getattr(self.env, "budget", 20),
        }

    def execute(self, call: SkillCall) -> tuple[StepOut, Optional[S.Interaction], float]:
        import mujoco

        d = getattr(self.env, "d", None)
        warn_codes = (
            mujoco.mjtWarning.mjWARN_BADQACC,
            mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_INERTIA,
        )
        prev_warns = tuple(int(d.warning[c].number) for c in warn_codes) if d is not None else (0, 0, 0)
        t0 = time.perf_counter()
        out = self.adapter.execute(call, relative=False)
        wall_s = time.perf_counter() - t0
        if d is not None:
            curr_warns = tuple(int(d.warning[c].number) for c in warn_codes)
            if any(c > p for c, p in zip(curr_warns, prev_warns)):
                out.metrics["unstable"] = True
                out.metrics["sim_instabilities"] = max(int(out.metrics.get("sim_instabilities", 0) or 0), 1)
                reasons = list(out.metrics.get("unstable_reasons", []))
                if "mujoco_solver_warning" not in reasons:
                    reasons.append("mujoco_solver_warning")
                out.metrics["unstable_reasons"] = reasons
        inter = out.result.log.get("interaction")
        return out, inter, wall_s

    def advance_latency(self, dt_s: float) -> None:
        """RoboDyna async mode (delta=1): advance MuJoCo physics while robot holds prior command."""
        if dt_s > 0.0 and hasattr(self.env, "run"):
            self.env.run(float(dt_s))

    def safe_stop(self) -> None:
        self._stopped = True
        robot = getattr(self.env, "robot", None)
        ctrl = getattr(robot, "ctrl", None)
        if ctrl is not None and hasattr(ctrl, "st"):
            for eff in list(ctrl.st):
                ctrl.st[eff]["plans"] = []

    def clear_stop(self) -> None:
        self._stopped = False

    def health(self) -> CellHealth:
        unstable = bool(getattr(self.env, "unstable", False))
        return CellHealth(
            ok=not unstable and not self._stopped,
            driver="SimCellDriver",
            robot=self.task.robot if self.task else "uninitialized",
            sim_time=float(getattr(self.env, "t", 0.0)),
            sensor_ok=not unstable,
            details={
                "family": self.family,
                "lot_mode": self.lot_mode,
                "unstable_reasons": list(getattr(self.env, "unstable_reasons", ())),
                "stopped": self._stopped,
            },
        )

    def close(self) -> None:
        self.safe_stop()
        for attr in ("renderer", "_wrist_renderer"):
            r = getattr(self.env, attr, None)
            if r is not None and hasattr(r, "close"):
                try:
                    r.close()
                except Exception:
                    pass
                setattr(self.env, attr, None)


class MockHardwareDriver:
    """Deterministic, MuJoCo-free driver for HIL testing and fault injection."""

    def __init__(
        self,
        *,
        robot: str = "mock_arm",
        family: str = "bin_clearing",
        crush_n: float = 15.0,
        inject_privileged: bool = False,
        inject_integrity_violation: bool = False,
        inject_instability: bool = False,
        inject_step_delay_s: float = 0.0,
        steps_to_succeed: int = 2,
    ):
        self.robot = robot
        self.family = family
        self.crush_n = crush_n
        self.inject_privileged = inject_privileged
        self.inject_integrity_violation = inject_integrity_violation
        self.inject_instability = inject_instability
        self.inject_step_delay_s = inject_step_delay_s
        self.steps_to_succeed = steps_to_succeed
        self.t = 0.0
        self.step_count = 0
        self.damaged = False
        self.stopped = False
        self.task: Optional[TaskSpec] = None
        self.calls_executed: list[SkillCall] = []

    def capabilities(self) -> EmbodimentSpec:
        return EmbodimentSpec(
            name=self.robot,
            kind="arm",
            effectors=("hand",),
            gripper="parallel",
            reach_m=0.85,
            payload_kg=5.0,
            max_ee_speed=1.0,
            max_ee_force=60.0,
            dof=6,
            floating_base=False,
            source="mock-hil",
        )

    def reset(self, task: TaskSpec) -> list[ObservationEvent]:
        self.task = task
        self.t = 0.0
        self.step_count = 0
        self.damaged = False
        self.stopped = False
        self.calls_executed.clear()
        ep = f"mock-{task.seed}"
        return [
            ObservationEvent(
                event_id=f"{ep}:init:pose",
                episode_id=ep,
                entity_id="part00",
                property_type=Prop.POSE3,
                value=(0.1, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0),
                variance=(1e-6,) * 7,
                frame_id="world",
                measured_at=0.0,
                received_at=0.0,
                source_id="tracker",
                provenance=Provenance.SENSOR,
            )
        ]

    def observe(self) -> dict[str, Any]:
        return {
            "now": self.t,
            "goal": {"family": self.family, "regions": {"tote": {"center": [0.2, 0.0, 0.8]}}},
            "held": None if self.step_count % 2 == 0 else "part00",
            "lot_ids": {"part00", "part01"},
            "n_calls": self.step_count,
            "budget": 10,
        }

    def execute(self, call: SkillCall) -> tuple[StepOut, Optional[S.Interaction], float]:
        t0 = time.perf_counter()
        if self.inject_step_delay_s > 0:
            time.sleep(self.inject_step_delay_s)
        self.calls_executed.append(call)
        self.step_count += 1
        self.t += 1.0
        ep = f"mock-{self.task.seed if self.task else 0}"
        events: list[ObservationEvent] = []
        if call.skill == "pick":
            gf = float(call.params.get("grip_force", 20.0))
            if gf > self.crush_n:
                self.damaged = True
            stiff = 400.0 * self.crush_n
            events.append(
                ObservationEvent(
                    event_id=f"{ep}:s{self.step_count}:stiff",
                    episode_id=ep,
                    entity_id=call.target or "part00",
                    property_type=Prop.STIFFNESS,
                    value=(stiff,),
                    variance=((0.15 * stiff) ** 2,),
                    frame_id="world",
                    measured_at=self.t,
                    received_at=self.t,
                    source_id="tactile_squeeze",
                    provenance=Provenance.SENSOR,
                )
            )
        if self.inject_privileged:
            events.append(
                ObservationEvent(
                    event_id=f"{ep}:s{self.step_count}:priv",
                    episode_id=ep,
                    entity_id="part00",
                    property_type=Prop.MASS,
                    value=(0.5,),
                    variance=(0.0,),
                    frame_id="world",
                    measured_at=self.t,
                    received_at=self.t,
                    source_id="sim_truth",
                    provenance=Provenance.PRIVILEGED_LABEL,
                )
            )
        succ = (self.step_count >= self.steps_to_succeed) and not self.damaged
        done = succ or self.step_count >= 10
        metrics = {
            "progress": 1.0 if succ else min(0.9, self.step_count / max(self.steps_to_succeed, 1)),
            "damaged": int(self.damaged),
            "collisions": 0,
            "drops": 0,
            "integrity_violations": int(self.inject_integrity_violation),
            "unstable": bool(self.inject_instability),
            "unstable_reasons": ["injected_instability"] if self.inject_instability else [],
            "max_robot_contact_n": 15.0,
            "ft_saturated": 0,
            "t": self.t,
        }
        res = SkillResult(ok=not self.inject_instability, status="done", effort=EffortMeter(energy_j=1.5), duration_s=1.0)
        wall_s = time.perf_counter() - t0
        return StepOut(events=events, result=res, done=done, success=succ, metrics=metrics, labels={}), None, wall_s

    def advance_latency(self, dt_s: float) -> None:
        if dt_s > 0.0:
            self.t += float(dt_s)

    def safe_stop(self) -> None:
        self.stopped = True

    def clear_stop(self) -> None:
        self.stopped = False

    def health(self) -> CellHealth:
        return CellHealth(
            ok=not self.stopped and not self.inject_instability,
            driver="MockHardwareDriver",
            robot=self.robot,
            sim_time=self.t,
            sensor_ok=True,
            details={"steps": self.step_count, "damaged": self.damaged, "stopped": self.stopped},
        )

    def close(self) -> None:
        self.safe_stop()
