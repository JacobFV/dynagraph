"""Real-time safety supervisor, interlocks, and finite state machine for factory cells."""
from __future__ import annotations

import enum
import math
import time
from dataclasses import dataclass, field, replace
from typing import Iterable, Optional

from physmem.memory import PrivilegedInputError
from physmem.schema import ObservationEvent, Provenance
from physmem.v2.api import EmbodimentSpec, SkillCall, StepOut

from .config import SafetyEnvelopeConfig


class CellState(str, enum.Enum):
    INIT = "INIT"
    PREFLIGHT = "PREFLIGHT"
    READY = "READY"
    RUNNING = "RUNNING"
    HOLD = "HOLD"
    FAULT = "FAULT"
    ESTOP = "ESTOP"
    RECOVERY = "RECOVERY"


_VALID_TRANSITIONS: dict[CellState, set[CellState]] = {
    CellState.INIT: {CellState.PREFLIGHT, CellState.READY, CellState.ESTOP, CellState.FAULT},
    CellState.PREFLIGHT: {CellState.READY, CellState.FAULT, CellState.ESTOP},
    CellState.READY: {CellState.RUNNING, CellState.HOLD, CellState.FAULT, CellState.ESTOP, CellState.PREFLIGHT},
    CellState.RUNNING: {CellState.READY, CellState.HOLD, CellState.FAULT, CellState.ESTOP},
    CellState.HOLD: {CellState.RUNNING, CellState.READY, CellState.FAULT, CellState.ESTOP},
    CellState.FAULT: {CellState.RECOVERY, CellState.ESTOP},
    CellState.ESTOP: {CellState.RECOVERY},
    CellState.RECOVERY: {CellState.READY, CellState.ESTOP, CellState.FAULT},
}

_SPEED_KEYS = ("speed", "approach_speed", "lift_speed", "lower_speed", "press_speed")
_GRIP_KEYS = ("grip_force", "grip_max")
_DOWN_FORCE_KEYS = ("down_force", "ramp_max", "f_max")
_ABS_POS_KEYS = (
    ("x", 0),
    ("y", 1),
    ("z", 2),
    ("x0", 0),
    ("y0", 1),
    ("x1", 0),
    ("y1", 1),
)


_SOFT_RETRY_STATUSES = frozenset({
    "guard_tripped",
    "grasp_failed",
    "slipped",
    "contact_lost",
    "jammed",
    "missed",
    "incomplete",
    "placement_missed",
    "retract_incomplete",
    "latch_incomplete",
})


class SafetyViolationError(RuntimeError):
    """Raised when a non-recoverable safety interlock prevents execution."""


@dataclass(frozen=True)
class InterlockTrip:
    code: str
    severity: str  # "warn" | "fault" | "estop"
    message: str
    timestamp_utc: float = field(default_factory=time.time)
    details: dict = field(default_factory=dict)


@dataclass
class SafetyDecision:
    allowed: bool
    call: Optional[SkillCall]
    severity: str = "ok"  # "ok" | "clamped" | "rejected" | "estop"
    clamped: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


class SafetySupervisor:
    """Stateful industrial safety envelope and FSM guard.

    Every SkillCall passes through `validate_call()` before actuation, and every
    returned StepOut + event batch passes through `inspect_step()` immediately after.
    """

    def __init__(self, cfg: SafetyEnvelopeConfig):
        cfg.validate()
        self.cfg = cfg
        self.state = CellState.INIT
        self.estop_latched = False
        self.estop_reason: Optional[str] = None
        self.interlocks: list[InterlockTrip] = []
        self.audit: list[dict] = []
        self.consecutive_faults = 0
        self.consecutive_soft_retries = 0
        self.episode_collisions = 0
        self.total_calls_checked = 0
        self.total_calls_clamped = 0
        self.total_calls_rejected = 0
        self._log("init", f"state={self.state.value}")

    def _log(self, event: str, detail: str, **extra) -> None:
        self.audit.append(
            {
                "ts": time.time(),
                "state": self.state.value,
                "event": event,
                "detail": detail,
                **extra,
            }
        )

    def transition(self, target: CellState, reason: str = "") -> None:
        if target == self.state:
            return
        if self.estop_latched and target not in (CellState.RECOVERY, CellState.ESTOP):
            raise SafetyViolationError(
                f"Cannot transition to {target.value} while E-STOP is latched ({self.estop_reason})"
            )
        if target not in _VALID_TRANSITIONS[self.state]:
            raise SafetyViolationError(f"Illegal cell transition {self.state.value} -> {target.value}")
        prev = self.state
        self.state = target
        self._log("transition", f"{prev.value}->{target.value}", reason=reason)

    def reset_episode_counters(self) -> None:
        self.episode_collisions = 0
        self.consecutive_faults = 0
        self.consecutive_soft_retries = 0

    def trigger_estop(self, reason: str, source: str = "supervisor") -> InterlockTrip:
        self.estop_latched = True
        self.estop_reason = reason
        self.state = CellState.ESTOP
        trip = InterlockTrip(code="ESTOP", severity="estop", message=reason, details={"source": source})
        self.interlocks.append(trip)
        self._log("estop", reason, source=source)
        return trip

    def hold(self, reason: str = "operator_hold") -> None:
        self.transition(CellState.HOLD, reason=reason)

    def resume(self, reason: str = "operator_resume") -> None:
        if self.estop_latched:
            raise SafetyViolationError("Cannot resume while E-STOP is latched; run recover() first")
        self.transition(CellState.RUNNING, reason=reason)

    def recover(self, operator: str, reason: str = "fault_cleared") -> None:
        if not operator or not operator.strip():
            raise ValueError("Operator identity is required to clear E-STOP/FAULT")
        if self.state not in (CellState.ESTOP, CellState.FAULT, CellState.HOLD):
            return
        self.estop_latched = False
        self.estop_reason = None
        self.consecutive_faults = 0
        self.consecutive_soft_retries = 0
        self.episode_collisions = 0
        if self.state in (CellState.ESTOP, CellState.FAULT):
            self.state = CellState.RECOVERY
            self._log("recovery_start", reason, operator=operator)
        self.state = CellState.READY
        self._log("recovery_complete", reason, operator=operator)

    # ------------------------------------------------------------------ pre-actuation guard
    def validate_call(
        self,
        call: SkillCall,
        *,
        crush_ceiling_n: Optional[float] = None,
        embodiment_spec: Optional[EmbodimentSpec] = None,
    ) -> SafetyDecision:
        """Sanitize and check a SkillCall against the cell's hard safety envelope."""
        self.total_calls_checked += 1
        if self.estop_latched or self.state == CellState.ESTOP:
            self.total_calls_rejected += 1
            return SafetyDecision(False, None, severity="estop", reasons=[f"E-STOP latched: {self.estop_reason}"])
        if self.state not in (CellState.READY, CellState.RUNNING):
            self.total_calls_rejected += 1
            return SafetyDecision(False, None, severity="rejected", reasons=[f"Cell state is {self.state.value}"])
        if call.skill not in self.cfg.allowed_skills:
            self.total_calls_rejected += 1
            return SafetyDecision(False, None, severity="rejected", reasons=[f"Skill {call.skill!r} not allowed"])

        params = dict(call.params)
        clamped: list[str] = []
        reasons: list[str] = []

        # 1. Non-finite check on all numeric scalar parameters
        for k, v in params.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if not math.isfinite(float(v)):
                    self.total_calls_rejected += 1
                    return SafetyDecision(
                        False, None, severity="rejected", reasons=[f"Non-finite parameter {k}={v}"]
                    )

        # 2. Workspace geofence check for absolute world-coordinate parameters
        wmin, wmax = self.cfg.workspace_min, self.cfg.workspace_max
        for key, ax in _ABS_POS_KEYS:
            if key in params and isinstance(params[key], (int, float)) and not isinstance(params[key], bool):
                val = float(params[key])
                if not (wmin[ax] <= val <= wmax[ax]):
                    self.total_calls_rejected += 1
                    reasons.append(f"Workspace violation: {key}={val:.4f} outside [{wmin[ax]}, {wmax[ax]}]")
        if reasons:
            trip = InterlockTrip(code="WORKSPACE_GEOFENCE", severity="fault", message="; ".join(reasons))
            self.interlocks.append(trip)
            self._log("call_rejected", trip.message, skill=call.skill)
            return SafetyDecision(False, None, severity="rejected", reasons=reasons)

        # 3. Speed & force ceilings (taking tighter of cell config and robot spec)
        max_spd = self.cfg.max_speed_mps
        max_f = self.cfg.max_grip_force_n
        if embodiment_spec is not None:
            max_spd = min(max_spd, float(embodiment_spec.max_ee_speed))
            max_f = min(max_f, max(float(embodiment_spec.max_ee_force) * 2.0, 20.0))

        speed_caps = {
            "speed": max_spd,
            "approach_speed": min(self.cfg.max_approach_speed_mps, max_spd),
            "lift_speed": min(self.cfg.max_lift_speed_mps, max_spd),
            "lower_speed": min(self.cfg.max_approach_speed_mps, max_spd),
            "press_speed": min(0.1, max_spd),
        }
        for k, cap in speed_caps.items():
            if k in params and isinstance(params[k], (int, float)) and not isinstance(params[k], bool):
                val = float(params[k])
                if val <= 0:
                    if not self.cfg.clamp_instead_of_reject:
                        self.total_calls_rejected += 1
                        return SafetyDecision(False, None, severity="rejected", reasons=[f"Non-positive {k}={val}"])
                    params[k] = 0.01
                    clamped.append(f"{k}:{val:.3f}->0.010")
                elif val > cap:
                    if not self.cfg.clamp_instead_of_reject:
                        self.total_calls_rejected += 1
                        return SafetyDecision(
                            False, None, severity="rejected", reasons=[f"{k}={val:.3f} exceeds cap {cap:.3f}"]
                        )
                    params[k] = float(cap)
                    clamped.append(f"{k}:{val:.3f}->{cap:.3f}")

        # 4. Grip force & dynamic crush ceiling
        grip_cap = max_f
        if crush_ceiling_n is not None and math.isfinite(crush_ceiling_n) and crush_ceiling_n > 0:
            grip_cap = min(grip_cap, float(crush_ceiling_n))
        for k in _GRIP_KEYS:
            if k in params and isinstance(params[k], (int, float)) and not isinstance(params[k], bool):
                val = float(params[k])
                if val < 0:
                    self.total_calls_rejected += 1
                    return SafetyDecision(False, None, severity="rejected", reasons=[f"Negative {k}={val}"])
                if val > grip_cap:
                    if not self.cfg.clamp_instead_of_reject:
                        self.total_calls_rejected += 1
                        return SafetyDecision(
                            False, None, severity="rejected", reasons=[f"{k}={val:.2f}N exceeds cap {grip_cap:.2f}N"]
                        )
                    params[k] = float(grip_cap)
                    clamped.append(f"{k}:{val:.2f}->{grip_cap:.2f}")

        # 5. Downward / push force caps
        for k in _DOWN_FORCE_KEYS:
            if k in params and isinstance(params[k], (int, float)) and not isinstance(params[k], bool):
                val = float(params[k])
                if val < 0:
                    self.total_calls_rejected += 1
                    return SafetyDecision(False, None, severity="rejected", reasons=[f"Negative {k}={val}"])
                if val > self.cfg.max_down_force_n:
                    if not self.cfg.clamp_instead_of_reject:
                        self.total_calls_rejected += 1
                        return SafetyDecision(
                            False,
                            None,
                            severity="rejected",
                            reasons=[f"{k}={val:.2f}N exceeds cap {self.cfg.max_down_force_n:.2f}N"],
                        )
                    params[k] = float(self.cfg.max_down_force_n)
                    clamped.append(f"{k}:{val:.2f}->{self.cfg.max_down_force_n:.2f}")

        safe_call = replace(call, params=params) if clamped else call
        if clamped:
            self.total_calls_clamped += 1
            self._log("call_clamped", ", ".join(clamped), skill=call.skill)
            return SafetyDecision(True, safe_call, severity="clamped", clamped=clamped)
        return SafetyDecision(True, safe_call, severity="ok")

    # ------------------------------------------------------------------ post-actuation monitor
    def inspect_step(
        self,
        out: StepOut,
        wall_s: float,
        events: Iterable[ObservationEvent] = (),
        *,
        is_probe: bool = False,
    ) -> list[InterlockTrip]:
        """Audit step outcomes, sensor streams, and execution timing after every skill."""
        trips: list[InterlockTrip] = []

        # 1. Actor-boundary security check (hard E-STOP on privileged data leak)
        if self.cfg.enforce_actor_boundary:
            for ev in events:
                if ev.provenance == Provenance.PRIVILEGED_LABEL:
                    trip = self.trigger_estop(
                        f"Privileged event {ev.event_id} ({ev.property_type.name}) crossed actor boundary",
                        source="actor_boundary",
                    )
                    trips.append(trip)
                    raise PrivilegedInputError(trip.message)

        m = out.metrics or {}
        is_unstable = (
            bool(m.get("unstable", False))
            or int(m.get("sim_instabilities", 0) or 0) > 0
            or int(m.get("ejections", 0) or 0) > 0
        )
        # 2. Physics / simulator integrity violation (when solver itself is stable) -> hard E-STOP
        if int(m.get("integrity_violations", 0) or 0) > 0 and not is_unstable:
            trips.append(self.trigger_estop("Physics integrity violation detected", source="integrity_monitor"))
            return trips

        # 3. Numerical instability / ejection -> FAULT
        if is_unstable:
            reasons = m.get("unstable_reasons", [])
            trip = InterlockTrip(
                code="SIM_INSTABILITY",
                severity="fault",
                message=f"Dynamics instability detected: {reasons}",
                details={"reasons": list(reasons)},
            )
            self.interlocks.append(trip)
            trips.append(trip)
            if self.state != CellState.ESTOP:
                self.state = CellState.FAULT
                self._log("fault", trip.message, code=trip.code)

        # 4. Watchdog wall-clock limit
        if wall_s > self.cfg.max_step_wall_s:
            trip = InterlockTrip(
                code="WATCHDOG_TIMEOUT",
                severity="fault",
                message=f"Step wall time {wall_s:.2f}s exceeded watchdog {self.cfg.max_step_wall_s:.2f}s",
                details={"wall_s": wall_s, "limit_s": self.cfg.max_step_wall_s},
            )
            self.interlocks.append(trip)
            trips.append(trip)
            if self.state != CellState.ESTOP:
                self.state = CellState.FAULT
                self._log("fault", trip.message, code=trip.code)

        # 5. Contact force & F/T saturation monitoring
        max_f = float(m.get("max_robot_contact_n", 0.0) or 0.0)
        if max_f > self.cfg.max_contact_force_n:
            trip = InterlockTrip(
                code="OVER_FORCE",
                severity="warn",
                message=f"Peak robot contact {max_f:.1f}N exceeded {self.cfg.max_contact_force_n:.1f}N",
                details={"peak_n": max_f},
            )
            self.interlocks.append(trip)
            trips.append(trip)

        if int(m.get("ft_saturated", 0) or 0) > 0:
            trip = InterlockTrip(
                code="FT_SATURATED",
                severity="warn",
                message=f"Wrist F/T sensor saturated ({m.get('ft_saturated')} ticks)",
            )
            self.interlocks.append(trip)
            trips.append(trip)

        # 6. Collision ceiling
        if bool(m.get("collision", False)):
            self.episode_collisions += 1
            if self.episode_collisions > self.cfg.max_collisions_per_episode:
                trip = InterlockTrip(
                    code="COLLISION_LIMIT",
                    severity="fault",
                    message=f"Episode collisions ({self.episode_collisions}) exceeded limit {self.cfg.max_collisions_per_episode}",
                )
                self.interlocks.append(trip)
                trips.append(trip)
                if self.state != CellState.ESTOP:
                    self.state = CellState.FAULT
                    self._log("fault", trip.message, code=trip.code)

        # 7. Consecutive skill failures -> FAULT
        # Intentional light-touch tactile probes do not count as faults; guarded contact retries
        # (guard_tripped, slipped, jammed, etc.) have a separate 2x retry ceiling from hard faults.
        if not out.result.ok and not (is_probe and out.result.status in _SOFT_RETRY_STATUSES):
            if out.result.status in _SOFT_RETRY_STATUSES:
                self.consecutive_soft_retries += 1
                self.consecutive_faults = 0
                soft_lim = max(self.cfg.max_consecutive_faults * 2, 6)
                if self.consecutive_soft_retries >= soft_lim:
                    trip = InterlockTrip(
                        code="CONSECUTIVE_FAULTS",
                        severity="fault",
                        message=f"{self.consecutive_soft_retries} consecutive guarded retries (last={out.result.status})",
                    )
                    self.interlocks.append(trip)
                    trips.append(trip)
                    if self.state != CellState.ESTOP:
                        self.state = CellState.FAULT
                        self._log("fault", trip.message, code=trip.code)
            else:
                self.consecutive_faults += 1
                if self.consecutive_faults >= self.cfg.max_consecutive_faults:
                    trip = InterlockTrip(
                        code="CONSECUTIVE_FAULTS",
                        severity="fault",
                        message=f"{self.consecutive_faults} consecutive skill failures (last={out.result.status})",
                    )
                    self.interlocks.append(trip)
                    trips.append(trip)
                    if self.state != CellState.ESTOP:
                        self.state = CellState.FAULT
                        self._log("fault", trip.message, code=trip.code)
        elif out.result.ok:
            self.consecutive_faults = 0
            self.consecutive_soft_retries = 0

        return trips

    def summary(self) -> dict:
        return {
            "state": self.state.value,
            "estop_latched": self.estop_latched,
            "estop_reason": self.estop_reason,
            "calls_checked": self.total_calls_checked,
            "calls_clamped": self.total_calls_clamped,
            "calls_rejected": self.total_calls_rejected,
            "interlocks_total": len(self.interlocks),
            "interlocks_by_code": {
                code: sum(1 for t in self.interlocks if t.code == code)
                for code in sorted({t.code for t in self.interlocks})
            },
        }
