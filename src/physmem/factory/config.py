"""Declarative configuration schema and YAML loader for factory workcells."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from physmem.v2.api import SKILLS_V2

DEXTEROUS_SKILLS: tuple[str, ...] = (
    "dex_ffc_insert",
    "dex_zif_latch",
    "dex_tweezer_pick_place",
    "dex_driver_drive",
    "dex_tissue_retract",
    "dex_needle_pass",
)

FRONTIER_SKILLS: tuple[str, ...] = (
    "smt_micro_solder",
    "wafer_die_bond",
    "micro_harness_mate",
    "hrc_safe_assemble",
    "micro_optical_align",
    "dex_cable_cinch",
    "nano_piezo_align",
    "dex_tactile_handoff",
    "sub10um_thermal_shock",
    "dex_suture_tension",
    "sub5um_probe_card",
    "dex_bimanual_rework",
    "viscous_dispense",
    "sub2um_flexure",
    "sub1um_litho_align",
    "g1_wbc_loco_manip",
    "sub250nm_afm_lock",
    "dex_membrane_drape",
    "sub100nm_quantum_lock",
    "dex_dual_handover",
    "sub50nm_euv_lock",
    "mobile_station_handover",
)


def _load_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text) or {}
    try:
        import yaml

        return yaml.safe_load(text) or {}
    except ImportError:
        try:
            return json.loads(text) or {}
        except json.JSONDecodeError as exc:
            return _parse_simple_yaml(text, source_exc=exc)


def _dump_yaml_or_json(path: Path, data: dict[str, Any]) -> None:
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return
    try:
        import yaml

        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    except ImportError:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if s in ("null", "None", "~", ""):
        return None
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") or s.startswith("{"):
        return json.loads(s.replace("'", '"'))
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def _parse_simple_yaml(text: str, source_exc: Optional[Exception] = None) -> dict[str, Any]:
    """Minimal indentation-based YAML subset parser used only when PyYAML is not installed."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        # Strip inline comments outside quotes
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        container = stack[-1][1]
        if stripped.startswith("- "):
            if not isinstance(container, list):
                raise ConfigValidationError(f"Unexpected list item on line {idx + 1}") from source_exc
            container.append(_parse_scalar(stripped[2:]))
            continue
        if ":" not in stripped:
            raise ConfigValidationError(f"Malformed YAML line {idx + 1}: {stripped!r}") from source_exc
        key, rest = stripped.split(":", 1)
        key = key.strip()
        val_str = rest.strip()
        if val_str == "":
            # Peek next non-empty line to see if nested list or dict
            nxt_is_list = False
            for nxt in lines[idx + 1 :]:
                ns = nxt.split("#", 1)[0].strip()
                if ns:
                    nxt_is_list = ns.startswith("- ")
                    break
            child: Any = [] if nxt_is_list else {}
            container[key] = child
            stack.append((indent, child))
        else:
            container[key] = _parse_scalar(val_str)
    return root


class ConfigValidationError(ValueError):
    """Raised when a factory workcell configuration fails static validation."""


@dataclass
class SafetyEnvelopeConfig:
    """Hard operational safety limits enforced before and after every skill call."""

    workspace_min: tuple[float, float, float] = (-0.85, -0.85, 0.0)
    workspace_max: tuple[float, float, float] = (0.85, 0.85, 1.85)
    max_speed_mps: float = 1.0
    max_approach_speed_mps: float = 0.5
    max_lift_speed_mps: float = 0.6
    max_grip_force_n: float = 100.0
    max_down_force_n: float = 40.0
    max_contact_force_n: float = 250.0
    max_wrench_n: float = 1500.0
    max_collisions_per_episode: int = 5
    max_consecutive_faults: int = 4
    max_step_wall_s: float = 60.0
    max_sensor_age_s: float = 2.5
    allowed_skills: tuple[str, ...] = tuple(SKILLS_V2) + DEXTEROUS_SKILLS + FRONTIER_SKILLS
    enforce_actor_boundary: bool = True
    clamp_instead_of_reject: bool = True

    def validate(self) -> None:
        if len(self.workspace_min) != 3 or len(self.workspace_max) != 3:
            raise ConfigValidationError("workspace_min and workspace_max must be 3-tuples (x, y, z)")
        for i, ax in enumerate(("x", "y", "z")):
            if self.workspace_min[i] >= self.workspace_max[i]:
                raise ConfigValidationError(f"workspace_min.{ax} must be < workspace_max.{ax}")
        for name in (
            "max_speed_mps",
            "max_approach_speed_mps",
            "max_lift_speed_mps",
            "max_grip_force_n",
            "max_down_force_n",
            "max_contact_force_n",
            "max_wrench_n",
            "max_step_wall_s",
            "max_sensor_age_s",
        ):
            if getattr(self, name) <= 0:
                raise ConfigValidationError(f"{name} must be positive")
        if self.max_collisions_per_episode < 0 or self.max_consecutive_faults < 1:
            raise ConfigValidationError("Invalid fault or collision limit")
        if not self.allowed_skills:
            raise ConfigValidationError("allowed_skills must be non-empty")


@dataclass
class PolicyConfig:
    """Decision policy and competence-gating parameters."""

    mode: str = "adaptive"  # adaptive | learned_gated | scripted | probe_then_act | force_ramp
    use_lot_memory: bool = True
    crush_safety_factor: float = 0.70
    crush_z_quantile: float = 1.2816  # 10th percentile lower confidence bound
    probe_grip_n: float = 4.0
    probe_sigma_threshold: float = 0.55
    fallback_on_model_error: bool = True
    max_inference_ms: float = 500.0
    competence_min_auc: float = 0.80
    use_tactile_s1_regulator: bool = True

    VALID_MODES = ("adaptive", "learned_gated", "scripted", "probe_then_act", "force_ramp")

    def validate(self) -> None:
        if self.mode not in self.VALID_MODES:
            raise ConfigValidationError(f"Unknown policy mode {self.mode!r}; expected one of {self.VALID_MODES}")
        if not (0.1 <= self.crush_safety_factor <= 0.95):
            raise ConfigValidationError("crush_safety_factor must be in [0.1, 0.95]")
        if self.probe_grip_n <= 0 or self.probe_sigma_threshold <= 0:
            raise ConfigValidationError("probe_grip_n and probe_sigma_threshold must be positive")
        if self.max_inference_ms <= 0:
            raise ConfigValidationError("max_inference_ms must be positive")
        if not (0.5 <= self.competence_min_auc <= 1.0):
            raise ConfigValidationError("competence_min_auc must be in [0.5, 1.0]")


@dataclass
class ModelArtifactConfig:
    """Optional verified neural model bundle for competence-gated inference."""

    checkpoint_paths: tuple[str, ...] = ()
    sha256_manifest: dict[str, str] = field(default_factory=dict)
    trust_path: Optional[str] = None
    device: str = "cpu"
    require_verified_hash: bool = True

    def validate(self) -> None:
        if self.device not in ("cpu", "cuda", "auto"):
            raise ConfigValidationError(f"Unsupported device {self.device!r}")


@dataclass
class TelemetryConfig:
    """Structured audit logging and KPI reporting configuration."""

    log_dir: str = "results/factory/logs"
    write_jsonl: bool = True
    snapshot_belief_every: int = 10

    def validate(self) -> None:
        if self.snapshot_belief_every < 0:
            raise ConfigValidationError("snapshot_belief_every must be >= 0")


@dataclass
class FactoryCellConfig:
    """Complete declarative specification of a dynagraph factory workcell."""

    cell_id: str = "cell-01"
    robot: str = "ur5e_2f85"
    family: str = "bin_clearing"
    split: str = "test"
    lot_mode: bool = False
    dressing: Optional[str] = None
    max_steps_per_job: Optional[int] = None
    async_latency_s: float = 0.0  # RoboDyna delta=1 continuous physics evolution during policy inference latency
    task_params: dict[str, Any] = field(default_factory=dict)
    safety: SafetyEnvelopeConfig = field(default_factory=SafetyEnvelopeConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    model: ModelArtifactConfig = field(default_factory=ModelArtifactConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)

    def validate(self) -> None:
        if not self.cell_id or not self.cell_id.strip():
            raise ConfigValidationError("cell_id must be non-empty")
        if not self.robot:
            raise ConfigValidationError("robot must be non-empty")
        if not self.family:
            raise ConfigValidationError("family must be non-empty")
        if self.max_steps_per_job is not None and self.max_steps_per_job < 1:
            raise ConfigValidationError("max_steps_per_job must be >= 1")
        if self.async_latency_s < 0.0:
            raise ConfigValidationError("async_latency_s must be >= 0.0")
        self.safety.validate()
        self.policy.validate()
        self.model.validate()
        self.telemetry.validate()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["safety"]["workspace_min"] = list(self.safety.workspace_min)
        d["safety"]["workspace_max"] = list(self.safety.workspace_max)
        d["safety"]["allowed_skills"] = list(self.safety.allowed_skills)
        d["model"]["checkpoint_paths"] = list(self.model.checkpoint_paths)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactoryCellConfig":
        raw = dict(data or {})
        safety_raw = dict(raw.pop("safety", {}) or {})
        if "workspace_min" in safety_raw:
            safety_raw["workspace_min"] = tuple(float(x) for x in safety_raw["workspace_min"])
        if "workspace_max" in safety_raw:
            safety_raw["workspace_max"] = tuple(float(x) for x in safety_raw["workspace_max"])
        if "allowed_skills" in safety_raw:
            safety_raw["allowed_skills"] = tuple(str(x) for x in safety_raw["allowed_skills"])
        policy_raw = dict(raw.pop("policy", {}) or {})
        model_raw = dict(raw.pop("model", {}) or {})
        if "checkpoint_paths" in model_raw:
            model_raw["checkpoint_paths"] = tuple(str(x) for x in model_raw["checkpoint_paths"])
        telemetry_raw = dict(raw.pop("telemetry", {}) or {})
        cfg = cls(
            **raw,
            safety=SafetyEnvelopeConfig(**safety_raw),
            policy=PolicyConfig(**policy_raw),
            model=ModelArtifactConfig(**model_raw),
            telemetry=TelemetryConfig(**telemetry_raw),
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FactoryCellConfig":
        return cls.from_dict(_load_yaml_or_json(Path(path)))

    def to_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        _dump_yaml_or_json(p, self.to_dict())
