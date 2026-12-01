"""Factory memory manager: actor-legal WorldBelief + Bayesian lot physical posteriors."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from physmem.envs.base import STIFF_FRAGILE, STIFF_PER_N, TACTILE_LOG_SIGMA
from physmem.envs.sensors import VISION_LOG_SIGMA
from physmem.frames import Frame2, Frame3
from physmem.memory import PrivilegedInputError, WorldBelief
from physmem.schema import EntityDescriptor, EntityType, ObservationEvent, Prop, Provenance


@dataclass
class CrushPosterior:
    """Conjugate log-normal Bayesian belief over an entity or lot's crush limit (N per pad).

    Updated strictly from actor-legal sensor streams (vision_material prior + tactile_squeeze).
    """

    log_mu: float = math.log(40.0)
    log_var: float = 1.2 ** 2
    n_vision: int = 0
    n_tactile: int = 0
    robust_tactile_hits: int = 0
    fragile_tactile_hits: int = 0
    robust_vision_hits: int = 0
    fragile_vision_hits: int = 0
    drift_resets: int = 0
    last_stiffness_n_m: Optional[float] = None
    last_source: Optional[str] = None

    @property
    def log_sigma(self) -> float:
        return math.sqrt(max(self.log_var, 1e-9))

    @property
    def is_robust_confirmed(self) -> bool:
        return self.robust_tactile_hits > 0 and self.fragile_tactile_hits == 0

    def update_stiffness(self, stiffness_n_m: float, source_id: str, *, surprise_z_thresh: float = 3.0) -> None:
        if not math.isfinite(stiffness_n_m) or stiffness_n_m <= 0:
            return
        self.last_stiffness_n_m = float(stiffness_n_m)
        self.last_source = source_id
        if source_id == "tactile_squeeze":
            is_robust_obs = stiffness_n_m >= STIFF_FRAGILE
            obs_mu = math.log(500.0) if is_robust_obs else math.log(max(stiffness_n_m / STIFF_PER_N, 1.0))
            obs_var = (0.25 ** 2) if is_robust_obs else (TACTILE_LOG_SIGMA ** 2)
            # Online Mahalanobis surprise drift-reset: if an unannounced mid-lot material regime shift
            # arrives (> 3 sigma from calibrated tactile posterior), immediately re-center on the new regime!
            if self.n_tactile > 0:
                pred_sd = math.sqrt(max(self.log_var + obs_var, 1e-9))
                z_surprise = abs(obs_mu - self.log_mu) / pred_sd
                if z_surprise > surprise_z_thresh:
                    self.drift_resets += 1
                    self.n_tactile = 1
                    self.robust_tactile_hits = 1 if is_robust_obs else 0
                    self.fragile_tactile_hits = 0 if is_robust_obs else 1
                    self.log_mu = obs_mu
                    self.log_var = obs_var
                    return
            self.n_tactile += 1
            if is_robust_obs:
                self.robust_tactile_hits += 1
            else:
                self.fragile_tactile_hits += 1
                # If earlier vision reading said robust, tactile overrides it cleanly
                if self.n_tactile == 1:
                    self.log_mu = obs_mu
                    self.log_var = obs_var
                    return
            p0 = 1.0 / max(self.log_var, 1e-6)
            p1 = 1.0 / max(obs_var, 1e-6)
            self.log_mu = (p0 * self.log_mu + p1 * obs_mu) / (p0 + p1)
            self.log_var = 1.0 / (p0 + p1)
        else:
            # Vision material reading is noisy and has 20% class confusion; only weakly update if no tactile yet
            self.n_vision += 1
            if stiffness_n_m >= STIFF_FRAGILE:
                self.robust_vision_hits += 1
            else:
                self.fragile_vision_hits += 1
                if self.n_tactile == 0:
                    obs_mu = math.log(max(stiffness_n_m / STIFF_PER_N, 1.0))
                    obs_var = (VISION_LOG_SIGMA * 1.5) ** 2
                    p0 = 1.0 / max(self.log_var, 1e-6)
                    p1 = 1.0 / max(obs_var, 1e-6)
                    self.log_mu = (p0 * self.log_mu + p1 * obs_mu) / (p0 + p1)
                    self.log_var = 1.0 / (p0 + p1)

    def lcb_crush_n(self, z_quantile: float = 1.2816) -> float:
        """Conservative lower confidence bound on crush limit (N); inf if confirmed robust."""
        if self.is_robust_confirmed:
            return float("inf")
        return float(math.exp(self.log_mu - z_quantile * self.log_sigma))

    def needs_probe(self, sigma_threshold: float = 0.55) -> bool:
        if self.is_robust_confirmed or self.n_tactile > 0:
            return False
        return self.log_sigma > sigma_threshold

    def to_dict(self) -> dict:
        return {
            "log_mu": self.log_mu,
            "log_var": self.log_var,
            "mean_n": float(math.exp(self.log_mu)),
            "lcb_n": None if self.is_robust_confirmed else self.lcb_crush_n(),
            "log_sigma": self.log_sigma,
            "n_vision": self.n_vision,
            "n_tactile": self.n_tactile,
            "robust_confirmed": self.is_robust_confirmed,
            "drift_resets": self.drift_resets,
            "last_stiffness_n_m": self.last_stiffness_n_m,
            "last_source": self.last_source,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CrushPosterior":
        return cls(
            log_mu=float(d["log_mu"]),
            log_var=float(d["log_var"]),
            n_vision=int(d.get("n_vision", 0)),
            n_tactile=int(d.get("n_tactile", 0)),
            robust_tactile_hits=int(d.get("robust_tactile_hits", 1 if d.get("robust_confirmed") else 0)),
            fragile_tactile_hits=int(d.get("fragile_tactile_hits", 0)),
            drift_resets=int(d.get("drift_resets", 0)),
            last_stiffness_n_m=d.get("last_stiffness_n_m"),
            last_source=d.get("last_source"),
        )


@dataclass
class SensorHealthStats:
    total_events: int = 0
    last_event_time: float = -math.inf
    sources_seen: set[str] = field(default_factory=set)
    tactile_readings: int = 0
    vision_readings: int = 0
    privileged_blocked: int = 0


class FactoryMemoryManager:
    """Persistent, auditable physical belief manager for an industrial workcell.

    Combines `WorldBelief` (actor_boundary=True, calibrated SE(3)/SE(2) frames,
    provenance, retraction) with lot-level conjugate Bayesian posteriors for
    shared physical properties across parts of a production lot.
    """

    def __init__(self, episode_id: str = "shift-0", lot_id: Optional[str] = None):
        self.episode_id = episode_id
        self.lot_id = lot_id
        self.belief = WorldBelief(episode_id, actor_boundary=True)
        self.entity_crush: dict[str, CrushPosterior] = {}
        self.lot_crush: dict[str, CrushPosterior] = {}
        self.entity_failures: dict[str, int] = {}
        self.entity_slips: dict[str, int] = {}
        self.entity_jams: dict[str, int] = {}
        self.sensor_health = SensorHealthStats()
        self._anchor_seq = 0

    def reset_job(self, episode_id: str, *, lot_id: Optional[str] = None, keep_lot_memory: bool = True) -> None:
        self.episode_id = episode_id
        self.lot_id = lot_id
        self.belief = WorldBelief(episode_id, actor_boundary=True)
        self.entity_crush.clear()
        self.entity_failures.clear()
        self.entity_slips.clear()
        self.entity_jams.clear()
        self.sensor_health = SensorHealthStats()
        if not keep_lot_memory:
            self.lot_crush.clear()

    def register_frame(self, frame_id: str, parent: str, transform: Frame2 | Frame3, cal_rev: str = "cal-0") -> None:
        self.belief.register_frame(frame_id, parent, transform, calibration_revision=cal_rev)

    def _normalize_event(self, ev: ObservationEvent) -> ObservationEvent:
        """Map extended env props (XProp) cleanly onto core Prop where ids match."""
        if ev.provenance == Provenance.PRIVILEGED_LABEL:
            self.sensor_health.privileged_blocked += 1
            raise PrivilegedInputError(f"Privileged event {ev.event_id} blocked by FactoryMemoryManager")
        prop = ev.property_type
        if not isinstance(prop, Prop):
            try:
                prop = Prop(int(prop))
            except ValueError:
                return ev
            return ObservationEvent(
                event_id=ev.event_id,
                episode_id=self.episode_id,
                entity_id=ev.entity_id,
                property_type=prop,
                value=ev.value,
                variance=ev.variance,
                frame_id=ev.frame_id,
                measured_at=ev.measured_at,
                received_at=ev.received_at,
                source_id=ev.source_id,
                provenance=ev.provenance,
                reference_point=ev.reference_point,
                available_from=ev.available_from,
                validity_interval=ev.validity_interval,
                calibration_revision=ev.calibration_revision,
                related_entity_id=ev.related_entity_id,
                units=ev.units,
            )
        if ev.episode_id != self.episode_id:
            return ObservationEvent(
                event_id=ev.event_id,
                episode_id=self.episode_id,
                entity_id=ev.entity_id,
                property_type=ev.property_type,
                value=ev.value,
                variance=ev.variance,
                frame_id=ev.frame_id,
                measured_at=ev.measured_at,
                received_at=ev.received_at,
                source_id=ev.source_id,
                provenance=ev.provenance,
                reference_point=ev.reference_point,
                available_from=ev.available_from,
                validity_interval=ev.validity_interval,
                calibration_revision=ev.calibration_revision,
                related_entity_id=ev.related_entity_id,
                units=ev.units,
            )
        return ev

    def ingest(
        self,
        events: Iterable[ObservationEvent],
        now: float,
        *,
        lot_entities: Optional[set[str]] = None,
        authoritative_sources: Iterable[str] = (),
    ) -> int:
        """Ingest actor-legal observation events into WorldBelief and lot posteriors."""
        core_events: list[ObservationEvent] = []
        for raw_ev in events:
            ev = self._normalize_event(raw_ev)
            self.sensor_health.total_events += 1
            self.sensor_health.last_event_time = max(self.sensor_health.last_event_time, float(ev.measured_at))
            self.sensor_health.sources_seen.add(ev.source_id)

            if int(ev.property_type) == int(Prop.STIFFNESS) and ev.available_at <= now + 1e-9:
                k_val = float(ev.value[0])
                if ev.source_id == "tactile_squeeze":
                    self.sensor_health.tactile_readings += 1
                elif ev.source_id == "vision_material":
                    self.sensor_health.vision_readings += 1
                post = self.entity_crush.setdefault(ev.entity_id, CrushPosterior())
                post.update_stiffness(k_val, ev.source_id)
                if self.lot_id is not None and (lot_entities is None or ev.entity_id in lot_entities):
                    lpost = self.lot_crush.setdefault(self.lot_id, CrushPosterior())
                    lpost.update_stiffness(k_val, ev.source_id)

            if isinstance(ev.property_type, Prop):
                if ev.entity_id not in self.belief.entities:
                    etype = EntityType.PUSHER if ev.entity_id.startswith("robot") else EntityType.OBJECT
                    self.belief.add_entity(EntityDescriptor(ev.entity_id, etype))
                core_events.append(ev)

        if core_events:
            return self.belief.ingest_events(core_events, now=now, authoritative_sources=authoritative_sources)
        return 0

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
        now: Optional[float] = None,
        authoritative: bool = False,
    ) -> ObservationEvent:
        """Inject an external digital-twin or calibrated sensor anchor into live belief."""
        if provenance == Provenance.PRIVILEGED_LABEL:
            self.sensor_health.privileged_blocked += 1
            raise PrivilegedInputError("Privileged labels cannot be injected as live factory anchors")
        self._anchor_seq += 1
        t = self.belief.now if now is None else float(now)
        if not math.isfinite(t):
            t = 0.0
        ev = ObservationEvent(
            event_id=f"anchor:{self.episode_id}:{self._anchor_seq}",
            episode_id=self.episode_id,
            entity_id=entity_id,
            property_type=prop,
            value=tuple(float(v) for v in value),
            variance=tuple(float(v) for v in variance),
            frame_id=frame_id,
            measured_at=t,
            received_at=t,
            source_id=source_id,
            provenance=provenance,
        )
        auth = (source_id,) if authoritative else ()
        self.ingest([ev], now=t, authoritative_sources=auth)
        return ev

    def record_outcome(self, target: Optional[str], ok: bool, status: str, metrics: dict) -> None:
        if target is None:
            return
        if not ok:
            self.entity_failures[target] = self.entity_failures.get(target, 0) + 1
        if metrics.get("slip") or status in ("slipped", "handle_slipped", "contact_lost", "dropped", "grasp_failed"):
            self.entity_slips[target] = self.entity_slips.get(target, 0) + 1
        if metrics.get("jam") or status == "jammed":
            self.entity_jams[target] = self.entity_jams.get(target, 0) + 1

    def crush_posterior(self, entity_id: str, use_lot: bool = True) -> CrushPosterior:
        ep = self.entity_crush.get(entity_id)
        if ep is not None and ep.n_tactile > 0:
            return ep
        if use_lot and self.lot_id is not None and self.lot_id in self.lot_crush:
            lp = self.lot_crush[self.lot_id]
            if lp.n_tactile > 0:
                return lp
        if ep is not None:
            return ep
        if use_lot and self.lot_id is not None and self.lot_id in self.lot_crush:
            return self.lot_crush[self.lot_id]
        return CrushPosterior()

    def needs_crush_probe(self, entity_id: str, *, use_lot: bool = True, sigma_threshold: float = 0.55) -> bool:
        return self.crush_posterior(entity_id, use_lot=use_lot).needs_probe(sigma_threshold)

    def recommended_crush_ceiling(
        self,
        entity_id: str,
        *,
        use_lot: bool = True,
        safety_factor: float = 0.70,
        z_quantile: float = 1.2816,
    ) -> Optional[float]:
        post = self.crush_posterior(entity_id, use_lot=use_lot)
        if post.is_robust_confirmed:
            return None
        if post.n_tactile == 0:
            # Never choke grip force from an uninformative prior when vision reported robust material
            if post.fragile_vision_hits == 0 or post.robust_vision_hits > 0:
                return None
        lcb = post.lcb_crush_n(z_quantile=z_quantile)
        if not math.isfinite(lcb):
            return None
        return float(max(3.0, safety_factor * lcb))

    def snapshot(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "lot_id": self.lot_id,
            "belief": self.belief.snapshot(),
            "entity_crush": {k: v.to_dict() for k, v in self.entity_crush.items()},
            "lot_crush": {k: v.to_dict() for k, v in self.lot_crush.items()},
            "sensor_health": {
                "total_events": self.sensor_health.total_events,
                "last_event_time": None
                if not math.isfinite(self.sensor_health.last_event_time)
                else self.sensor_health.last_event_time,
                "sources": sorted(self.sensor_health.sources_seen),
                "tactile_readings": self.sensor_health.tactile_readings,
                "vision_readings": self.sensor_health.vision_readings,
                "privileged_blocked": self.sensor_health.privileged_blocked,
            },
        }

    def save_snapshot(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")
        tmp.replace(p)

    def load_lot_priors(self, path: str | Path) -> int:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        loaded = 0
        for lot_id, row in (data.get("lot_crush") or {}).items():
            self.lot_crush[lot_id] = CrushPosterior.from_dict(row)
            loaded += 1
        return loaded
