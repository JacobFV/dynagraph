"""Two-timescale System 1 tactile/impedance regulator conditioned on PhysMemV2 typed latent beliefs.

Bridges slow (~0.3 Hz) typed physical world-model inference (`PhysMemV2` precision-fused latent
slots `(z_mu, z_logvar)`) with fast (50-250 Hz) reactive visuo-tactile contact regulation.

Because the coupling passes strictly through interpretable SI physical latents (`crush`, `stiffness`,
`torque_limit`, `thread_friction`), every high-rate control bound can be audited, safety-clamped,
and causally edited by digital-twin anchors or System II language instructions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from physmem.models.v2 import spec as S


@dataclass(frozen=True)
class TypedPhysicsEnvelope:
    """Risk-averse physical bounds decoded from PhysMemV2 typed latent slots."""

    crush_lcb_n: Optional[float] = None
    stiffness_est: Optional[float] = None
    torque_limit_lcb_nm: Optional[float] = None
    thread_friction_ucb_nm: Optional[float] = None
    z_quantile: float = 1.2816  # 10th/90th percentile confidence bound

    @classmethod
    def from_typed_slots(
        cls,
        z_mu: np.ndarray,
        z_logvar: np.ndarray,
        *,
        z_quantile: float = 1.2816,
        max_sd_for_bound: float = 0.65,
    ) -> "TypedPhysicsEnvelope":
        """Decode (N_LATENT,) posterior mean & log-variance into conservative SI bounds.

        Slots whose posterior standard deviation exceeds `max_sd_for_bound` are treated as
        unobserved (returning `None`) so uninformative priors never trigger spurious clamps.
        """
        mu = np.asarray(z_mu, dtype=np.float64).reshape(-1)
        sd = np.exp(0.5 * np.asarray(z_logvar, dtype=np.float64).reshape(-1))

        def _lcb(name: str) -> Optional[float]:
            idx = S.LATENT_INDEX.get(name)
            if idx is None or idx >= len(mu) or not np.isfinite(mu[idx]) or not np.isfinite(sd[idx]):
                return None
            if sd[idx] > max_sd_for_bound:
                return None
            val = float(S.z_to_latent(name, float(np.clip(mu[idx] - z_quantile * sd[idx], -4.0, 4.0))))
            return val if math.isfinite(val) and val > 0.0 else None

        def _ucb(name: str) -> Optional[float]:
            idx = S.LATENT_INDEX.get(name)
            if idx is None or idx >= len(mu) or not np.isfinite(mu[idx]) or not np.isfinite(sd[idx]):
                return None
            if sd[idx] > max_sd_for_bound:
                return None
            val = float(S.z_to_latent(name, float(np.clip(mu[idx] + z_quantile * sd[idx], -4.0, 4.0))))
            return val if math.isfinite(val) and val > 0.0 else None

        def _mean(name: str) -> Optional[float]:
            idx = S.LATENT_INDEX.get(name)
            if idx is None or idx >= len(mu) or not np.isfinite(mu[idx]) or not np.isfinite(sd[idx]):
                return None
            if sd[idx] > max_sd_for_bound:
                return None
            val = float(S.z_to_latent(name, float(np.clip(mu[idx], -4.0, 4.0))))
            return val if math.isfinite(val) and val > 0.0 else None

        return cls(
            crush_lcb_n=_lcb("crush"),
            stiffness_est=_mean("stiffness"),
            torque_limit_lcb_nm=_lcb("torque_limit"),
            thread_friction_ucb_nm=_ucb("thread_friction"),
            z_quantile=z_quantile,
        )

    def to_param_hints(self) -> dict[str, float]:
        """Serialize active typed SI bounds as actor-legal scalar hints for inner 83-500 Hz loops."""
        out: dict[str, float] = {}
        if self.crush_lcb_n is not None:
            out["s1_crush_lcb_n"] = round(float(self.crush_lcb_n), 4)
        if self.stiffness_est is not None:
            out["s1_stiffness_est"] = round(float(self.stiffness_est), 5)
        if self.torque_limit_lcb_nm is not None:
            out["s1_torque_lcb_nm"] = round(float(self.torque_limit_lcb_nm), 4)
        if self.thread_friction_ucb_nm is not None:
            out["s1_thread_friction_ucb_nm"] = round(float(self.thread_friction_ucb_nm), 4)
        return out

    @classmethod
    def from_param_hints(cls, params: dict) -> Optional["TypedPhysicsEnvelope"]:
        """Reconstruct a TypedPhysicsEnvelope from SkillCall parameter hints, if any are present."""
        keys = ("s1_crush_lcb_n", "s1_stiffness_est", "s1_torque_lcb_nm", "s1_thread_friction_ucb_nm")
        if not any(k in params for k in keys):
            return None
        def _f(k: str) -> Optional[float]:
            v = params.get(k)
            if v is None:
                return None
            fv = float(v)
            return fv if math.isfinite(fv) and fv > 0.0 else None
        return cls(
            crush_lcb_n=_f("s1_crush_lcb_n"),
            stiffness_est=_f("s1_stiffness_est"),
            torque_limit_lcb_nm=_f("s1_torque_lcb_nm"),
            thread_friction_ucb_nm=_f("s1_thread_friction_ucb_nm"),
        )


class TypedTactileRegulator:
    """50-250 Hz System 1 reactive tactile/torque regulator conditioned on TypedPhysicsEnvelope."""

    def __init__(self, envelope: TypedPhysicsEnvelope, *, safety_factor: float = 0.75):
        self.env = envelope
        self.safety_factor = float(np.clip(safety_factor, 0.30, 0.95))

    def force_ceiling_n(
        self,
        default_n: float,
        *,
        safety_factor: Optional[float] = None,
        min_operating_n: float = 2.0,
    ) -> float:
        """Safe normal force ceiling in Newtons, respecting typed `crush` LCB when observed."""
        if self.env.crush_lcb_n is None:
            return float(default_n)
        sf = self.safety_factor if safety_factor is None else float(np.clip(safety_factor, 0.30, 0.98))
        return float(min(default_n, max(float(min_operating_n), sf * self.env.crush_lcb_n)))

    def torque_ceiling_nm(self, default_nm: float) -> float:
        """Safe driver torque ceiling in N*m, respecting typed `torque_limit` LCB when observed."""
        if self.env.torque_limit_lcb_nm is None:
            return float(default_nm)
        return float(min(default_nm, max(0.06, self.safety_factor * self.env.torque_limit_lcb_nm)))

    def regulate_contact_speed(
        self,
        tactile_normal_n: float,
        nominal_speed_mps: float,
        *,
        default_limit_n: float = 18.0,
        min_speed_frac: float = 0.10,
    ) -> float:
        """Continuous admittance speed scaling as live fingertip normal force nears typed limit."""
        f_lim = self.force_ceiling_n(default_limit_n)
        f_soft = 0.55 * f_lim
        fn = max(0.0, float(tactile_normal_n))
        if fn <= f_soft:
            return float(nominal_speed_mps)
        if fn >= f_lim:
            return float(nominal_speed_mps * min_speed_frac)
        frac = 1.0 - (fn - f_soft) / max(f_lim - f_soft, 1e-6)
        return float(nominal_speed_mps * (min_speed_frac + (1.0 - min_speed_frac) * frac))

    def regulate_tweezer_torque(
        self,
        current_tau_nm: float,
        tactile_normal_n: float,
        slip_ratio: float,
        *,
        default_crush_n: float = 6.0,
        step_nm: float = 0.012,
        tau_min_nm: float = 0.08,
        tau_max_nm: float = 0.32,
    ) -> float:
        """High-rate slip-vs-crush tweezer blade torque modulation conditioned on typed `crush`."""
        f_lim = self.force_ceiling_n(default_crush_n)
        tau = float(current_tau_nm)
        if tactile_normal_n >= f_lim:
            tau = max(tau_min_nm, tau - step_nm)
        elif slip_ratio > 0.65 and tactile_normal_n < 0.75 * f_lim:
            tau = min(tau_max_nm, tau + step_nm)
        # If typed stiffness is known (e.g., stiff tweezer hinge), ensure minimum closure torque clears hinge spring
        if self.env.stiffness_est is not None and self.env.stiffness_est < 2.0:
            min_hinge = float(np.clip(0.32 * self.env.stiffness_est + 0.06, tau_min_nm, 0.22))
            tau = max(tau, min_hinge)
        return float(np.clip(tau, tau_min_nm, tau_max_nm))

    def regulate_driver_torque(
        self,
        current_tau_nm: float,
        screw_advanced: bool,
        *,
        step_nm: float = 0.030,
        default_max_nm: float = 0.36,
    ) -> float:
        """Progressive torque ramp bounded above by typed `torque_limit` LCB and seeded by `thread_friction`."""
        cap = self.torque_ceiling_nm(default_max_nm)
        tau = float(current_tau_nm)
        if self.env.thread_friction_ucb_nm is not None and tau < self.env.thread_friction_ucb_nm:
            tau = min(cap, max(tau, 0.90 * self.env.thread_friction_ucb_nm))
        if not screw_advanced:
            tau = min(cap, tau + step_nm)
        return float(min(tau, cap))
