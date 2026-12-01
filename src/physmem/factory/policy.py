"""Actor-legal adaptive industrial cell policies with competence-gated model support."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from physmem.models.v2.harness import ResidualPlanner
from physmem.models.v2.lot import LotPlanner
from physmem.models.v2 import spec as S
from physmem.v2.api import SkillCall

from .config import PolicyConfig
from .hal import CellDriver, SimCellDriver
from .memory import FactoryMemoryManager
from .registry import ModelRegistry
from .tactile_s1 import TypedPhysicsEnvelope, TypedTactileRegulator


@dataclass
class PolicyProposal:
    call: Optional[SkillCall]
    is_probe: bool = False
    source: str = "adaptive"
    crush_ceiling_n: Optional[float] = None
    used_fallback: bool = False
    inference_ms: float = 0.0
    notes: dict[str, Any] = field(default_factory=dict)


class FactoryPolicy:
    """Actor-legal decision policy for factory workcells.

    Combines:
    1. Bayesian lot/entity crush protection (probes once per lot when uncertain, then reuses
       the conservative LCB crush ceiling across all remaining parts of the lot).
    2. Task-specific industrial control laws (force-ramp for tight insertions, slip-reactive
       crush-bounded grips, gentle lowering for fragile/precision placement).
    3. Optional competence-gated neural ResidualPlanner / LotPlanner from `ModelRegistry`,
       wrapped in latency & output-finiteness guards with automatic fallback.
    """

    def __init__(
        self,
        cfg: PolicyConfig,
        memory: FactoryMemoryManager,
        registry: Optional[ModelRegistry] = None,
    ):
        cfg.validate()
        self.cfg = cfg
        self.memory = memory
        self.registry = registry
        self._residual_planner: Optional[ResidualPlanner] = None
        self._lot_planner: Optional[LotPlanner] = None
        self._probed_entities: set[str] = set()
        self._articulate_attempts: dict[str, int] = {}
        self._last_typed_crush_sd: Optional[float] = None
        self.epistemic_voi_probes_skipped: int = 0

    def reset_job(self) -> None:
        self._probed_entities.clear()
        self._articulate_attempts.clear()
        self._last_typed_crush_sd = None
        if self._residual_planner is not None:
            self._residual_planner.reset()
        if self._lot_planner is not None:
            self._lot_planner.reset()

    def _ensure_learned_planners(self) -> None:
        if self.registry is None or not self.registry.planners:
            return
        if self._residual_planner is None:
            self._residual_planner = ResidualPlanner(
                self.registry.planners,
                k=1.5,
                trust=self.registry.trust,
                same_call_only=True,
            )
            self._residual_planner.anchor = {
                "tight_insert": "force_ramp",
                "bin_clearing": "probe",
                "pouch_transfer": "probe",
            }
        if self._lot_planner is None:
            self._lot_planner = LotPlanner(
                self.registry.planners,
                tau=0.15,
                crush_gate=True,
                nolot=not self.cfg.use_lot_memory,
            )

    def _try_learned(
        self,
        driver: SimCellDriver,
        history: list[S.Interaction],
        rng: np.random.Generator,
    ) -> Optional[PolicyProposal]:
        full_trusted = self.registry is not None and self.registry.is_trusted(driver.family)
        dmg_trusted = self.registry is not None and self.registry.is_damage_trusted(driver.family)
        if not (full_trusted or dmg_trusted):
            return None
        self._ensure_learned_planners()
        emb_spec = driver.capabilities()
        emb = S.embodiment_vector(emb_spec)
        t0 = time.perf_counter()
        try:
            self.registry.inference_calls += 1
            base_sc = driver.env.scripted()
            anchor_prop = self._adaptive_call(driver, base_sc) if base_sc is not None else None
            anchor_call = anchor_prop.call if anchor_prop is not None else base_sc
            voi_skipped = False
            voi_diag: dict[str, Any] = {}
            if anchor_prop is not None and anchor_prop.is_probe:
                # True 2-Step Epistemic Information-Seeking VOI Decision:
                # In multi-part lot mode after >=1 interaction, query PhysMemV2's trained `info` head
                # (EVPI * decision-relevant variance reduction - probe_cost) via `evaluate_epistemic_voi`.
                # Skip redundant tactile probes whenever neural VOI <= 0 or typed crush posterior SD < 0.45.
                if (
                    driver.lot_mode
                    and self.cfg.use_lot_memory
                    and len(history) > 0
                    and base_sc is not None
                ):
                    skip_by_voi = False
                    if self._residual_planner is not None and anchor_prop.call is not None:
                        voi_diag = self._residual_planner.evaluate_epistemic_voi(
                            driver.adapter, history, emb, base_sc, anchor_prop.call, rng
                        )
                        if voi_diag.get("n_typed", 0.0) > 0.0:
                            skip_by_voi = bool(voi_diag.get("should_probe", 1.0) <= 0.0)
                    if not skip_by_voi and self._last_typed_crush_sd is not None and self._last_typed_crush_sd < 0.45:
                        skip_by_voi = True
                    if skip_by_voi:
                        self.epistemic_voi_probes_skipped += 1
                        voi_skipped = True
                        anchor_prop = self._adaptive_call(driver, base_sc)
                        anchor_call = anchor_prop.call if anchor_prop is not None else base_sc
                    else:
                        return replace(anchor_prop, source="learned_gated_probe", notes={**anchor_prop.notes, "epistemic_voi": voi_diag})
                else:
                    return replace(anchor_prop, source="learned_gated_probe")
            if full_trusted and self._residual_planner is not None:
                # Anchor PhysMemV2's typed-memory residual planner on the cell's actor-legal adaptive proposal
                # (preserving lot-shared typed memory in driver.adapter when lot_mode=True) so neural deviations
                # strictly refine safe baselines whenever ensemble epistemic LCB proves genuine physics improvement.
                call, info = self._residual_planner.decide(
                    driver.adapter, history, emb, rng, anchor_call=anchor_call
                )
                is_probe = False
            elif dmg_trusted and anchor_call is not None:
                # Damage-trusted tier (VAL damage AUC >= 0.80): preserve safe anchor call and unlock
                # PhysMemV2's typed-slot System 1 force/torque regulator bounds.
                call = anchor_call
                info = {"deviated": False, "damage_guard_only": True}
                is_probe = False
            else:
                return None
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > self.cfg.max_inference_ms:
                raise TimeoutError(f"Model inference {elapsed_ms:.1f}ms > limit {self.cfg.max_inference_ms:.1f}ms")
            if call is not None:
                for v in call.params.values():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
                        raise ValueError("Model proposed non-finite parameter")

            # Two-timescale System 1 coupling: decode PhysMemV2's precision-fused typed latent posterior into
            # conservative SI bounds (TypedPhysicsEnvelope -> TypedTactileRegulator) ONLY after >=1 real interaction
            # segment has updated the belief (avoiding spurious uninformative-prior clamps).
            s1_notes: dict[str, Any] = {}
            if voi_skipped:
                s1_notes["epistemic_voi_probe_skipped"] = True
            if voi_diag:
                s1_notes["epistemic_voi"] = voi_diag
            typed_crush_cap = None
            if self.cfg.use_tactile_s1_regulator and len(history) > 0 and call is not None and call.target is not None and self.registry.planners:
                pl0 = self.registry.planners[0]
                if getattr(pl0, "mode", None) == "typed":
                    mem = (
                        self._residual_planner.last_mem
                        if (full_trusted and self._residual_planner is not None and self._residual_planner.last_mem is not None)
                        else None
                    )
                    if mem is None:
                        qt = driver.adapter._tid(driver.adapter.target_ids(call.target), call.target)
                        _, mem = pl0._prepare(history, driver.adapter.frame(call.target), emb, qt)
                    if "z_mu" in mem and "z_logvar" in mem:
                        z_mu_np = mem["z_mu"][0].detach().cpu().numpy().reshape(-1)
                        z_lv_np = mem["z_logvar"][0].detach().cpu().numpy().reshape(-1)
                        env_s1 = TypedPhysicsEnvelope.from_typed_slots(
                            z_mu_np,
                            z_lv_np,
                            z_quantile=self.cfg.crush_z_quantile,
                        )
                        reg_s1 = TypedTactileRegulator(env_s1, safety_factor=self.cfg.crush_safety_factor)
                        hints = env_s1.to_param_hints()
                        if hints and (
                            call.skill.startswith("dex_")
                            or call.skill in (
                                "smt_micro_solder",
                                "wafer_die_bond",
                                "micro_harness_mate",
                                "micro_optical_align",
                                "nano_piezo_align",
                                "sub10um_thermal_shock",
                                "sub5um_probe_card",
                                "viscous_dispense",
                                "sub2um_flexure",
                                "sub1um_litho_align",
                                "g1_wbc_loco_manip",
                                "sub250nm_afm_lock",
                                "sub100nm_quantum_lock",
                                "sub50nm_euv_lock",
                                "mobile_station_handover",
                            )
                        ):
                            call = replace(call, params={**call.params, **hints})
                            s1_notes["s1_hints"] = hints
                        # Active Epistemic VOI tracking: record posterior crush slot uncertainty
                        c_idx = S.LATENT_INDEX.get("crush")
                        if c_idx is not None and c_idx < len(z_lv_np):
                            c_sd = float(math.exp(0.5 * float(z_lv_np[c_idx])))
                            self._last_typed_crush_sd = c_sd
                            s1_notes["typed_crush_sd"] = round(c_sd, 3)
                        if env_s1.crush_lcb_n is not None and env_s1.crush_lcb_n < 150.0:
                            min_op = 9.5 if driver.family == "pouch_transfer" else (8.5 if driver.family == "kitting_pocket" else 0.0)
                            typed_crush_cap = reg_s1.force_ceiling_n(150.0, min_operating_n=min_op)
                            s1_notes["typed_crush_lcb_n"] = round(env_s1.crush_lcb_n, 2)
                        if call.skill == "dex_driver_drive" and env_s1.torque_limit_lcb_nm is not None and "torque_max_nm" in call.params:
                            capped_t = reg_s1.torque_ceiling_nm(float(call.params["torque_max_nm"]))
                            call = replace(call, params={**call.params, "torque_max_nm": capped_t})
                            s1_notes["typed_torque_cap_nm"] = round(capped_t, 3)

            crush_cap = None
            if call is not None and call.target is not None:
                crush_cap = self.memory.recommended_crush_ceiling(
                    call.target,
                    use_lot=self.cfg.use_lot_memory,
                    safety_factor=self.cfg.crush_safety_factor,
                    z_quantile=self.cfg.crush_z_quantile,
                )
                if typed_crush_cap is not None:
                    crush_cap = typed_crush_cap if crush_cap is None else min(crush_cap, typed_crush_cap)
            return PolicyProposal(
                call=call,
                is_probe=is_probe,
                source="learned_gated" if full_trusted else "learned_s1_guard",
                crush_ceiling_n=crush_cap,
                inference_ms=elapsed_ms,
                notes={**dict(info or {}), **s1_notes},
            )
        except Exception as exc:  # noqa: BLE001
            self.registry.fallback_count += 1
            self.registry.last_error = repr(exc)
            if not self.cfg.fallback_on_model_error:
                raise
            return None

    def propose(
        self,
        driver: CellDriver,
        history: list[S.Interaction],
        rng: np.random.Generator,
    ) -> PolicyProposal:
        """Select the next actor-legal SkillCall for the workcell."""
        if not isinstance(driver, SimCellDriver):
            # Generic / Mock hardware path: use memory-aware pick/place cycle
            obs = driver.observe()
            if obs.get("held") is not None:
                return PolicyProposal(
                    call=SkillCall("place", {"dx": 0.0, "dy": 0.0, "speed": 0.3}, target="tote"),
                    source="adaptive_hal",
                )
            target = "part00"
            if self.cfg.mode in ("adaptive", "probe_then_act") and self.memory.needs_crush_probe(
                target, use_lot=self.cfg.use_lot_memory, sigma_threshold=self.cfg.probe_sigma_threshold
            ):
                return PolicyProposal(
                    call=SkillCall("pick", {"grip_force": self.cfg.probe_grip_n, "lift_speed": 0.15}, target=target),
                    is_probe=True,
                    source="adaptive_hal_probe",
                    crush_ceiling_n=self.cfg.probe_grip_n,
                )
            cap = self.memory.recommended_crush_ceiling(
                target,
                use_lot=self.cfg.use_lot_memory,
                safety_factor=self.cfg.crush_safety_factor,
                z_quantile=self.cfg.crush_z_quantile,
            )
            grip = min(25.0, cap) if cap is not None else 25.0
            return PolicyProposal(
                call=SkillCall("pick", {"grip_force": grip, "lift_speed": 0.15}, target=target),
                source="adaptive_hal",
                crush_ceiling_n=cap,
            )

        # Learned-gated mode: attempt verified model first, fall back transparently on anomaly/untrusted family
        used_fallback = False
        if self.cfg.mode == "learned_gated":
            learned = self._try_learned(driver, history, rng)
            if learned is not None:
                return learned
            used_fallback = True

        env = driver.env
        base_call = env.scripted()
        if base_call is None:
            return PolicyProposal(call=None, source=self.cfg.mode, used_fallback=used_fallback)

        if self.cfg.mode == "scripted":
            return PolicyProposal(call=base_call, source="scripted")

        if self.cfg.mode == "probe_then_act":
            c = env.probe_then_act(base_call) if hasattr(env, "probe_then_act") else base_call
            is_probe = (
                c is not None
                and c.skill == "pick"
                and "grip_force" in c.params
                and float(c.params["grip_force"]) <= self.cfg.probe_grip_n + 1e-6 < float(base_call.params.get("grip_force", 0.0))
            )
            return PolicyProposal(call=c, is_probe=is_probe, source="probe_then_act")

        if self.cfg.mode == "force_ramp":
            c = env.force_ramp(base_call) if hasattr(env, "force_ramp") else base_call
            return PolicyProposal(call=c, source="force_ramp")

        # Default: "adaptive" industrial policy (actor-legal Bayesian lot memory + reactive control laws)
        return self._adaptive_call(driver, base_call, used_fallback=used_fallback)

    def _adaptive_call(
        self,
        driver: SimCellDriver,
        call: SkillCall,
        *,
        used_fallback: bool = False,
    ) -> PolicyProposal:
        env = driver.env
        fam = driver.family
        params = dict(call.params)
        target = call.target

        # 1. Precision / compliant insertion: force-ramp dent protection + cycle-time optimization + jam recovery
        if call.skill == "insert":
            if hasattr(env, "force_ramp"):
                call = env.force_ramp(call)
                params = dict(call.params)
            jams = self.memory.entity_jams.get(target or "", 0)
            if fam == "tight_insert":
                # Preserve calibrated force-ramp contact dynamics (gentle guarded touch, 0.6 mm pitch, no wiggle).
                # On Franka Panda (stiffer wrist impedance), use softer contact/lateral impedance to prevent rim denting.
                params["wiggle"] = 0.0
                params["min_force"] = 0.0
                if driver.capabilities().name == "panda":
                    params.update(
                        guard=1.8,
                        approach_speed=0.015,
                        press_speed=0.01,
                        lateral_k=150.0,
                        search_force=2.5,
                        down_force=3.0,
                        ramp_step=1.5,
                        ramp_max=12.0,
                    )
            elif fam in ("peg_insert", "small_peg_insert"):
                # Dent-safe gentle force-ramp with safe 0.03 m/s guarded descent; transit speed gain comes from pick
                params["wiggle"] = 0.0
                params["min_force"] = 0.0
                params["down_force"] = 4.0
                params["ramp_step"] = 2.0
                params["ramp_max"] = 10.0
                params["search_speed"] = max(float(params.get("search_speed", 0.008)), 0.008)
                params["speed"] = max(float(params.get("speed", 0.5)), 0.5)
            elif fam == "connector_insert":
                # Thin yaw-critical slot: preserve yaw wiggle + compliance and gentle contact touch
                params["search_speed"] = max(float(params.get("search_speed", 0.008)), 0.008)
            if jams > 0:
                params["search_r"] = min(float(params.get("search_r", 0.002)) * (1.0 + 0.5 * jams), 0.006)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_insert",
                used_fallback=used_fallback,
                notes={"jams": jams, "family": fam},
            )

        # 2. Fragile / lot-aware picking: Bayesian lot crush protection + slip-reactive ceiling + cycle-time speed
        _fragile_pick_fams = ("bin_clearing", "pouch_transfer", "fixture_place", "tool_return", "kitting_pocket", "fastener_pick")
        if call.skill == "pick" and "grip_force" in params and target is not None and not params.get("two_palm"):
            # Fast cycle-time transit on rigid insertion pegs (no crush limit on peg shaft)
            if fam in ("tight_insert", "peg_insert", "small_peg_insert", "connector_insert"):
                params["approach_speed"] = max(float(params.get("approach_speed", 0.5)), 0.5)
                params["lift_speed"] = max(float(params.get("lift_speed", 0.4)), 0.4)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=False,
                    source="adaptive_pick_rigid",
                    used_fallback=used_fallback,
                )

            # Actor-legal shape/class check on fastener_pick: metal screws have no crush limit; only probe nylon blocks
            item_class = None
            ent_info = getattr(getattr(env, "scene", None), "entities", {}).get(target)
            if ent_info is not None:
                item_class = ent_info.meta.get("item_class") or getattr(ent_info, "kind", None)
            if fam == "fastener_pick" and item_class == "screw":
                slips = self.memory.entity_slips.get(target, 0)
                if slips > 0:
                    params["grip_force"] = min(float(params["grip_force"]) * (1.35 ** slips), 36.0)
                    params["lift_speed"] = min(float(params.get("lift_speed", 0.15)), 0.10)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=False,
                    source="adaptive_pick_fastener_rigid",
                    used_fallback=used_fallback,
                )

            use_lot = self.cfg.use_lot_memory and driver.lot_mode
            post = self.memory.crush_posterior(target, use_lot=use_lot)
            # Check if environment itself has a tactile reading we haven't seen yet (safety sync)
            _, env_src = env.est_stiffness(target) if hasattr(env, "est_stiffness") else (None, None)

            # Decide whether to execute a single low-force tactile probe grasp (4 N); never loop-probe the same target
            need_probe = (
                post.needs_probe(self.cfg.probe_sigma_threshold)
                and env_src != "tactile_squeeze"
                and target not in self._probed_entities
                and fam in _fragile_pick_fams
            )
            # In fixture_place, parts are typically 25-80 N crush; only probe if vision suggests fragility.
            # In pouch_transfer (3D flexcomp deformable mesh), rigid tactile_squeeze sensor does not fire and
            # nominal 12 N grip is already soft, so avoid destructive 4 N drop-probe cycles.
            if fam == "fixture_place" and post.last_stiffness_n_m is not None and post.last_stiffness_n_m >= 6.5e4:
                need_probe = False
            if fam == "pouch_transfer":
                need_probe = False

            if need_probe:
                self._probed_entities.add(target)
                params["grip_force"] = min(float(params["grip_force"]), self.cfg.probe_grip_n)
                params["grip_max"] = self.cfg.probe_grip_n + 1.0
                if fam == "kitting_pocket":
                    params["approach_speed"] = min(float(params.get("approach_speed", 0.25)), 0.20)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_probe",
                    crush_ceiling_n=self.cfg.probe_grip_n + 1.0,
                    used_fallback=used_fallback,
                    notes={"posterior_sigma": post.log_sigma, "lot_shared": use_lot},
                )

            crush_cap = None
            if fam in _fragile_pick_fams or post.n_tactile > 0:
                crush_cap = self.memory.recommended_crush_ceiling(
                    target,
                    use_lot=use_lot,
                    safety_factor=self.cfg.crush_safety_factor,
                    z_quantile=self.cfg.crush_z_quantile,
                )
            # Also honor env's actor-legal est_crush if tactile was measured on this part
            if hasattr(env, "est_crush") and env_src == "tactile_squeeze":
                env_c = env.est_crush(target, margin=1.0)
                if env_c is not None and math.isfinite(env_c):
                    env_cap = self.cfg.crush_safety_factor * float(env_c)
                    crush_cap = env_cap if crush_cap is None else min(crush_cap, env_cap)

            if crush_cap is not None and math.isfinite(crush_cap):
                # Fragile regime: use calibrated LCB crush ceiling and escalate smoothly if prior grasps slipped/dropped
                slips = self.memory.entity_slips.get(target, 0)
                base_grip = float(params["grip_force"])
                if fam == "pouch_transfer" and post.n_tactile == 0:
                    # Deformable 3D flexcomp pouch does not emit rigid tactile_squeeze; preserve soft nominal grip
                    # (~10-12 N) and never escalate above nominal base_grip on slip (prevents deformable crush!).
                    est_mean = float(math.exp(post.log_mu))
                    ceiling = min(base_grip, max(8.5, est_mean * (0.68 + 0.08 * slips)))
                elif post.n_tactile == 0 and target in self._probed_entities:
                    # Tactile sensor did not fire: stay safely under vision posterior mean
                    est_mean = float(math.exp(post.log_mu))
                    scale = 0.75 + 0.15 * max(slips - 1, 0)
                    ceiling = min(base_grip, max(crush_cap, est_mean * scale))
                else:
                    raw_lcb = post.lcb_crush_n(z_quantile=self.cfg.crush_z_quantile)
                    ceiling = min(crush_cap * (1.20 if slips > 0 else 1.0), raw_lcb * 0.90) if math.isfinite(raw_lcb) else crush_cap
                params["grip_force"] = float(min(base_grip, max(4.0, ceiling)))
                params["grip_max"] = float(max(params["grip_force"], min(ceiling * 1.08, ceiling + 1.5)))
                crush_cap = float(max(crush_cap, params["grip_max"]))
                if crush_cap < 25.0:
                    params["lift_speed"] = min(float(params.get("lift_speed", 0.2)), 0.08)
            else:
                # Confirmed robust part: allow firm grip and escalate smoothly on slips
                slips = self.memory.entity_slips.get(target, 0)
                if slips > 0:
                    params["grip_force"] = min(float(params["grip_force"]) * (1.25 ** slips), 90.0)
                    params["lift_speed"] = min(float(params.get("lift_speed", 0.2)), 0.12)

            return PolicyProposal(
                call=replace(call, params=params),
                is_probe=False,
                source="adaptive_pick",
                crush_ceiling_n=crush_cap,
                used_fallback=used_fallback,
                notes={
                    "crush_cap_n": crush_cap,
                    "tactile_n": post.n_tactile,
                    "robust_confirmed": post.is_robust_confirmed,
                },
            )

        # 3. Articulated opening / bayonet twist (drawer / door / knob): crush-bounded gentle ramp on slip
        if call.skill in ("open", "close") and "grip_force" in params:
            tgt = target or ""
            attempt = self._articulate_attempts.get(tgt, 0)
            self._articulate_attempts[tgt] = attempt + 1
            slips = self.memory.entity_slips.get(tgt, 0)
            crush_cap = self.memory.recommended_crush_ceiling(
                tgt,
                use_lot=False,
                safety_factor=self.cfg.crush_safety_factor,
                z_quantile=self.cfg.crush_z_quantile,
            )
            if fam == "twist_lock":
                # Plastic bayonet knobs crack at 20-70 N: start gentle (14 N) and ramp only on slip, bounded by crush_cap
                ramp = (14.0, 22.0, 32.0, 44.0, 58.0)
                gf = ramp[min(slips + (1 if attempt >= 2 else 0), len(ramp) - 1)]
                if crush_cap is not None and math.isfinite(crush_cap):
                    gf = min(gf, max(10.0, crush_cap * (1.15 if slips > 0 else 1.0)))
                params["grip_force"] = float(gf)
                if slips > 0:
                    params["yaw_rate"] = min(float(params.get("yaw_rate", 1.0)), 0.5)
            elif fam == "door_open":
                # Machine door handles crack at 20-60 N: start gentle (13 N) and ramp on slip, bounded by crush_cap
                ramp = (13.0, 19.0, 27.0, 38.0, 50.0)
                gf = ramp[min(slips, len(ramp) - 1)]
                if crush_cap is not None and math.isfinite(crush_cap):
                    gf = min(gf, max(10.0, crush_cap * (1.15 if slips > 0 else 1.0)))
                params["grip_force"] = float(gf)
                if slips > 0:
                    params["speed"] = min(float(params.get("speed", 0.15)), 0.08)
            else:
                if crush_cap is not None and math.isfinite(crush_cap):
                    params["grip_force"] = float(min(float(params["grip_force"]), max(15.0, crush_cap)))
                if slips > 0:
                    gf = min(float(params["grip_force"]) * (1.2 ** slips), 85.0)
                    if crush_cap is not None and math.isfinite(crush_cap):
                        gf = min(gf, max(15.0, crush_cap * 1.15))
                    params["grip_force"] = float(gf)
                    params["speed"] = min(float(params.get("speed", 0.15)), 0.08)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_articulated",
                crush_ceiling_n=crush_cap,
                used_fallback=used_fallback,
                notes={"slips": slips, "attempt": attempt, "crush_cap_n": crush_cap},
            )

        # 4. SOTA 2026 Multi-Fingered Humanoid Dexterous Skills (Unitree G1 + dual 7-DoF Dex3-1)
        # Strictly actor-legal tactile/visual force guards + progressive torque/squeeze regulation.
        if call.skill == "dex_ffc_insert":
            params.update(axial_limit_n=34.0, speed=0.22, torque_scale=0.80, hold_seated=True)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_dex_ffc",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_zif_latch":
            params.update(
                press_force_n=28.0,
                ramp_step_n=4.0,
                ramp_max_n=34.0,
                speed=0.28,
                stiffness=220.0,
                visual_latch_stop=True,
                use_admittance=False,
            )
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_dex_zif",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_tweezer_pick_place":
            tgt = target or "smd_ic"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(
                    squeeze_alpha=0.14,
                    tactile_cap_n=4.2,
                    torque_scale=0.35,
                    carry_speed=0.09,
                    probe_only=1.0,
                )
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_dex_tweezer_probe",
                    used_fallback=used_fallback,
                )
            crush_cap = None
            if target is not None:
                crush_cap = self.memory.recommended_crush_ceiling(
                    target,
                    use_lot=False,
                    safety_factor=self.cfg.crush_safety_factor,
                    z_quantile=self.cfg.crush_z_quantile,
                )
            tac_cap = 4.2 if crush_cap is None or not math.isfinite(crush_cap) else float(np.clip(crush_cap * 0.60, 3.0, 4.5))
            params.update(
                squeeze_alpha=0.14,
                tactile_cap_n=tac_cap,
                torque_scale=0.35,
                carry_speed=0.09,
                wrist_leveling=False,
                pick_retries=3,
                probe_only=0.0,
            )
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_dex_tweezer",
                crush_ceiling_n=crush_cap,
                used_fallback=used_fallback,
                notes={"tactile_cap_n": tac_cap},
            )
        if call.skill == "dex_driver_drive":
            tgt = target or "screw_m3"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(
                    preload_n=2.2,
                    torque_start_nm=0.06,
                    torque_step_nm=0.03,
                    torque_max_nm=0.11,
                    coaxial_servo=True,
                    probe_only=1.0,
                )
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_dex_driver_probe",
                    used_fallback=used_fallback,
                )
            params.update(
                preload_n=2.2,
                torque_start_nm=0.09,
                torque_step_nm=0.032,
                torque_max_nm=0.36,
                coaxial_servo=True,
                probe_only=0.0,
            )
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_dex_driver",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_tissue_retract":
            params.update(
                retract_force_cap_n=14.0,
                torque_scale=0.45,
                speed=0.14,
                stiffness=180.0,
                visual_retract_stop=True,
                use_admittance=True,
            )
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_dex_surgical_retract",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_needle_pass":
            params.update(speed=0.18)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_dex_surgical_needle",
                used_fallback=used_fallback,
            )

        # 5. Tier-2 2027 Ultra-Precision (100 um SMT solder, wafer die bond), Micro-Harness & ISO/TS 15066 HRC Safety
        if call.skill == "smt_micro_solder":
            tgt = target or "smt_pad"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(tip_temp_c=160.0, dwell_s=0.25, press_force_n=0.85, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_smt_probe",
                    used_fallback=used_fallback,
                )
            params.update(tip_temp_c=285.0, dwell_s=1.45, press_force_n=1.35, thermo_stop=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_smt_solder",
                used_fallback=used_fallback,
            )
        if call.skill == "wafer_die_bond":
            tgt = target or "silicon_die"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(bond_force_n=0.90, dwell_s=0.15, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_wafer_probe",
                    used_fallback=used_fallback,
                )
            params.update(bond_force_n=3.4, dwell_s=0.45, use_stiff_cap=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_wafer_bond",
                used_fallback=used_fallback,
            )
        if call.skill == "micro_harness_mate":
            tgt = target or "jst_plug"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(snag_limit_n=3.8, speed=0.04, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_harness_probe",
                    used_fallback=used_fallback,
                )
            params.update(snag_limit_n=7.5, speed=0.038, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_harness_mate",
                used_fallback=used_fallback,
            )
        if call.skill == "hrc_safe_assemble":
            params.update(speed=0.22, yield_dist_m=0.26)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_hrc_ssm",
                used_fallback=used_fallback,
            )
        # 6. Tier-3 2027 50 um Active Photonic Alignment & Bimanual Unitree G1 Cable-Tie Cinching
        if call.skill == "micro_optical_align":
            tgt = target or "glass_ferrule"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.75, dwell_s=0.25, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_optical_scan",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=1.10, dwell_s=1.20, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_optical_align",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_cable_cinch":
            tgt = target or "zip_tie_tab"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(cinch_limit_n=3.5, speed=0.032, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_cinch_probe",
                    used_fallback=used_fallback,
                )
            params.update(cinch_limit_n=5.2, speed=0.042, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_cable_cinch",
                used_fallback=used_fallback,
            )
        # 7. Tier-4 2027 25 um Thermal-Drift MEMS Interferometry & Bimanual G1 Tactile Handoff
        if call.skill == "nano_piezo_align":
            tgt = target or "mems_reticle"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.65, dwell_s=0.35, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_mems_drift_scan",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=0.90, dwell_s=1.05, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_mems_nano_lock",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_tactile_handoff":
            tgt = target or "optical_prism"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(handoff_limit_n=3.4, speed=0.030, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_handoff_probe",
                    used_fallback=used_fallback,
                )
            params.update(handoff_limit_n=5.2, speed=0.042, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_tactile_handoff",
                used_fallback=used_fallback,
            )
        # 8. Tier-5 2027 10 um Thermal-Shock Nanomanipulation & Atraumatic Surgical Suture Tensioning
        if call.skill == "sub10um_thermal_shock":
            tgt = target or "nano_crystal"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.60, dwell_s=0.30, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_sub10um_probe",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=0.80, dwell_s=1.20, closed_loop_servo=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_sub10um_servo",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_suture_tension":
            tgt = target or "suture_lead"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(suture_limit_n=2.8, speed=0.028, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_suture_probe",
                    used_fallback=used_fallback,
                )
            params.update(suture_limit_n=4.0, speed=0.036, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_suture_tension",
                used_fallback=used_fallback,
            )
        # 9. Tier-6 2027 5 um Wafer Probe-Card Kelvin Contact & Bimanual G1 Thermal+Tweezer PCB Rework
        if call.skill == "sub5um_probe_card":
            tgt = target or "micro_bump"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.50, dwell_s=0.25, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_sub5um_probe",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=0.68, dwell_s=1.15, closed_loop_servo=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_sub5um_servo",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_bimanual_rework":
            tgt = target or "qfp_ic"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(tip_temp_c=165.0, dwell_s=0.20, extract_limit_n=2.2, speed=0.025, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_rework_probe",
                    used_fallback=used_fallback,
                )
            params.update(
                tip_temp_c=285.0,
                dwell_s=1.10,
                extract_limit_n=3.8,
                speed=0.036,
                thermo_stop=True,
                wait_for_melt=True,
                probe_only=0.0,
            )
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_bimanual_rework",
                used_fallback=used_fallback,
            )
        # 10. Tier-7 2027 Non-Newtonian Viscous Micro-Dispensing & Sub-2 um Piezo-Flexure Nanopositioning
        if call.skill == "viscous_dispense":
            tgt = target or "micro_channel"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(dispense_pressure_n=0.90, dwell_s=0.25, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_viscous_probe",
                    used_fallback=used_fallback,
                )
            params.update(dispense_pressure_n=1.75, dwell_s=2.40, flow_stop=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_viscous_dispense",
                used_fallback=used_fallback,
            )
        if call.skill == "sub2um_flexure":
            tgt = target or "piezo_cantilever"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.42, dwell_s=0.25, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_sub2um_probe",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=0.55, dwell_s=1.45, closed_loop_servo=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_sub2um_servo",
                used_fallback=used_fallback,
            )
        # 11. Tier-8 2027 800 nm Optical Lithography Alignment & Floating-Base Unitree G1 WBC Loco-Manipulation
        if call.skill == "sub1um_litho_align":
            tgt = target or "quartz_reticle"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.36, dwell_s=0.25, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_sub1um_probe",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=0.46, dwell_s=1.55, closed_loop_servo=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_sub1um_servo",
                used_fallback=used_fallback,
            )
        if call.skill == "g1_wbc_loco_manip":
            tgt = target or "fragile_module"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(f_cap=6.0, speed=0.10, distance=0.02, qp_mu=0.32, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_g1_wbc_probe",
                    used_fallback=used_fallback,
                )
            params.update(f_cap=19.5, speed=0.16, distance=0.102, qp_mu=0.32, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_g1_wbc_push",
                used_fallback=used_fallback,
            )
        # 12. Tier-9 2027 250 nm Atomic-Force Cantilever Positioning & Bimanual Compliant Membrane Alignment
        if call.skill == "sub250nm_afm_lock":
            tgt = target or "afm_sample"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.20, dwell_s=0.25, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_sub250nm_probe",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=0.26, dwell_s=1.65, closed_loop_servo=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_sub250nm_servo",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_membrane_drape":
            tgt = target or "membrane_tab"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(drape_limit_n=2.6, speed=0.028, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_membrane_probe",
                    used_fallback=used_fallback,
                )
            params.update(drape_limit_n=3.8, speed=0.034, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_membrane_drape",
                used_fallback=used_fallback,
            )
        # 13. Tier-10 2027 100 nm Quantum Optical-Cavity Interferometry & Coordinated Dual-Arm Handover
        if call.skill == "sub100nm_quantum_lock":
            tgt = target or "quantum_cavity"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.20, dwell_s=0.25, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_sub100nm_probe",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=0.26, dwell_s=1.65, closed_loop_servo=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_sub100nm_servo",
                used_fallback=used_fallback,
            )
        if call.skill == "dex_dual_handover":
            tgt = target or "optical_cartridge"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(handover_limit_n=2.6, speed=0.028, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_dual_handover_probe",
                    used_fallback=used_fallback,
                )
            params.update(handover_limit_n=4.0, speed=0.032, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_dual_handover_dock",
                used_fallback=used_fallback,
            )
        # 14. Tier-11 2027 50 nm Sub-Diffraction EUV Nano-Stage & Holonomic Mobile-Base Multi-Station Handover
        if call.skill == "sub50nm_euv_lock":
            tgt = target or "euv_pellicle"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.18, dwell_s=0.30, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_sub50nm_probe",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=0.24, dwell_s=1.60, closed_loop_servo=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_sub50nm_servo",
                used_fallback=used_fallback,
            )
        if call.skill == "mobile_station_handover":
            tgt = target or "metrology_canister"
            if tgt not in self._probed_entities:
                self._probed_entities.add(tgt)
                params.update(press_force_n=0.35, probe_only=1.0)
                return PolicyProposal(
                    call=replace(call, params=params),
                    is_probe=True,
                    source="adaptive_mobile_handover_probe",
                    used_fallback=used_fallback,
                )
            params.update(press_force_n=2.10, use_stiff_cap=True, probe_only=0.0)
            return PolicyProposal(
                call=replace(call, params=params),
                source="adaptive_mobile_handover",
                used_fallback=used_fallback,
            )

        return PolicyProposal(call=call, source="adaptive_default", used_fallback=used_fallback)
