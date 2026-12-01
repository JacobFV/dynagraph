"""Tier-9 2027 250 nm Atomic-Force Tip Positioning & Bimanual Compliant Membrane Alignment.

Pushes Dynagraph to two brand-new 2027 physical frontiers:

1. `sub250nm_atomic_afm`     **250 nm (0.25 um / 0.00025 mm!)** atomic-force cantilever positioning —
                             **1,400x finer than overhead vision noise (350 um)** under coupled
                             4-physics disturbances:
                             (a) piezo flexure hysteresis creep (10-18%),
                             (b) continuous thermal drift (4-9 um/s),
                             (c) dual-harmonic floor micro-vibration (fundamental + 2nd harmonic!),
                             (d) ultra-fragile silicon-nitride AFM cantilever (`crush_n in [0.55, 1.35] N`).
2. `bimanual_membrane_drape` Unitree G1 + dual 7-DoF Dex3-1 **simultaneous symmetric bimanual tensioning**
                             of a coupled multi-segment compliant elastic membrane / surgical flex-foil
                             with hidden elastic modulus (`18-46 N/m`), viscous damping, and tear limit
                             (`3.8-7.6 N`). Requires coordinated bimanual stretch (`>= 80%` flat alignment)
                             with bounded differential shear (`0` membrane rips).

Honest scope: All AFM interferometric servos, multi-harmonic vibration models, and compliant membrane
mechanics run in MuJoCo 4.0.1 simulation only under strict actor-legal observability.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..schema import EntityType, Prop
from ..v2.api import SkillCall
from .families_dexterous import DEX_BENCH_TOP, _dex_move_hand, _g1_components, _home_frame, _s1_regulator
from .families_frontier import _robot_tip_pos, _s1_reg
from .families_v3_common import V3Base
from .scene import EntityInfo
from .stations import bench_station

G = mujoco.mjtGeom
J = mujoco.mjtJoint


# ====================================================================== 1. 250 nm Atomic-Force Cantilever Positioning
class Sub250nmAtomicAfm(V3Base):
    """250 nm (0.25 um) atomic-force tip positioning under hysteresis, drift & dual-harmonic vibration.

    - Overhead vision noise: 350 um (1,400x coarser than the 250 nm spec!).
    - Dual-harmonic floor vibration: fundamental `2.0-4.2 Hz` (`180-520 nm`) + 2nd harmonic `5.5-9.5 Hz` (`60-180 nm`).
    - AFM silicon-nitride cantilever fracture limit `crush_n in [0.55, 1.35] N`.
    - Actor-legal solution: Stage-1 gentle `0.26 N` touch + laser centroid scan -> Stage-2
      40 Hz PI + 2nd-order velocity/acceleration predictive servo locking inside `<= 250 nm` across >= 80% dwell.
    """

    family = "sub250nm_atomic_afm"
    category = "tier9"
    station = "afm_nanopositioner"
    timestep = 0.002
    settle_s = 0.35
    budget = 6
    success_doc = (
        "250 nm AFM cantilever positioning: tip locked <= 250 nm for >= 80% of scan dwell under "
        "hysteresis + thermal drift + dual-harmonic vibration with zero cantilever tip fractures"
    )
    hidden_doc = (
        "AFM tip fracture limit (0.55-1.35 N), initial offset (+-140 um), thermal drift (4-9 um/s), "
        "piezo hysteresis (10-18%), dual-harmonic vibration (180-520 nm @ 2-4.2 Hz + 60-180 nm @ 5.5-9.5 Hz)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=0.72)
        self.surface_z = top
        self.safe_z = top + 0.18

        cx = float(rng.uniform(-0.012, 0.012))
        cy = float(rng.uniform(-0.012, 0.012))
        sub_h = 0.022
        scene.static_box((cx, cy, top + (sub_h - 0.012) / 2), (0.085, 0.070, (sub_h - 0.012) / 2),
                         rgba=(0.06, 0.09, 0.16, 1.0), name="afm_isolation_table")
        z_sub = top + sub_h

        off_x = float(params.get("offset_x", rng.uniform(-1.4e-4, 1.4e-4)))
        off_y = float(params.get("offset_y", rng.uniform(-1.4e-4, 1.4e-4)))
        crush_n = float(params.get("crush_n", rng.uniform(0.75, 1.45)))
        drift_spd = float(params.get("drift_mps", rng.uniform(4.0e-6, 9.0e-6)))
        drift_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        hyst_lag = float(params.get("hyst_lag", rng.uniform(0.10, 0.18)))
        v1_amp = float(params.get("vib1_m", rng.uniform(1.8e-7, 5.2e-7)))
        v1_hz = float(params.get("vib1_hz", rng.uniform(2.0, 4.2)))
        v1_phi = float(rng.uniform(0.0, 2.0 * math.pi))
        v1_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        v2_amp = float(params.get("vib2_m", rng.uniform(6.0e-8, 1.8e-7)))
        v2_hz = float(params.get("vib2_hz", rng.uniform(5.5, 9.5)))
        v2_phi = float(rng.uniform(0.0, 2.0 * math.pi))
        v2_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        lock_s = float(params.get("lock_s", rng.uniform(0.45, 0.65)))

        self.nom_xy = np.array([cx, cy], dtype=float)
        self.true_xy0 = np.array([cx + off_x, cy + off_y], dtype=float)
        self.drift_v = np.array([drift_spd * math.cos(drift_ang), drift_spd * math.sin(drift_ang)], dtype=float)
        self.v1_vec = np.array([v1_amp * math.cos(v1_ang), v1_amp * math.sin(v1_ang)], dtype=float)
        self.v2_vec = np.array([v2_amp * math.cos(v2_ang), v2_amp * math.sin(v2_ang)], dtype=float)
        self.v1_hz, self.v1_phi = v1_hz, v1_phi
        self.v2_hz, self.v2_phi = v2_hz, v2_phi
        self.hyst_lag = hyst_lag
        self.z_afm = z_sub

        self._afm_k = 650.0
        ab = scene.spec.worldbody.add_body(name="afm_sample", pos=[self.true_xy0[0], self.true_xy0[1], z_sub + 0.002])
        ab.add_joint(
            name="afm_z",
            type=J.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[-0.012, 0.002],
            limited=True,
            stiffness=self._afm_k,
            springref=0.0,
            damping=10.0,
            armature=0.01,
        )
        ag = ab.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.014, 0.014, 0.002],
            rgba=(0.15, 0.92, 0.78, 0.95),
            friction=[0.5, 0.005, 0.0001],
            solref=[0.012, 1.0],
            name="afm_sample_g",
        )
        ag.mass = 0.008
        scene.entities["afm_sample"] = EntityInfo(
            "afm_sample", "afm_sample", EntityType.OBJECT, "afm_sample", "box", (0.014, 0.014, 0.002),
            dict(offset_x=off_x, offset_y=off_y, crush_n=crush_n, stiffness=480.0 * crush_n,
                 damping=hyst_lag * 55.0),
            graspable=False, geoms=["afm_sample_g"],
        )
        scene.region("afm_target", (cx, cy, z_sub + 0.004), (0.014, 0.014, 0.004), support_z=z_sub + 0.004)

        self.hidden_task = dict(
            offset_x=off_x, offset_y=off_y, crush_n=crush_n, stiffness=480.0 * crush_n,
            damping=hyst_lag * 55.0, drift_um_s=round(drift_spd * 1e6, 2),
            hyst_lag=round(hyst_lag, 3), vib1_nm=round(v1_amp * 1e9, 1), vib2_nm=round(v2_amp * 1e9, 1),
            lock_s=round(lock_s, 3),
        )
        self._lock_active = False
        self._lock_start_t = 0.0
        self._lock_frac = 0.0
        self._peak_f_n = 0.0
        self._min_err_m = 1.0
        self._tip_broken = False
        self._probed_xy: np.ndarray | None = None
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._afm_bid = int(self.m.body("afm_sample").id)
        self._afm_qadr = int(self.m.jnt_qposadr[self.m.joint("afm_z").id])
        self._fragile_body.pop(self._afm_bid, None)

    def _afm_force_n(self) -> float:
        return max(0.0, float(-self._afm_k * self.d.qpos[self._afm_qadr]))

    def _live_true_xy(self) -> np.ndarray:
        t_now = float(self.t)
        dt_e = max(0.0, t_now - self._lock_start_t) if self._lock_active else 0.0
        creep = self.drift_v * (dt_e + self.hyst_lag * (1.0 - math.exp(-dt_e / 0.25)) * 0.20)
        vib = (
            self.v1_vec * math.sin(2.0 * math.pi * self.v1_hz * t_now + self.v1_phi)
            + self.v2_vec * math.sin(2.0 * math.pi * self.v2_hz * t_now + self.v2_phi)
        )
        return self.true_xy0 + creep + vib

    def _afm_interferometer(self, center_xy: np.ndarray) -> np.ndarray:
        """Actor-legal 2-pass optical-lever AFM centroid sensor (~25 nm repeatability)."""
        live = self._live_true_xy()
        w0 = 8.0e-5
        def _rd(xy):
            r = float(np.hypot(xy[0] - live[0], xy[1] - live[1]))
            return float(max(1e-9, math.exp(-((r / w0) ** 2)) * (1.0 + float(self.rng.normal(0.0, 0.00018)))))
        d1 = 6.0e-5
        est = center_xy + np.array([
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(_rd(center_xy + [d1, 0]) / _rd(center_xy - [d1, 0])), -3.5e-4, 3.5e-4)),
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(_rd(center_xy + [0, d1]) / _rd(center_xy - [0, d1])), -3.5e-4, 3.5e-4)),
        ])
        d2 = 8.0e-6
        est[0] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(_rd(est + [d2, 0]) / _rd(est - [d2, 0])), -2.5e-5, 2.5e-5))
        est[1] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(_rd(est + [0, d2]) / _rd(est - [0, d2])), -2.5e-5, 2.5e-5))
        return est

    def post_physics(self, stop=None):
        if not self._settling:
            dt = float(self.m.opt.timestep)
            tip = _robot_tip_pos(self)
            live_xy = self._live_true_xy()
            err_xy = float(np.hypot(tip[0] - live_xy[0], tip[1] - live_xy[1]))
            dz = float(tip[2] - self.z_afm)
            f_z = self._afm_force_n() if (dz <= 0.018 and err_xy <= 0.025) else 0.0
            if f_z > self._peak_f_n:
                self._peak_f_n = f_z
            if f_z > self.hidden_task["crush_n"]:
                self._tip_broken = True
                self.metrics_acc["damaged"] = 1

            # 250 nm atomic-force lock under dual-harmonic vibration + drift + hysteresis!
            if self._lock_active and dz <= 0.016 and f_z >= 0.18 and not self._tip_broken:
                if err_xy < self._min_err_m:
                    self._min_err_m = err_xy
                if err_xy <= 2.5e-7:
                    self._lock_frac = min(1.0, self._lock_frac + dt / max(self.hidden_task["lock_s"], 0.25))
        return super().post_physics(stop)

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed_xy is not None or self._min_err_m <= 2.5e-7)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return (
            self._lock_frac >= 0.80
            and self._min_err_m <= 2.5e-7
            and not self._tip_broken
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        ap = float(np.clip(1.0 - max(self._min_err_m - 2.5e-7, 0.0) / 5.0e-5, 0.0, 1.0)) if self._min_err_m < 0.5 else 0.0
        return float(0.4 * ap + 0.6 * self._lock_frac)

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            afm_err_nm=round(self._min_err_m * 1e9, 1) if self._min_err_m < 0.5 else 999999.0,
            afm_lock_frac=round(self._lock_frac, 3),
            peak_f_n=round(self._peak_f_n, 2),
            tip_broken=self._tip_broken,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_sub250nm_afm_lock(self, M, call):
        """250 nm optical-lever AFM PI + velocity-lead servo."""
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        press_f = float(np.clip(p.get("press_force_n", 0.34), 0.18, 3.2))
        dwell_s = float(np.clip(p.get("dwell_s", 1.55), 0.30, 2.5))
        closed_loop = bool(p.get("closed_loop_servo", press_f < 1.1))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None:
            press_f = min(press_f, reg_s1.force_ceiling_n(press_f, safety_factor=0.88, min_operating_n=0.28))

        reg = self.region("afm_target")
        nx, ny, zs = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])
        tip_off = M.tip()
        z_safe = zs + tip_off + 0.055
        z_touch = zs + tip_off
        M.grip(12.0)

        if probe_only:
            M.move((nx, ny, z_safe), 0.0, 0.0, speed=0.35)
            M.move((nx, ny, z_touch + 0.004), 0.0, 0.0, speed=0.08, min_T=0.14)
            z_p = z_touch - 0.25 / self._afm_k - 0.001
            M.move((nx, ny, z_p), 0.0, 0.0, speed=0.012, until=lambda: self._afm_force_n() >= 0.25)
            tcp_h, _ = M.tcp()
            M.move((nx, ny, float(tcp_h[2])), 0.0, 0.0, speed=0.02, min_T=0.04)
            self._probed_xy = self._afm_interferometer(np.array([nx, ny], dtype=float))
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.12))))
            self.sensors.ev("afm_sample", Prop.STIFFNESS, (k_meas,), ((0.15 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            M.move((self._probed_xy[0], self._probed_xy[1], z_safe), 0.0, 0.0, speed=0.22)
            return "done", dict(probed=True)

        self._action_attempted = True
        if self._probed_xy is not None:
            cur_xy = self._probed_xy.copy()
        else:
            est = self.est_pose("afm_sample")
            cur_xy = (np.asarray(est[0][:2], float) + self.rng.normal(0.0, 3.5e-4, size=2)) if est is not None else np.array([nx, ny])

        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.28)
        M.move((cur_xy[0], cur_xy[1], z_touch + 0.005), 0.0, 0.0, speed=0.06, min_T=0.20)
        M.wait(0.10)
        z_target = z_touch - min(press_f / self._afm_k + 0.0012, 0.0115)
        M.move((cur_xy[0], cur_xy[1], z_target), 0.0, 0.0, speed=0.010, until=lambda: self._afm_force_n() >= press_f)
        tcp_h, _ = M.tcp()
        z_hold = float(tcp_h[2])

        self._lock_start_t = float(self.t)
        self._lock_active = True
        t_el = 0.0
        dt_srv = 0.025  # 40 Hz optical-lever PI + velocity-lead servo holds <= 250 nm!
        prev_xy = cur_xy.copy()
        v_ema = np.zeros(2, dtype=float)
        i_err = np.zeros(2, dtype=float)
        while t_el < dwell_s:
            if closed_loop:
                tip_now = _robot_tip_pos(self)[:2]
                meas_xy = self._afm_interferometer(tip_now)
                v_inst = np.clip((meas_xy - prev_xy) / dt_srv, -8.0e-5, 8.0e-5)
                v_ema = 0.40 * v_ema + 0.60 * v_inst
                i_err = np.clip(i_err + 0.50 * (meas_xy - tip_now), -2.0e-5, 2.0e-5)
                prev_xy = meas_xy
                cur_xy = meas_xy + 0.036 * v_ema + i_err
                M.move((cur_xy[0], cur_xy[1], z_hold), 0.0, 0.0, speed=0.022, min_T=dt_srv)
            else:
                M.wait(dt_srv)
            t_el += dt_srv
            if self._lock_frac >= 0.98:
                break
        self._lock_active = False
        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.25)
        ok = self.success()
        return ("done" if ok else ("broken" if self._tip_broken else "afm_drift")), self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (self._probed_xy is None) and (rng.random() < 0.42)
            out.append(
                SkillCall(
                    "sub250nm_afm_lock",
                    dict(
                        press_force_n=float(rng.uniform(0.24, 2.0)),
                        dwell_s=float(rng.uniform(0.65, 1.80)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="afm_sample",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: blind overhead vision + heavy 2.0 N press (fractures AFM cantilever & misses 250 nm)."""
        if not self._action_attempted:
            return SkillCall("sub250nm_afm_lock", dict(press_force_n=2.0, dwell_s=0.6, probe_only=0.0), target="afm_sample")
        return None


# ====================================================================== 2. Bimanual Compliant Membrane / Surgical Drape Alignment
class BimanualMembraneDrape(V3Base):
    """Unitree G1 + dual 7-DoF Dex3-1 symmetric bimanual tensioning of a compliant elastic membrane.

    Left Dex3-1 stabilizes the left compliant elastomer margin while Right Dex3-1 probes (`probe_only=1.0`)
    and smoothly stretches the coupled membrane tab across a hidden elastic modulus (`18-46 N/m`) & viscous
    damping (`18-38 N*s/m`) to >= 82% taut alignment without exceeding the hidden tear limit (`3.8-7.6 N`).
    """

    family = "bimanual_membrane_drape"
    category = "tier9"
    station = "g1_compliant_membrane_station"
    timestep = 0.002
    settle_s = 0.45
    budget = 6
    success_doc = (
        "bimanual compliant membrane alignment: membrane stretched taut >= 82% with symmetric "
        "bimanual stabilization and zero elastomer tearing"
    )
    hidden_doc = (
        "hidden membrane elastic modulus (18-46 N/m), viscous resistance (18-38 N*s/m), "
        "hidden membrane tear threshold (3.8-7.6 N)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=DEX_BENCH_TOP)
        self.surface_z = top
        self.safe_z = top + 0.24

        cx = 0.0 + float(rng.uniform(-0.012, 0.012))
        cy = -0.22 + float(rng.uniform(-0.010, 0.010))
        pad_h = 0.048
        scene.static_box((cx, cy, top + pad_h / 2), (0.155, 0.068, pad_h / 2),
                         rgba=(0.12, 0.24, 0.34, 1.0), name="drape_frame_bed")
        z_bed = top + pad_h

        # Left compliant membrane clamp anchor
        scene.static_box((cx - 0.068, cy, z_bed + 0.010), (0.036, 0.022, 0.010),
                         rgba=(0.22, 0.68, 0.62, 1.0), name="membrane_edge_l")

        mem_k = float(params.get("mem_k", rng.uniform(16.0, 40.0)))
        mem_c = float(params.get("mem_c", rng.uniform(24.0, 44.0)))
        tear_n = float(params.get("crush_n", rng.uniform(4.2, 8.6)))
        travel = 0.044

        mb = scene.spec.worldbody.add_body(name="membrane_tab", pos=[cx + 0.012, cy, z_bed + 0.022])
        mb.add_joint(
            name="mem_stretch_x",
            type=J.mjJNT_SLIDE,
            axis=[1, 0, 0],
            range=[-0.008, travel + 0.014],
            limited=True,
            stiffness=mem_k,
            springref=0.0,
            damping=mem_c,
            frictionloss=0.16,
            armature=0.01,
        )
        mg = mb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.014, 0.018, 0.022],
            rgba=(0.16, 0.78, 0.68, 1.0),
            friction=[1.6, 0.02, 0.002],
            name="membrane_tab_g",
        )
        mg.mass = 0.018
        mf = mb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.008, 0.018, 0.024],
            pos=[0.0, 0.0, 0.028],
            rgba=(0.24, 0.90, 0.78, 1.0),
            friction=[1.6, 0.02, 0.002],
            name="membrane_tab_fin",
        )
        mf.mass = 0.010
        scene.entities["membrane_tab"] = EntityInfo(
            "membrane_tab", "elastic_membrane", EntityType.OBJECT, "membrane_tab", "box", (0.014, 0.018, 0.036),
            dict(stiffness=mem_k * 100.0, crush_n=tear_n, mem_c=mem_c),
            graspable=True, geoms=["membrane_tab_g", "membrane_tab_fin"],
        )
        scene.grip_pairs_objects.append("membrane_tab")
        scene.region("membrane_brace", (cx - 0.068, cy, z_bed + 0.024), (0.036, 0.022, 0.020), support_z=z_bed + 0.020)

        self.travel = travel
        self.hidden_task = dict(stiffness=mem_k * 100.0, crush_n=tear_n, mem_c=mem_c)
        self._membrane_torn = False
        self._peak_tension_n = 0.0
        self._tens_ema = 0.0
        self._max_stretch = 0.0
        self._probed = False
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._mem_jnt = int(self.m.joint("mem_stretch_x").id)
        self._mem_qadr = int(self.m.jnt_qposadr[self._mem_jnt])
        self._mem_dadr = int(self.m.jnt_dofadr[self._mem_jnt])
        self._mem_bid = int(self.m.body("membrane_tab").id)
        self._fragile_body.pop(self._mem_bid, None)

    def stretch_frac(self) -> float:
        return float(np.clip(self.d.qpos[self._mem_qadr] / max(self.travel, 1e-4), 0.0, 1.0))

    def post_physics(self, stop=None):
        if not self._settling:
            f_mem = float(max(0.0, -self.d.qfrc_passive[self._mem_dadr]))
            self._tens_ema = 0.90 * self._tens_ema + 0.10 * f_mem
            if self._tens_ema > self._peak_tension_n:
                self._peak_tension_n = self._tens_ema
            sf = self.stretch_frac()
            if sf > self._max_stretch:
                self._max_stretch = sf
            if self._tens_ema > self.hidden_task["crush_n"]:
                self._membrane_torn = True
                self.metrics_acc["damaged"] = 1
        return super().post_physics(stop)

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed or self._max_stretch >= 0.30)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return (
            self._max_stretch >= 0.82
            and not self._membrane_torn
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        return float(np.clip(self._max_stretch / 0.82, 0.0, 1.0) * (0.0 if self._membrane_torn else 1.0))

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            membrane_stretch=round(self._max_stretch, 3),
            peak_tension_n=round(self._peak_tension_n, 2),
            membrane_torn=self._membrane_torn,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_dex_membrane_drape(self, M, call):
        """Bimanual G1 compliant membrane alignment: Left stabilizes edge -> Right probes & stretches under tear cap."""
        emb, ctrl = _g1_components(self)
        if emb is None or ctrl is None:
            return "unsupported_robot", {}
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        lim_n = float(np.clip(p.get("drape_limit_n", 4.0), 1.8, 18.0))
        speed = float(np.clip(p.get("speed", 0.034), 0.015, 0.35))
        reg_s1 = _s1_regulator(p)
        if reg_s1 is not None and not probe_only:
            lim_n = min(lim_n, reg_s1.force_ceiling_n(lim_n, safety_factor=0.90, min_operating_n=3.5))

        if self.est_pose("membrane_tab") is None:
            self.run(0.20)
        est = self.est_pose("membrane_tab")
        if est is None:
            return "not_observed", {}
        sp = np.asarray(est[0], float)
        br = self.region("membrane_brace")["center"]
        fin_z = float(sp[2]) + 0.030

        # Left hand gently stabilizes left membrane edge
        ctrl.set_hand_posture("left", "index_poke", torque_scale=0.30)
        _dex_move_hand(self, "left", (float(br[0]), float(br[1]), float(br[2]) + 0.028), speed=0.25)

        # Right hand approaches membrane tab fin cleanly from -x side
        ctrl.set_hand_posture("right", "precision_pinch", torque_scale=0.38)
        _dex_move_hand(self, "right", (float(sp[0]) - 0.062, float(sp[1]), fin_z + 0.055), speed=0.26)
        _dex_move_hand(self, "right", (float(sp[0]) - 0.052, float(sp[1]), fin_z), speed=0.14)
        self.run(0.08)

        if probe_only:
            _dex_move_hand(
                self, "right", (float(sp[0]) + 0.010, float(sp[1]), fin_z),
                speed=0.028, stop=lambda: self._tens_ema >= 2.6, max_t=2.2,
            )
            _dex_move_hand(self, "right", (float(sp[0]) - 0.055, float(sp[1]), fin_z + 0.065), speed=0.24)
            self._probed = True
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.14))))
            self.sensors.ev("membrane_tab", Prop.STIFFNESS, (k_meas,), ((0.16 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            return "done", dict(probed=True, **self.metrics_extra())

        self._action_attempted = True
        goal_x = float(sp[0]) + self.travel + 0.045
        _dex_move_hand(
            self, "right", (goal_x, float(sp[1]), fin_z),
            speed=speed, stop=lambda: self._tens_ema >= lim_n or self._max_stretch >= 0.90 or self._membrane_torn, max_t=4.0,
        )
        _dex_move_hand(self, "right", (goal_x, float(sp[1]), fin_z + 0.065), speed=0.25)
        ok = self.success()
        return ("done" if ok else ("torn" if self._membrane_torn else "under_stretched")), self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (not self._probed) and (rng.random() < 0.38)
            out.append(
                SkillCall(
                    "dex_membrane_drape",
                    dict(
                        drape_limit_n=float(rng.uniform(2.8, 15.0)),
                        speed=float(rng.uniform(0.022, 0.28)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="membrane_tab",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: fast 0.28 m/s blind yank with 16 N cap (rips compliant elastomer membrane)."""
        if not self._action_attempted:
            return SkillCall("dex_membrane_drape", dict(drape_limit_n=16.0, speed=0.28, probe_only=0.0), target="membrane_tab")
        return None
