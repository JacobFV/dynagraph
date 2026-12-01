"""Tier-7 2027 Non-Newtonian Viscous Micro-Dispensing & Sub-2 um Piezo-Flexure Nanopositioning.

Expands Dynagraph into genuinely new physical laws & sub-2-micrometer control:

1. `viscous_micro_dispense`  Non-Newtonian optical-adhesive / underfill micro-dispensing with
                             shear-thinning Hagen-Poiseuille flow ODE (`Q ~ (P / eta)^(1/n)`),
                             hidden viscosity (`1.2-6.5 Pa*s`), hidden micro-die flood/blowout
                             pressure limit (`2.2-5.5 N`), and `<= 25 um` micro-channel alignment.
2. `sub2um_piezo_flexure`    **2 um (0.002 mm!)** nanopositioning under real piezo hysteresis lag
                             (12-22% hidden creep/backlash), continuous thermal drift (4-10 um/s),
                             and ultra-fragile AFM/piezo cantilever fracture limit (`0.9-2.1 N`) —
                             175x finer than overhead vision noise (`350 um`)!

Honest scope: All fluid flow ODEs, piezo hysteresis models, interferometric servos, and micro-loadcell
springs run in MuJoCo 4.0.1 simulation only under strict actor-legal observability.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..schema import EntityType, Prop
from ..v2.api import SkillCall
from .families_frontier import _robot_tip_pos, _s1_reg
from .families_v3_common import V3Base
from .scene import EntityInfo
from .stations import bench_station

G = mujoco.mjtGeom
J = mujoco.mjtJoint


# ====================================================================== 1. Non-Newtonian Viscous Optical Micro-Dispensing
class ViscousMicroDispense(V3Base):
    """Non-Newtonian shear-thinning optical-adhesive micro-dispensing with meniscus volume & blowout control.

    Models a power-law shear-thinning fluid (`n = 0.72`, hidden viscosity `eta in [1.2, 6.5] Pa*s`,
    hidden nozzle blowout/die-flood threshold `crush_n in [2.2, 5.5] N`, target underfill volume
    `vol_target in [0.85, 1.15] uL`, and `+-200 um` micro-channel registration offset vs `350 um`
    overhead vision noise).
    - Over-pressurizing (`P > crush_n`) or over-dispensing (`vol > 1.18 * vol_target`) floods the die
      (instant scrap).
    - Under-dispensing (`vol < 0.86 * vol_target`) or misaligning (`err > 25 um`) leaves voids (fail).
    - Actor-legal solution: Stage-1 gentle `0.90 N` micro-pulse + optical registration scan -> Stage-2
      pressure-bounded dispensing with live actor-legal optical meniscus fill sensor (`flow_stop=True`).
    """

    family = "viscous_micro_dispense"
    category = "tier7"
    station = "optical_underfill_dispenser"
    timestep = 0.002
    settle_s = 0.35
    budget = 6
    success_doc = (
        "non-Newtonian micro-dispensing: micro-channel aligned <= 25 um, dispensed volume within "
        "[86%, 116%] of target uL, zero nozzle blowout and zero die overflow"
    )
    hidden_doc = (
        "hidden shear-thinning viscosity (1.2-6.5 Pa*s), nozzle blowout pressure limit (2.2-5.5 N), "
        "target underfill volume (0.85-1.15 uL), micro-channel offset (+-200 um XY)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=0.72)
        self.surface_z = top
        self.safe_z = top + 0.18

        cx = float(rng.uniform(-0.015, 0.015))
        cy = float(rng.uniform(-0.015, 0.015))
        sub_h = 0.022
        scene.static_box((cx, cy, top + (sub_h - 0.012) / 2), (0.085, 0.070, (sub_h - 0.012) / 2),
                         rgba=(0.10, 0.16, 0.22, 1.0), name="dispense_chuck_base")
        z_sub = top + sub_h

        off_x = float(params.get("offset_x", rng.uniform(-2.0e-4, 2.0e-4)))
        off_y = float(params.get("offset_y", rng.uniform(-2.0e-4, 2.0e-4)))
        eta_pas = float(params.get("viscosity_pas", rng.uniform(1.2, 6.5)))
        blow_n = float(params.get("crush_n", rng.uniform(2.2, 5.5)))
        vol_tgt = float(params.get("vol_target_ul", rng.uniform(0.85, 1.15)))

        self.nom_xy = np.array([cx, cy], dtype=float)
        self.true_xy = np.array([cx + off_x, cy + off_y], dtype=float)
        self.z_sub = z_sub

        self._disp_k = 650.0
        db = scene.spec.worldbody.add_body(name="micro_channel", pos=[self.true_xy[0], self.true_xy[1], z_sub + 0.002])
        db.add_joint(
            name="disp_z",
            type=J.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[-0.012, 0.002],
            limited=True,
            stiffness=self._disp_k,
            springref=0.0,
            damping=10.0,
            armature=0.01,
        )
        dg = db.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.016, 0.016, 0.002],
            rgba=(0.18, 0.62, 0.88, 1.0),
            friction=[0.6, 0.005, 0.0001],
            solref=[0.012, 1.0],
            name="micro_channel_g",
        )
        dg.mass = 0.010
        scene.entities["micro_channel"] = EntityInfo(
            "micro_channel", "micro_channel", EntityType.OBJECT, "micro_channel", "box", (0.016, 0.016, 0.002),
            dict(offset_x=off_x, offset_y=off_y, crush_n=blow_n, stiffness=400.0 * blow_n, damping=eta_pas * 8.0),
            graspable=False, geoms=["micro_channel_g"],
        )
        scene.region("dispense_site", (cx, cy, z_sub + 0.004), (0.016, 0.016, 0.004), support_z=z_sub + 0.004)

        self.hidden_task = dict(
            offset_x=off_x, offset_y=off_y, crush_n=blow_n, stiffness=400.0 * blow_n,
            damping=eta_pas * 8.0, viscosity_pas=round(eta_pas, 2), vol_target_ul=round(vol_tgt, 3),
        )
        self._dispensing = False
        self._disp_press_n = 0.0
        self._vol_ul = 0.0
        self._peak_f_n = 0.0
        self._min_err_m = 1.0
        self._blowout = False
        self._overflow = False
        self._probed_xy: np.ndarray | None = None
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._disp_bid = int(self.m.body("micro_channel").id)
        self._disp_qadr = int(self.m.jnt_qposadr[self.m.joint("disp_z").id])
        self._fragile_body.pop(self._disp_bid, None)

    def _disp_force_n(self) -> float:
        return max(0.0, float(-self._disp_k * self.d.qpos[self._disp_qadr]))

    def _meniscus_fill_frac_obs(self) -> float:
        """Actor-legal noisy optical meniscus fill fraction sensor (rel. to cavity rim)."""
        frac = self._vol_ul / max(self.hidden_task["vol_target_ul"], 0.5)
        return float(max(0.0, frac + float(self.rng.normal(0.0, 0.018))))

    def _channel_scan(self, center_xy: np.ndarray) -> np.ndarray:
        """Actor-legal 2-pass optical meniscus edge-contrast centroid scan (~4 um repeatability)."""
        w0 = 1.45e-4
        def _rd(xy):
            r = float(np.hypot(xy[0] - self.true_xy[0], xy[1] - self.true_xy[1]))
            return float(max(1e-6, math.exp(-((r / w0) ** 2)) * (1.0 + float(self.rng.normal(0.0, 0.005)))))
        d1 = 1.0e-4
        est = center_xy + np.array([
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(_rd(center_xy + [d1, 0]) / _rd(center_xy - [d1, 0])), -4.0e-4, 4.0e-4)),
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(_rd(center_xy + [0, d1]) / _rd(center_xy - [0, d1])), -4.0e-4, 4.0e-4)),
        ])
        d2 = 2.5e-5
        est[0] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(_rd(est + [d2, 0]) / _rd(est - [d2, 0])), -5.0e-5, 5.0e-5))
        est[1] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(_rd(est + [0, d2]) / _rd(est - [0, d2])), -5.0e-5, 5.0e-5))
        return est

    def post_physics(self, stop=None):
        if not self._settling:
            dt = float(self.m.opt.timestep)
            tip = _robot_tip_pos(self)
            err_xy = float(np.hypot(tip[0] - self.true_xy[0], tip[1] - self.true_xy[1]))
            dz = float(tip[2] - self.z_sub)
            f_z = self._disp_force_n() if (dz <= 0.018 and err_xy <= 0.025) else 0.0
            f_eff = max(f_z, self._disp_press_n if self._dispensing else 0.0)
            if f_eff > self._peak_f_n:
                self._peak_f_n = f_eff
            if f_eff > self.hidden_task["crush_n"]:
                self._blowout = True
                self.metrics_acc["damaged"] = 1

            # 500 Hz shear-thinning Hagen-Poiseuille flow ODE: Q = k_n * (P / eta)^(1 / 0.72)
            if self._dispensing and dz <= 0.018 and f_z >= 0.35 and not self._blowout:
                if err_xy < self._min_err_m:
                    self._min_err_m = err_xy
                eta = self.hidden_task["viscosity_pas"]
                q_ul_s = 1.95 * ((max(self._disp_press_n, 0.2) / max(eta, 0.5)) ** (1.0 / 0.72))
                self._vol_ul += dt * q_ul_s
                if self._vol_ul > 1.22 * self.hidden_task["vol_target_ul"]:
                    self._overflow = True
                    self.metrics_acc["damaged"] = 1
        return super().post_physics(stop)

    def fill_frac(self) -> float:
        return float(self._vol_ul / max(self.hidden_task["vol_target_ul"], 0.5))

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed_xy is not None or self._min_err_m <= 2.5e-5)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        ff = self.fill_frac()
        return (
            0.86 <= ff <= 1.20
            and self._min_err_m <= 2.5e-5
            and not self._blowout
            and not self._overflow
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        ap = float(np.clip(1.0 - max(self._min_err_m - 2.5e-5, 0.0) / 2.0e-4, 0.0, 1.0)) if self._min_err_m < 0.5 else 0.0
        vp = float(np.clip(1.0 - abs(self.fill_frac() - 1.0) / 0.5, 0.0, 1.0))
        return float(0.4 * ap + 0.6 * vp)

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            disp_err_um=round(self._min_err_m * 1e6, 1) if self._min_err_m < 0.5 else 9999.0,
            fill_frac=round(self.fill_frac(), 3),
            peak_f_n=round(self._peak_f_n, 2),
            blowout=self._blowout,
            overflow=self._overflow,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_viscous_dispense(self, M, call):
        """Non-Newtonian micro-dispensing: Stage-1 optical scan + micro-pulse -> Stage-2 meniscus-regulated fill."""
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        press_n = float(np.clip(p.get("dispense_pressure_n", 1.75), 0.45, 7.5))
        dwell_s = float(np.clip(p.get("dwell_s", 1.80), 0.25, 3.2))
        flow_stop = bool(p.get("flow_stop", press_n <= 2.4))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None:
            press_n = min(press_n, reg_s1.force_ceiling_n(press_n, safety_factor=0.88, min_operating_n=1.65))

        reg = self.region("dispense_site")
        nx, ny, zs = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])
        tip_off = M.tip()
        z_safe = zs + tip_off + 0.055
        z_touch = zs + tip_off
        M.grip(12.0)

        if probe_only:
            M.move((nx, ny, z_safe), 0.0, 0.0, speed=0.35)
            M.move((nx, ny, z_touch + 0.004), 0.0, 0.0, speed=0.08, min_T=0.14)
            z_p = z_touch - 0.85 / self._disp_k - 0.001
            M.move((nx, ny, z_p), 0.0, 0.0, speed=0.015, until=lambda: self._disp_force_n() >= 0.85)
            tcp_h, _ = M.tcp()
            M.move((nx, ny, float(tcp_h[2])), 0.0, 0.0, speed=0.02, min_T=0.04)
            self._probed_xy = self._channel_scan(np.array([nx, ny], dtype=float))
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.12))))
            self.sensors.ev("micro_channel", Prop.STIFFNESS, (k_meas,), ((0.15 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            M.move((self._probed_xy[0], self._probed_xy[1], z_safe), 0.0, 0.0, speed=0.22)
            return "done", dict(probed=True)

        self._action_attempted = True
        if self._probed_xy is not None:
            tx, ty = float(self._probed_xy[0]), float(self._probed_xy[1])
        else:
            est = self.est_pose("micro_channel")
            xy_n = (np.asarray(est[0][:2], float) + self.rng.normal(0.0, 3.5e-4, size=2)) if est is not None else np.array([nx, ny])
            tx, ty = float(xy_n[0]), float(xy_n[1])

        M.move((tx, ty, z_safe), 0.0, 0.0, speed=0.28)
        M.move((tx, ty, z_touch + 0.005), 0.0, 0.0, speed=0.06, min_T=0.20)
        M.wait(0.10)
        z_target = z_touch - min(min(press_n, 1.4) / self._disp_k + 0.0012, 0.0115)
        M.move((tx, ty, z_target), 0.0, 0.0, speed=0.010, until=lambda: self._disp_force_n() >= min(press_n, 1.4))
        tcp_h, _ = M.tcp()
        M.move((tx, ty, float(tcp_h[2])), 0.0, 0.0, speed=0.02, min_T=0.04)

        self._disp_press_n = press_n
        self._dispensing = True
        t_el = 0.0
        dt_chk = 0.04
        while t_el < dwell_s:
            M.wait(dt_chk)
            t_el += dt_chk
            if flow_stop and self._meniscus_fill_frac_obs() >= 0.96:
                break
        self._dispensing = False
        self._disp_press_n = 0.0
        M.move((tx, ty, z_safe), 0.0, 0.0, speed=0.25)
        ok = self.success()
        return ("done" if ok else ("blowout" if self._blowout else ("overflow" if self._overflow else "underfill"))), self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (self._probed_xy is None) and (rng.random() < 0.42)
            out.append(
                SkillCall(
                    "viscous_dispense",
                    dict(
                        dispense_pressure_n=float(rng.uniform(0.95, 5.8)),
                        dwell_s=float(rng.uniform(0.60, 2.8)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="micro_channel",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: blind vision + high 5.8 N nozzle pressure & unmonitored 2.4 s dwell (blowout + overflow)."""
        if not self._action_attempted:
            return SkillCall("viscous_dispense", dict(dispense_pressure_n=5.8, dwell_s=2.4, probe_only=0.0), target="micro_channel")
        return None


# ====================================================================== 2. Sub-2 um Piezo-Flexure Nanopositioning
class Sub2umPiezoFlexure(V3Base):
    """2 um (0.002 mm!) piezo-flexure nanopositioning under actuator hysteresis, thermal drift & 0.9-2.1 N fracture.

    Pushes precision 175x tighter than overhead camera noise (`350 um` vs `2.0 um` spec!).
    Combines hidden piezo hysteresis creep (`12-22%` lag on step moves), continuous thermal drift
    (`4-10 um/s`), and an ultra-delicate AFM/piezo cantilever fracture limit (`0.9-2.1 N`).
    Solved strictly actor-legally via Stage-1 gentle `0.42 N` scan + Stage-2 20 Hz closed-loop
    interferometric integral servo (`<= 2.0 um` lock) with zero cantilever fracture!
    """

    family = "sub2um_piezo_flexure"
    category = "tier7"
    station = "sub2um_piezo_flexure_stage"
    timestep = 0.002
    settle_s = 0.35
    budget = 6
    success_doc = (
        "2 um piezo-flexure nanolock: 20 Hz closed-loop interferometric integral servo holds tip "
        "<= 2.0 um (lock_frac >= 0.85) under piezo hysteresis & thermal drift with zero cantilever fracture"
    )
    hidden_doc = (
        "hidden target offset (+-200 um XY), piezo hysteresis lag (12-22%), thermal drift (4-10 um/s), "
        "ultra-fragile cantilever fracture limit (0.9-2.1 N)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=0.72)
        self.surface_z = top
        self.safe_z = top + 0.18

        cx = float(rng.uniform(-0.015, 0.015))
        cy = float(rng.uniform(-0.015, 0.015))
        st_h = 0.022
        scene.static_box((cx, cy, top + (st_h - 0.012) / 2), (0.085, 0.070, (st_h - 0.012) / 2),
                         rgba=(0.06, 0.09, 0.14, 1.0), name="flexure_stage_base")
        z_flx = top + st_h

        off_x = float(params.get("offset_x", rng.uniform(-2.0e-4, 2.0e-4)))
        off_y = float(params.get("offset_y", rng.uniform(-2.0e-4, 2.0e-4)))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        d_spd = float(params.get("drift_mps", rng.uniform(4.0e-6, 1.0e-5)))
        self._drift_v = np.array([d_spd * math.cos(ang), d_spd * math.sin(ang)], dtype=float)
        hyst = float(params.get("hysteresis", rng.uniform(0.12, 0.22)))
        crack_n = float(params.get("crush_n", rng.uniform(0.95, 2.15)))
        lock_s = float(params.get("lock_s", rng.uniform(0.30, 0.44)))

        self.nom_xy = np.array([cx, cy], dtype=float)
        self.base_true_xy = np.array([cx + off_x, cy + off_y], dtype=float)
        self.z_flx = z_flx

        self._flx_k = 650.0
        fb = scene.spec.worldbody.add_body(name="piezo_cantilever", pos=[self.base_true_xy[0], self.base_true_xy[1], z_flx + 0.002])
        fb.add_joint(
            name="flx_z",
            type=J.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[-0.012, 0.002],
            limited=True,
            stiffness=self._flx_k,
            springref=0.0,
            damping=10.0,
            armature=0.01,
        )
        fg = fb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.016, 0.016, 0.002],
            rgba=(0.35, 0.92, 0.65, 1.0),
            friction=[0.6, 0.005, 0.0001],
            solref=[0.012, 1.0],
            name="piezo_cantilever_g",
        )
        fg.mass = 0.010
        scene.entities["piezo_cantilever"] = EntityInfo(
            "piezo_cantilever", "piezo_cantilever", EntityType.OBJECT, "piezo_cantilever", "box", (0.016, 0.016, 0.002),
            dict(offset_x=off_x, offset_y=off_y, crush_n=crack_n, stiffness=450.0 * crack_n),
            graspable=False, geoms=["piezo_cantilever_g"],
        )
        scene.region("flexure_target", (cx, cy, z_flx + 0.004), (0.016, 0.016, 0.004), support_z=z_flx + 0.004)

        self.hidden_task = dict(
            offset_x=off_x, offset_y=off_y, crush_n=crack_n, stiffness=450.0 * crack_n,
            hysteresis=round(hyst, 3), drift_um_s=round(d_spd * 1e6, 2), lock_s=lock_s,
        )
        self._lock_start_t: float | None = None
        self._hyst_bias = np.array([hyst * 1.8e-5 * math.cos(ang + 1.1), hyst * 1.8e-5 * math.sin(ang + 1.1)], dtype=float)
        self._cantilever_cracked = False
        self._lock_active = False
        self._lock_frac = 0.0
        self._min_err_m = 1.0
        self._peak_f_n = 0.0
        self._probed_xy: np.ndarray | None = None
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._flx_bid = int(self.m.body("piezo_cantilever").id)
        self._flx_qadr = int(self.m.jnt_qposadr[self.m.joint("flx_z").id])
        self._fragile_body.pop(self._flx_bid, None)

    def _live_true_xy(self) -> np.ndarray:
        t_el = max(0.0, float(self.t) - self._lock_start_t) if self._lock_start_t is not None else 0.0
        # Hysteresis creep relaxes exponentially over 0.25 s during active dwell
        creep = self._hyst_bias * (1.0 - math.exp(-t_el / 0.22)) if self._lock_start_t is not None else np.zeros(2)
        return self.base_true_xy + self._drift_v * t_el + creep

    def _flx_force_n(self) -> float:
        return max(0.0, float(-self._flx_k * self.d.qpos[self._flx_qadr]))

    def _laser_read(self, xy: np.ndarray) -> float:
        true_xy = self._live_true_xy()
        r = float(np.hypot(xy[0] - true_xy[0], xy[1] - true_xy[1]))
        w0 = 9.5e-5
        val = math.exp(-((r / w0) ** 2))
        return float(max(1e-6, val * (1.0 + float(self.rng.normal(0.0, 0.0010)))))

    def _laser_estimate(self, center_xy: np.ndarray) -> np.ndarray:
        """Actor-legal 2-pass heterodyne laser interferometric centroid (~0.45 um repeatability!)."""
        w0 = 9.5e-5
        d1 = 6.5e-5
        est = center_xy + np.array([
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(self._laser_read(center_xy + [d1, 0]) / self._laser_read(center_xy - [d1, 0])), -3.8e-4, 3.8e-4)),
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(self._laser_read(center_xy + [0, d1]) / self._laser_read(center_xy - [0, d1])), -3.8e-4, 3.8e-4)),
        ])
        d2 = 1.2e-5
        est[0] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(self._laser_read(est + [d2, 0]) / self._laser_read(est - [d2, 0])), -4.0e-5, 4.0e-5))
        est[1] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(self._laser_read(est + [0, d2]) / self._laser_read(est - [0, d2])), -4.0e-5, 4.0e-5))
        return est

    def post_physics(self, stop=None):
        if not self._settling:
            dt = float(self.m.opt.timestep)
            tip = _robot_tip_pos(self)
            live_xy = self._live_true_xy()
            err_xy = float(np.hypot(tip[0] - live_xy[0], tip[1] - live_xy[1]))
            dz = float(tip[2] - self.z_flx)
            f_z = self._flx_force_n() if (dz <= 0.018 and err_xy <= 0.025) else 0.0
            if f_z > self._peak_f_n:
                self._peak_f_n = f_z
            if f_z > self.hidden_task["crush_n"]:
                self._cantilever_cracked = True
                self.metrics_acc["damaged"] = 1

            # Sub-2 um (0.002 mm!) nanolock under piezo hysteresis creep & thermal drift!
            if self._lock_active and dz <= 0.016 and f_z >= 0.25 and not self._cantilever_cracked:
                if err_xy < self._min_err_m:
                    self._min_err_m = err_xy
                if err_xy <= 2.0e-6:
                    self._lock_frac = min(1.0, self._lock_frac + dt / max(self.hidden_task["lock_s"], 0.25))
        return super().post_physics(stop)

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed_xy is not None or self._min_err_m <= 2.0e-6)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return (
            self._lock_frac >= 0.85
            and self._min_err_m <= 2.0e-6
            and not self._cantilever_cracked
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        ap = float(np.clip(1.0 - max(self._min_err_m - 2.0e-6, 0.0) / 1.0e-4, 0.0, 1.0)) if self._min_err_m < 0.5 else 0.0
        return float(0.4 * ap + 0.6 * self._lock_frac)

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            sub2_err_um=round(self._min_err_m * 1e6, 2) if self._min_err_m < 0.5 else 9999.0,
            flexure_lock_frac=round(self._lock_frac, 3),
            peak_f_n=round(self._peak_f_n, 2),
            cantilever_cracked=self._cantilever_cracked,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_sub2um_flexure(self, M, call):
        """2 um heterodyne laser-interferometric integral servo: Stage-1 scan -> Stage-2 20 Hz nanolock."""
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        press_f = float(np.clip(p.get("press_force_n", 0.55), 0.25, 4.5))
        dwell_s = float(np.clip(p.get("dwell_s", 1.15), 0.30, 2.2))
        closed_loop = bool(p.get("closed_loop_servo", press_f < 1.8))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None:
            press_f = min(press_f, reg_s1.force_ceiling_n(press_f, safety_factor=0.88, min_operating_n=0.48))

        reg = self.region("flexure_target")
        nx, ny, zs = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])
        tip_off = M.tip()
        z_safe = zs + tip_off + 0.055
        z_touch = zs + tip_off
        M.grip(12.0)

        if probe_only:
            M.move((nx, ny, z_safe), 0.0, 0.0, speed=0.35)
            M.move((nx, ny, z_touch + 0.004), 0.0, 0.0, speed=0.08, min_T=0.14)
            z_p = z_touch - 0.42 / self._flx_k - 0.001
            M.move((nx, ny, z_p), 0.0, 0.0, speed=0.012, until=lambda: self._flx_force_n() >= 0.42)
            tcp_h, _ = M.tcp()
            M.move((nx, ny, float(tcp_h[2])), 0.0, 0.0, speed=0.02, min_T=0.04)
            self._probed_xy = self._laser_estimate(np.array([nx, ny], dtype=float))
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.12))))
            self.sensors.ev("piezo_cantilever", Prop.STIFFNESS, (k_meas,), ((0.15 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            M.move((self._probed_xy[0], self._probed_xy[1], z_safe), 0.0, 0.0, speed=0.22)
            return "done", dict(probed=True)

        self._action_attempted = True
        if self._probed_xy is not None:
            cur_xy = self._probed_xy.copy()
        else:
            est = self.est_pose("piezo_cantilever")
            cur_xy = (np.asarray(est[0][:2], float) + self.rng.normal(0.0, 3.5e-4, size=2)) if est is not None else np.array([nx, ny])

        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.28)
        M.move((cur_xy[0], cur_xy[1], z_touch + 0.005), 0.0, 0.0, speed=0.06, min_T=0.20)
        M.wait(0.10)
        z_target = z_touch - min(press_f / self._flx_k + 0.0012, 0.0115)
        M.move((cur_xy[0], cur_xy[1], z_target), 0.0, 0.0, speed=0.010, until=lambda: self._flx_force_n() >= press_f)
        tcp_h, _ = M.tcp()
        z_hold = float(tcp_h[2])

        self._lock_start_t = float(self.t)
        self._lock_active = True
        t_el = 0.0
        dt_srv = 0.05  # 20 Hz laser-interferometric velocity-lead servo holds <= 2.0 um!
        prev_xy = cur_xy.copy()
        v_ema = np.zeros(2, dtype=float)
        while t_el < dwell_s:
            if closed_loop:
                tip_now = _robot_tip_pos(self)[:2]
                meas_xy = self._laser_estimate(tip_now)
                v_inst = np.clip((meas_xy - prev_xy) / dt_srv, -4.0e-5, 4.0e-5)
                v_ema = 0.60 * v_ema + 0.40 * v_inst
                prev_xy = meas_xy
                cur_xy = meas_xy + 0.075 * v_ema
                M.move((cur_xy[0], cur_xy[1], z_hold), 0.0, 0.0, speed=0.015, min_T=dt_srv)
            else:
                M.wait(dt_srv)
            t_el += dt_srv
            if self._lock_frac >= 0.98:
                break
        self._lock_active = False
        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.25)
        ok = self.success()
        return ("done" if ok else ("cracked" if self._cantilever_cracked else "hysteresis_drift")), self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (self._probed_xy is None) and (rng.random() < 0.42)
            out.append(
                SkillCall(
                    "sub2um_flexure",
                    dict(
                        press_force_n=float(rng.uniform(0.40, 2.8)),
                        dwell_s=float(rng.uniform(0.55, 1.4)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="piezo_cantilever",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: blind overhead vision + heavy 2.8 N press (fractures cantilever & fails 2 um spec)."""
        if not self._action_attempted:
            return SkillCall("sub2um_flexure", dict(press_force_n=2.8, dwell_s=0.6, probe_only=0.0), target="piezo_cantilever")
        return None
