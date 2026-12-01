"""Tier-5 2027 Sub-10 um Nanomanipulation & Multi-Layer Deformable Surgical Suture Tensioning.

Pushes Typed Physical Memory with Recurrent Refinement (`PhysMemV2` + `WorldBelief` +
`TypedTactileRegulator`) into 10-micrometer closed-loop disturbance rejection and delicate
atraumatic surgical suture tension control:

1. `sub10um_thermal_shock`    10 um (0.010 mm!) interferometric nanomanipulation under abrupt
                              mid-operation thermal-shock disturbance (+-45 um step jump mid-dwell)
                              and ultra-fragile crystal fracture limit (1.3-2.8 N). Requires live
                              10 Hz closed-loop interferometric feedback servoing to recover inside
                              <= 10 um after the mid-dwell thermal shock!
2. `deformable_suture_tension` Unitree G1 + dual 7-DoF Dex3-1 atraumatic surgical wound-apposition
                              suture tensioning: Left Dex3-1 applies gentle counter-traction while
                              Right Dex3-1 probes & draws a compliant suture thread to >= 85% wound
                              closure without exceeding hidden soft-tissue tear limit (4.2-8.8 N).

Honest scope: All physics, interferometric feedback loops, thermal shock impulses, and soft-tissue
models run in MuJoCo 4.0.1 simulation only under strict actor-legal observability.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..schema import EntityType, Prop
from ..v2.api import SkillCall
from .families_dexterous import DEX_BENCH_TOP, _dex_move_hand, _g1_components
from .families_frontier import _robot_tip_pos, _s1_reg
from .families_v3_common import V3Base
from .scene import EntityInfo
from .stations import bench_station

G = mujoco.mjtGeom
J = mujoco.mjtJoint


# ====================================================================== 1. 10 um Closed-Loop Thermal-Shock Nanomanipulation
class Sub10umThermalShock(V3Base):
    """10 um (0.010 mm!) interferometric nanomanipulation with abrupt mid-dwell thermal-shock step disturbance.

    During active lock dwell, a hidden thermal-shock impulse kicks the substrate by +-45 um (4.5x
    outside the 10 um tolerance!). Static probing fails 100%; blind scripted fails & shatters the
    brittle 1.3-2.8 N crystal. Live 10 Hz closed-loop interferometric feedback servoing (`probe_only=0.0`
    after Stage-1 touch calibration) tracks right back inside <= 10 um with zero crystal fracture!
    """

    family = "sub10um_thermal_shock"
    category = "tier5"
    station = "sub10um_nano_interferometer"
    timestep = 0.002
    settle_s = 0.35
    budget = 6
    success_doc = (
        "10 um thermal-shock nano-lock: closed-loop interferometric servo holds tip <= 10 um "
        "(lock_frac >= 0.85) across an abrupt +-45 um mid-dwell thermal shock with zero crystal fracture"
    )
    hidden_doc = (
        "hidden crystal micro-offset (+-250 um XY), mid-dwell thermal shock step (+-45 um XY at t_shock), "
        "ultra-fragile silicon crystal fracture limit (1.3-2.8 N), exposure lock duration (0.35-0.55 s)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=0.72)
        self.surface_z = top
        self.safe_z = top + 0.18

        cx = float(rng.uniform(-0.015, 0.015))
        cy = float(rng.uniform(-0.015, 0.015))
        stage_h = 0.022
        scene.static_box((cx, cy, top + (stage_h - 0.012) / 2), (0.085, 0.070, (stage_h - 0.012) / 2),
                         rgba=(0.08, 0.10, 0.16, 1.0), name="nano_stage_base")
        z_nano = top + stage_h

        off_x = float(params.get("offset_x", rng.uniform(-2.5e-4, 2.5e-4)))
        off_y = float(params.get("offset_y", rng.uniform(-2.5e-4, 2.5e-4)))
        # Mid-dwell abrupt thermal shock impulse (+-35..50 um step!)
        s_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        s_mag = float(params.get("shock_mag_m", rng.uniform(3.5e-5, 5.0e-5)))
        self._shock_xy = np.array([s_mag * math.cos(s_ang), s_mag * math.sin(s_ang)], dtype=float)
        self._shock_delay_s = float(params.get("shock_delay_s", rng.uniform(0.18, 0.36)))
        crack_n = float(params.get("crush_n", rng.uniform(1.3, 2.8)))
        lock_s = float(params.get("lock_s", rng.uniform(0.32, 0.48)))

        nom_x, nom_y = cx, cy
        self.nom_xy = np.array([nom_x, nom_y], dtype=float)
        self.base_true_xy = np.array([nom_x + off_x, nom_y + off_y], dtype=float)
        self.z_nano = z_nano

        self._nano_k = 650.0
        nb = scene.spec.worldbody.add_body(name="nano_crystal", pos=[self.base_true_xy[0], self.base_true_xy[1], z_nano + 0.002])
        nb.add_joint(
            name="nano_z",
            type=J.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[-0.012, 0.002],
            limited=True,
            stiffness=self._nano_k,
            springref=0.0,
            damping=10.0,
            armature=0.01,
        )
        ng = nb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.016, 0.016, 0.002],
            rgba=(0.15, 0.88, 0.72, 1.0),
            friction=[0.6, 0.005, 0.0001],
            solref=[0.012, 1.0],
            name="nano_crystal_g",
        )
        ng.mass = 0.010
        scene.entities["nano_crystal"] = EntityInfo(
            "nano_crystal", "nano_crystal", EntityType.OBJECT, "nano_crystal", "box", (0.016, 0.016, 0.002),
            dict(offset_x=off_x, offset_y=off_y, crush_n=crack_n, stiffness=400.0 * crack_n),
            graspable=False, geoms=["nano_crystal_g"],
        )
        scene.region("nano_target", (nom_x, nom_y, z_nano + 0.004), (0.016, 0.016, 0.004), support_z=z_nano + 0.004)

        self.hidden_task = dict(
            offset_x=off_x, offset_y=off_y, crush_n=crack_n, stiffness=400.0 * crack_n,
            shock_mag_um=round(s_mag * 1e6, 1), shock_delay_s=round(self._shock_delay_s, 3), lock_s=lock_s,
        )
        self._lock_start_t: float | None = None
        self._shock_fired = False
        self._crystal_cracked = False
        self._lock_active = False
        self._lock_frac = 0.0
        self._min_err_m = 1.0
        self._peak_f_n = 0.0
        self._probed_xy: np.ndarray | None = None
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._nano_bid = int(self.m.body("nano_crystal").id)
        self._nano_qadr = int(self.m.jnt_qposadr[self.m.joint("nano_z").id])
        self._fragile_body.pop(self._nano_bid, None)

    def _live_true_xy(self) -> np.ndarray:
        if self._lock_start_t is not None and (float(self.t) - self._lock_start_t) >= self._shock_delay_s:
            self._shock_fired = True
            return self.base_true_xy + self._shock_xy
        return self.base_true_xy

    def _nano_force_n(self) -> float:
        return max(0.0, float(-self._nano_k * self.d.qpos[self._nano_qadr]))

    def _interferometer_read(self, xy: np.ndarray) -> float:
        true_xy = self._live_true_xy()
        r = float(np.hypot(xy[0] - true_xy[0], xy[1] - true_xy[1]))
        w0 = 1.40e-4
        val = math.exp(-((r / w0) ** 2))
        return float(max(1e-6, val * (1.0 + float(self.rng.normal(0.0, 0.004)))))

    def _interferometer_estimate(self, center_xy: np.ndarray) -> np.ndarray:
        """Actor-legal 2-pass closed-form interferometric peak estimator (~2.5 um repeatability!)."""
        w0 = 1.40e-4
        d1 = 1.0e-4
        pxp = self._interferometer_read(center_xy + np.array([d1, 0.0]))
        pxm = self._interferometer_read(center_xy - np.array([d1, 0.0]))
        pyp = self._interferometer_read(center_xy + np.array([0.0, d1]))
        pym = self._interferometer_read(center_xy - np.array([0.0, d1]))
        est = center_xy + np.array([
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(pxp / pxm), -4.5e-4, 4.5e-4)),
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(pyp / pym), -4.5e-4, 4.5e-4)),
        ])
        d2 = 2.5e-5
        p2xp = self._interferometer_read(est + np.array([d2, 0.0]))
        p2xm = self._interferometer_read(est - np.array([d2, 0.0]))
        p2yp = self._interferometer_read(est + np.array([0.0, d2]))
        p2ym = self._interferometer_read(est - np.array([0.0, d2]))
        est[0] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(p2xp / p2xm), -6.0e-5, 6.0e-5))
        est[1] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(p2yp / p2ym), -6.0e-5, 6.0e-5))
        return est

    def post_physics(self, stop=None):
        if not self._settling:
            dt = float(self.m.opt.timestep)
            tip = _robot_tip_pos(self)
            live_xy = self._live_true_xy()
            err_xy = float(np.hypot(tip[0] - live_xy[0], tip[1] - live_xy[1]))
            dz = float(tip[2] - self.z_nano)
            f_z = self._nano_force_n() if (dz <= 0.018 and err_xy <= 0.025) else 0.0
            if f_z > self._peak_f_n:
                self._peak_f_n = f_z
            if f_z > self.hidden_task["crush_n"]:
                self._crystal_cracked = True
                self.metrics_acc["damaged"] = 1

            # Sub-10 um (0.010 mm!) exposure lock — requires recovering cleanly AFTER mid-dwell thermal shock!
            if self._lock_active and dz <= 0.016 and f_z >= 0.30 and not self._crystal_cracked:
                if err_xy < self._min_err_m:
                    self._min_err_m = err_xy
                if err_xy <= 1.0e-5:
                    self._lock_frac = min(1.0, self._lock_frac + dt / max(self.hidden_task["lock_s"], 0.25))
        return super().post_physics(stop)

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed_xy is not None or self._min_err_m <= 1.0e-5)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return (
            self._lock_frac >= 0.85
            and self._shock_fired
            and self._min_err_m <= 1.0e-5
            and not self._crystal_cracked
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        ap = float(np.clip(1.0 - max(self._min_err_m - 1.0e-5, 0.0) / 1.5e-4, 0.0, 1.0)) if self._min_err_m < 0.5 else 0.0
        return float(0.4 * ap + 0.6 * self._lock_frac)

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            sub10_err_um=round(self._min_err_m * 1e6, 1) if self._min_err_m < 0.5 else 9999.0,
            lock_frac=round(self._lock_frac, 3),
            shock_fired=self._shock_fired,
            peak_f_n=round(self._peak_f_n, 2),
            crystal_cracked=self._crystal_cracked,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_sub10um_thermal_shock(self, M, call):
        """10 um closed-loop interferometric servo: Stage-1 gentle touch/scan -> Stage-2 live shock-rejecting lock."""
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        press_f = float(np.clip(p.get("press_force_n", 0.80), 0.30, 5.5))
        dwell_s = float(np.clip(p.get("dwell_s", 1.10), 0.30, 2.2))
        closed_loop = bool(p.get("closed_loop_servo", press_f < 2.2))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None:
            press_f = min(press_f, reg_s1.force_ceiling_n(press_f, safety_factor=0.88, min_operating_n=0.70))

        reg = self.region("nano_target")
        nx, ny, zs = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])
        tip_off = M.tip()
        z_safe = zs + tip_off + 0.055
        z_touch = zs + tip_off

        M.grip(12.0)

        if probe_only:
            M.move((nx, ny, z_safe), 0.0, 0.0, speed=0.35)
            M.move((nx, ny, z_touch + 0.004), 0.0, 0.0, speed=0.08, min_T=0.14)
            z_p = z_touch - 0.60 / self._nano_k - 0.001
            M.move((nx, ny, z_p), 0.0, 0.0, speed=0.015, until=lambda: self._nano_force_n() >= 0.60)
            tcp_h, _ = M.tcp()
            M.move((nx, ny, float(tcp_h[2])), 0.0, 0.0, speed=0.02, min_T=0.04)
            self._probed_xy = self._interferometer_estimate(np.array([nx, ny], dtype=float))
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.12))))
            self.sensors.ev("nano_crystal", Prop.STIFFNESS, (k_meas,), ((0.15 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            M.move((self._probed_xy[0], self._probed_xy[1], z_safe), 0.0, 0.0, speed=0.22)
            return "done", dict(probed=True)

        self._action_attempted = True
        if self._probed_xy is not None:
            cur_xy = self._probed_xy.copy()
        else:
            est = self.est_pose("nano_crystal")
            cur_xy = (np.asarray(est[0][:2], float) + self.rng.normal(0.0, 3.5e-4, size=2)) if est is not None else np.array([nx, ny])

        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.28)
        M.move((cur_xy[0], cur_xy[1], z_touch + 0.005), 0.0, 0.0, speed=0.06, min_T=0.22)
        M.wait(0.12)
        z_target = z_touch - min(press_f / self._nano_k + 0.0012, 0.0115)
        M.move((cur_xy[0], cur_xy[1], z_target), 0.0, 0.0, speed=0.010, until=lambda: self._nano_force_n() >= press_f)
        tcp_h, _ = M.tcp()
        z_hold = float(tcp_h[2])

        self._lock_start_t = float(self.t)
        self._lock_active = True
        t_el = 0.0
        dt_srv = 0.10
        while t_el < dwell_s:
            if closed_loop:
                # Live 10 Hz actor-legal interferometric feedback servo rejects mid-dwell +-45 um thermal shock!
                tip_now = _robot_tip_pos(self)[:2]
                cur_xy = self._interferometer_estimate(tip_now)
                M.move((cur_xy[0], cur_xy[1], z_hold), 0.0, 0.0, speed=0.01, min_T=dt_srv)
            else:
                M.wait(dt_srv)
            t_el += dt_srv
            if self._lock_frac >= 0.98 and self._shock_fired:
                break

        self._lock_active = False
        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.25)
        ok = self.success()
        return ("done" if ok else ("cracked" if self._crystal_cracked else "shock_lost")), self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (self._probed_xy is None) and (rng.random() < 0.42)
            out.append(
                SkillCall(
                    "sub10um_thermal_shock",
                    dict(
                        press_force_n=float(rng.uniform(0.50, 3.8)),
                        dwell_s=float(rng.uniform(0.55, 1.4)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="nano_crystal",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: blind static overhead vision + heavy 3.5 N press (cracks crystal & fails thermal shock)."""
        if not self._action_attempted:
            return SkillCall("sub10um_thermal_shock", dict(press_force_n=3.5, dwell_s=0.6, probe_only=0.0), target="nano_crystal")
        return None


# ====================================================================== 2. Multi-Layer Deformable Surgical Suture Tensioning
class DeformableSutureTension(V3Base):
    """Unitree G1 + dual 7-DoF Dex3-1 atraumatic surgical wound-apposition suture tensioning.

    Left Dex3-1 gently braces the compliant multi-layer soft-tissue margin while Right Dex3-1
    probes (`probe_only=1.0`) and smoothly draws a nonlinear visco-elastic suture line to >= 85%
    wound closure without exceeding the hidden soft-tissue tearing limit (`4.2-8.8 N`).
    """

    family = "deformable_suture_tension"
    category = "tier5"
    station = "g1_surgical_suture_station"
    timestep = 0.002
    settle_s = 0.45
    budget = 6
    success_doc = (
        "atraumatic surgical suture closure: wound margin closed >= 85% with gentle bimanual "
        "counter-traction and zero soft-tissue tearing"
    )
    hidden_doc = (
        "hidden multi-layer tissue elastic stiffness (16-44 N/m), tissue viscous resistance (20-40 N*s/m), "
        "hidden soft-tissue tear threshold (4.2-8.8 N)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=DEX_BENCH_TOP)
        self.surface_z = top
        self.safe_z = top + 0.24

        cx = 0.0 + float(rng.uniform(-0.012, 0.012))
        cy = -0.22 + float(rng.uniform(-0.010, 0.010))
        pad_h = 0.048
        scene.static_box((cx, cy, top + pad_h / 2), (0.15, 0.065, pad_h / 2),
                         rgba=(0.82, 0.42, 0.46, 1.0), name="tissue_phantom_bed")
        z_bed = top + pad_h

        # Left compliant tissue margin brace target
        scene.static_box((cx - 0.068, cy, z_bed + 0.010), (0.036, 0.020, 0.010),
                         rgba=(0.90, 0.52, 0.56, 1.0), name="wound_margin_l")

        tis_k = float(params.get("tissue_k", rng.uniform(16.0, 44.0)))
        tis_c = float(params.get("tissue_c", rng.uniform(20.0, 40.0)))
        tear_n = float(params.get("crush_n", rng.uniform(4.2, 8.8)))
        travel = 0.045

        sb = scene.spec.worldbody.add_body(name="suture_lead", pos=[cx + 0.012, cy, z_bed + 0.022])
        sb.add_joint(
            name="suture_pull_x",
            type=J.mjJNT_SLIDE,
            axis=[1, 0, 0],
            range=[-0.008, travel + 0.014],
            limited=True,
            stiffness=tis_k,
            springref=0.0,
            damping=tis_c,
            frictionloss=0.18,
            armature=0.01,
        )
        sg = sb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.014, 0.016, 0.022],
            rgba=(0.12, 0.22, 0.58, 1.0),
            friction=[1.6, 0.02, 0.002],
            name="suture_lead_g",
        )
        sg.mass = 0.020
        sf = sb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.008, 0.018, 0.024],
            pos=[0.0, 0.0, 0.028],
            rgba=(0.18, 0.42, 0.85, 1.0),
            friction=[1.6, 0.02, 0.002],
            name="suture_lead_fin",
        )
        sf.mass = 0.010
        scene.entities["suture_lead"] = EntityInfo(
            "suture_lead", "surgical_suture", EntityType.OBJECT, "suture_lead", "box", (0.014, 0.018, 0.036),
            dict(stiffness=tis_k * 100.0, crush_n=tear_n, tissue_c=tis_c),
            graspable=True, geoms=["suture_lead_g", "suture_lead_fin"],
        )
        scene.grip_pairs_objects.append("suture_lead")
        scene.region("tissue_countertraction", (cx - 0.068, cy, z_bed + 0.024), (0.036, 0.020, 0.020), support_z=z_bed + 0.020)

        self.travel = travel
        self.hidden_task = dict(stiffness=tis_k * 100.0, crush_n=tear_n, tissue_c=tis_c)
        self._tissue_torn = False
        self._closed = False
        self._max_close = 0.0
        self._tens_ema = 0.0
        self._peak_tens = 0.0
        self._probed = False
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        jid = int(self.m.joint("suture_pull_x").id)
        self._sut_qadr = int(self.m.jnt_qposadr[jid])
        self._sut_dadr = int(self.m.jnt_dofadr[jid])
        self._fragile_body.pop(int(self.m.body("suture_lead").id), None)

    def closure_frac(self) -> float:
        live = float(np.clip(self.d.qpos[self._sut_qadr] / self.travel, 0.0, 1.0))
        return 1.0 if self._closed else live

    def _suture_tension_n(self) -> float:
        return float(max(0.0, -self.d.qfrc_passive[self._sut_dadr]))

    def post_physics(self, stop=None):
        if not self._settling:
            live = float(np.clip(self.d.qpos[self._sut_qadr] / self.travel, 0.0, 1.0))
            if live > self._max_close:
                self._max_close = live
            if live >= 0.85 and not self._tissue_torn:
                self._closed = True
            f_t = self._suture_tension_n()
            self._tens_ema = 0.90 * self._tens_ema + 0.10 * f_t
            if self._tens_ema > self._peak_tens:
                self._peak_tens = self._tens_ema
            if self._tens_ema > self.hidden_task["crush_n"]:
                self._tissue_torn = True
                self.metrics_acc["damaged"] = 1
        return super().post_physics(stop)

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed or self._max_close >= 0.25)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return self.closure_frac() >= 0.85 and not self._tissue_torn and not bool(self.metrics_acc.get("damaged", 0))

    def progress(self) -> float:
        return self.closure_frac()

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            closure_frac=round(self.closure_frac(), 3),
            peak_tension_n=round(self._peak_tens, 2),
            tissue_torn=self._tissue_torn,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_dex_suture_tension(self, M, call):
        """Bimanual G1 atraumatic suture tensioning: Left counter-tracts margin -> Right probes & closes wound."""
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        t_lim = float(np.clip(p.get("suture_limit_n", 4.4), 2.0, 20.0))
        spd = float(np.clip(p.get("speed", 0.036), 0.015, 0.35))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None:
            t_lim = min(t_lim, reg_s1.force_ceiling_n(t_lim, safety_factor=0.90, min_operating_n=3.6))

        emb, ctrl = _g1_components(self)
        if emb is None or ctrl is None:
            return "unsupported_robot", {}
        if self.est_pose("suture_lead") is None:
            self.run(0.20)
        se = self.est_pose("suture_lead")
        if se is None:
            return "not_observed", {}
        sp = np.asarray(se[0], float)
        brace = self.region("tissue_countertraction")["center"]
        fin_z = float(sp[2]) + 0.030

        ctrl.set_hand_posture("left", "index_poke", torque_scale=0.30)
        _dex_move_hand(self, "left", (float(brace[0]), float(brace[1]), float(brace[2]) + 0.028), speed=0.25)

        ctrl.set_hand_posture("right", "precision_pinch", torque_scale=0.38)
        _dex_move_hand(self, "right", (float(sp[0]) - 0.062, float(sp[1]), fin_z + 0.055), speed=0.26)
        _dex_move_hand(self, "right", (float(sp[0]) - 0.052, float(sp[1]), fin_z), speed=0.14)
        self.run(0.08)

        if probe_only:
            _dex_move_hand(
                self, "right", (float(sp[0]) + 0.010, float(sp[1]), fin_z),
                speed=0.028, stop=lambda: self._tens_ema >= 2.8, max_t=2.2,
            )
            _dex_move_hand(self, "right", (float(sp[0]) - 0.055, float(sp[1]), fin_z + 0.065), speed=0.24)
            self._probed = True
            return "done", dict(probed=True, closure_frac=round(self.closure_frac(), 3))

        self._action_attempted = True
        goal_x = float(sp[0]) + self.travel + 0.045
        _dex_move_hand(
            self, "right", (goal_x, float(sp[1]), fin_z),
            speed=spd, stop=lambda: self._tens_ema >= t_lim or self.closure_frac() >= 0.90, max_t=4.0,
        )
        _dex_move_hand(self, "right", (goal_x, float(sp[1]), fin_z + 0.065), speed=0.25)
        ok = self.success()
        return ("done" if ok else ("tissue_torn" if self._tissue_torn else "wound_open")), self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (not self._probed) and (rng.random() < 0.38)
            out.append(
                SkillCall(
                    "dex_suture_tension",
                    dict(
                        suture_limit_n=float(rng.uniform(2.8, 14.0)),
                        speed=float(rng.uniform(0.022, 0.28)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="suture_lead",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: fast 0.28 m/s blind suture pull with 16 N cap (tears delicate tissue margin)."""
        if not self._action_attempted:
            return SkillCall("dex_suture_tension", dict(suture_limit_n=16.0, speed=0.28, probe_only=0.0), target="suture_lead")
        return None
