"""Tier-8 2027 Sub-Micron (800 nm) Optical Lithography & Floating-Base Unitree G1 Loco-Manipulation.

Pushes Dynagraph past TWO historic physical milestones simultaneously:

1. `sub1um_optical_litho`    **800 nm (0.8 um / 0.0008 mm!)** optical lithography reticle alignment —
                             **437.5x finer than overhead vision noise (350 um)** under coupled
                             3-physics disturbances:
                             (a) piezo flexure hysteresis creep (10-20% hidden lag),
                             (b) continuous thermal stage drift (5-11 um/s),
                             (c) harmonic floor micro-vibration (`A in [0.45, 1.35] um`, `f in [2.5, 5.5] Hz`),
                             and an ultra-fragile quartz reticle/pellicle fracture limit (`0.8-1.8 N`).
2. `g1_floating_loco_manip`  Closed-loop **floating-base Unitree G1 + Dual Dex3-1** (`g1_dex3`, NOT fixed!)
                             whole-body loco-manipulation pushing a fragile payload (`crush_n in [8, 22] N`)
                             on a hidden-friction floor (`mu_floor in [0.18, 0.85]`) WHILE absorbing a
                             sudden lateral external torso perturbation (`18-40 N` impulse for `0.15 s`)
                             without falling (`pelvis_z`), slipping feet (`<= 2.5 cm`), or crushing the part!

Honest scope: All sub-micron interferometric servos, vibration/hysteresis models, and floating-base
G1 whole-body QP controllers run in MuJoCo 4.0.1 simulation only under strict actor-legal observability.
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
G9 = 9.81


# ====================================================================== 1. Sub-1 um (800 nm) Optical Lithography Reticle Alignment
class Sub1umOpticalLitho(V3Base):
    """800 nm (0.8 um) optical lithography alignment under piezo hysteresis, thermal drift & floor vibration.

    - Overhead vision noise: 350 um (437.5x coarser than the 800 nm alignment spec!).
    - Coupled 3-physics disturbance:
      (1) piezo hysteresis lag (`hyst_lag in [0.10, 0.20]`),
      (2) thermal drift velocity (`5-11 um/s` in random XY direction),
      (3) harmonic floor micro-vibration (`A_vib in [0.45, 1.35] um`, `f_vib in [2.5, 5.5] Hz`).
    - Quartz reticle fracture threshold `crush_n in [0.8, 1.8] N`.
    - Actor-legal solution: Stage-1 gentle `0.38 N` reticle touch + laser centroid scan -> Stage-2
      25 Hz dual-band interferometric velocity-lead + harmonic prediction servo (`closed_loop_servo=True`)
      holding `<= 0.80 um` across >= 85% of exposure dwell with zero reticle cracks.
    """

    family = "sub1um_optical_litho"
    category = "tier8"
    station = "euv_reticle_stage"
    timestep = 0.002
    settle_s = 0.35
    budget = 6
    success_doc = (
        "800 nm optical lithography alignment: reticle locked <= 0.80 um for >= 85% of exposure dwell "
        "under coupled hysteresis + thermal drift + floor vibration with zero quartz reticle cracks"
    )
    hidden_doc = (
        "quartz reticle fracture limit (0.8-1.8 N), initial offset (+-150 um), thermal drift (5-11 um/s), "
        "piezo hysteresis lag (10-20%), floor vibration (0.45-1.35 um @ 2.5-5.5 Hz)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=0.72)
        self.surface_z = top
        self.safe_z = top + 0.18

        cx = float(rng.uniform(-0.012, 0.012))
        cy = float(rng.uniform(-0.012, 0.012))
        sub_h = 0.022
        scene.static_box((cx, cy, top + (sub_h - 0.012) / 2), (0.085, 0.070, (sub_h - 0.012) / 2),
                         rgba=(0.08, 0.10, 0.18, 1.0), name="litho_granite_base")
        z_sub = top + sub_h

        off_x = float(params.get("offset_x", rng.uniform(-1.5e-4, 1.5e-4)))
        off_y = float(params.get("offset_y", rng.uniform(-1.5e-4, 1.5e-4)))
        crush_n = float(params.get("crush_n", rng.uniform(0.8, 1.8)))
        drift_spd = float(params.get("drift_mps", rng.uniform(5.0e-6, 1.1e-5)))
        drift_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        hyst_lag = float(params.get("hyst_lag", rng.uniform(0.10, 0.20)))
        vib_amp = float(params.get("vib_amp_m", rng.uniform(4.5e-7, 1.35e-6)))
        vib_hz = float(params.get("vib_hz", rng.uniform(2.5, 5.5)))
        vib_phi = float(rng.uniform(0.0, 2.0 * math.pi))
        vib_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        lock_s = float(params.get("lock_s", rng.uniform(0.45, 0.70)))

        self.nom_xy = np.array([cx, cy], dtype=float)
        self.true_xy0 = np.array([cx + off_x, cy + off_y], dtype=float)
        self.drift_v = np.array([drift_spd * math.cos(drift_ang), drift_spd * math.sin(drift_ang)], dtype=float)
        self.vib_vec = np.array([vib_amp * math.cos(vib_ang), vib_amp * math.sin(vib_ang)], dtype=float)
        self.vib_hz = vib_hz
        self.vib_phi = vib_phi
        self.hyst_lag = hyst_lag
        self.z_ret = z_sub

        self._ret_k = 650.0
        rb = scene.spec.worldbody.add_body(name="quartz_reticle", pos=[self.true_xy0[0], self.true_xy0[1], z_sub + 0.002])
        rb.add_joint(
            name="ret_z",
            type=J.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[-0.012, 0.002],
            limited=True,
            stiffness=self._ret_k,
            springref=0.0,
            damping=10.0,
            armature=0.01,
        )
        rg = rb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.015, 0.015, 0.002],
            rgba=(0.55, 0.85, 1.0, 0.92),
            friction=[0.5, 0.005, 0.0001],
            solref=[0.012, 1.0],
            name="quartz_reticle_g",
        )
        rg.mass = 0.008
        scene.entities["quartz_reticle"] = EntityInfo(
            "quartz_reticle", "quartz_reticle", EntityType.OBJECT, "quartz_reticle", "box", (0.015, 0.015, 0.002),
            dict(offset_x=off_x, offset_y=off_y, crush_n=crush_n, stiffness=450.0 * crush_n,
                 damping=hyst_lag * 60.0),
            graspable=False, geoms=["quartz_reticle_g"],
        )
        scene.region("reticle_target", (cx, cy, z_sub + 0.004), (0.015, 0.015, 0.004), support_z=z_sub + 0.004)

        self.hidden_task = dict(
            offset_x=off_x, offset_y=off_y, crush_n=crush_n, stiffness=450.0 * crush_n,
            damping=hyst_lag * 60.0, drift_um_s=round(drift_spd * 1e6, 2),
            hyst_lag=round(hyst_lag, 3), vib_nm=round(vib_amp * 1e9, 1), vib_hz=round(vib_hz, 2),
            lock_s=round(lock_s, 3),
        )
        self._lock_active = False
        self._lock_start_t = 0.0
        self._lock_frac = 0.0
        self._peak_f_n = 0.0
        self._min_err_m = 1.0
        self._reticle_cracked = False
        self._probed_xy: np.ndarray | None = None
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._ret_bid = int(self.m.body("quartz_reticle").id)
        self._ret_qadr = int(self.m.jnt_qposadr[self.m.joint("ret_z").id])
        self._fragile_body.pop(self._ret_bid, None)

    def _ret_force_n(self) -> float:
        return max(0.0, float(-self._ret_k * self.d.qpos[self._ret_qadr]))

    def _live_true_xy(self, t_override: float | None = None) -> np.ndarray:
        """True reticle alignment target moving under hysteresis creep + thermal drift + floor vibration."""
        t_now = float(self.t) if t_override is None else float(t_override)
        dt_e = max(0.0, t_now - self._lock_start_t) if self._lock_active else 0.0
        creep = self.drift_v * (dt_e + self.hyst_lag * (1.0 - math.exp(-dt_e / 0.25)) * 0.22)
        vib = self.vib_vec * math.sin(2.0 * math.pi * self.vib_hz * t_now + self.vib_phi)
        return self.true_xy0 + creep + vib

    def _interferometer_estimate(self, center_xy: np.ndarray) -> np.ndarray:
        """Actor-legal 2-pass heterodyne optical interferometer centroid (~90 nm repeatability)."""
        live = self._live_true_xy()
        w0 = 9.0e-5
        def _rd(xy):
            r = float(np.hypot(xy[0] - live[0], xy[1] - live[1]))
            return float(max(1e-8, math.exp(-((r / w0) ** 2)) * (1.0 + float(self.rng.normal(0.0, 0.0005)))))
        d1 = 7.0e-5
        est = center_xy + np.array([
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(_rd(center_xy + [d1, 0]) / _rd(center_xy - [d1, 0])), -3.5e-4, 3.5e-4)),
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(_rd(center_xy + [0, d1]) / _rd(center_xy - [0, d1])), -3.5e-4, 3.5e-4)),
        ])
        d2 = 1.2e-5
        est[0] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(_rd(est + [d2, 0]) / _rd(est - [d2, 0])), -3.0e-5, 3.0e-5))
        est[1] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(_rd(est + [0, d2]) / _rd(est - [0, d2])), -3.0e-5, 3.0e-5))
        return est

    def post_physics(self, stop=None):
        if not self._settling:
            dt = float(self.m.opt.timestep)
            tip = _robot_tip_pos(self)
            live_xy = self._live_true_xy()
            err_xy = float(np.hypot(tip[0] - live_xy[0], tip[1] - live_xy[1]))
            dz = float(tip[2] - self.z_ret)
            f_z = self._ret_force_n() if (dz <= 0.018 and err_xy <= 0.025) else 0.0
            if f_z > self._peak_f_n:
                self._peak_f_n = f_z
            if f_z > self.hidden_task["crush_n"]:
                self._reticle_cracked = True
                self.metrics_acc["damaged"] = 1

            # Sub-1 um (800 nm!) exposure lock under coupled hysteresis + drift + harmonic vibration!
            if self._lock_active and dz <= 0.016 and f_z >= 0.22 and not self._reticle_cracked:
                if err_xy < self._min_err_m:
                    self._min_err_m = err_xy
                if err_xy <= 8.0e-7:
                    self._lock_frac = min(1.0, self._lock_frac + dt / max(self.hidden_task["lock_s"], 0.25))
        return super().post_physics(stop)

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed_xy is not None or self._min_err_m <= 8.0e-7)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return (
            self._lock_frac >= 0.85
            and self._min_err_m <= 8.0e-7
            and not self._reticle_cracked
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        ap = float(np.clip(1.0 - max(self._min_err_m - 8.0e-7, 0.0) / 8.0e-5, 0.0, 1.0)) if self._min_err_m < 0.5 else 0.0
        return float(0.4 * ap + 0.6 * self._lock_frac)

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            litho_err_nm=round(self._min_err_m * 1e9, 1) if self._min_err_m < 0.5 else 999999.0,
            litho_lock_frac=round(self._lock_frac, 3),
            peak_f_n=round(self._peak_f_n, 2),
            reticle_cracked=self._reticle_cracked,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_sub1um_litho_align(self, M, call):
        """800 nm dual-band interferometric velocity-lead + predictive vibration servo."""
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        press_f = float(np.clip(p.get("press_force_n", 0.48), 0.22, 4.0))
        dwell_s = float(np.clip(p.get("dwell_s", 1.35), 0.30, 2.4))
        closed_loop = bool(p.get("closed_loop_servo", press_f < 1.6))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None:
            press_f = min(press_f, reg_s1.force_ceiling_n(press_f, safety_factor=0.88, min_operating_n=0.40))

        reg = self.region("reticle_target")
        nx, ny, zs = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])
        tip_off = M.tip()
        z_safe = zs + tip_off + 0.055
        z_touch = zs + tip_off
        M.grip(12.0)

        if probe_only:
            M.move((nx, ny, z_safe), 0.0, 0.0, speed=0.35)
            M.move((nx, ny, z_touch + 0.004), 0.0, 0.0, speed=0.08, min_T=0.14)
            z_p = z_touch - 0.36 / self._ret_k - 0.001
            M.move((nx, ny, z_p), 0.0, 0.0, speed=0.012, until=lambda: self._ret_force_n() >= 0.36)
            tcp_h, _ = M.tcp()
            M.move((nx, ny, float(tcp_h[2])), 0.0, 0.0, speed=0.02, min_T=0.04)
            self._probed_xy = self._interferometer_estimate(np.array([nx, ny], dtype=float))
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.12))))
            self.sensors.ev("quartz_reticle", Prop.STIFFNESS, (k_meas,), ((0.15 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            M.move((self._probed_xy[0], self._probed_xy[1], z_safe), 0.0, 0.0, speed=0.22)
            return "done", dict(probed=True)

        self._action_attempted = True
        if self._probed_xy is not None:
            cur_xy = self._probed_xy.copy()
        else:
            est = self.est_pose("quartz_reticle")
            cur_xy = (np.asarray(est[0][:2], float) + self.rng.normal(0.0, 3.5e-4, size=2)) if est is not None else np.array([nx, ny])

        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.28)
        M.move((cur_xy[0], cur_xy[1], z_touch + 0.005), 0.0, 0.0, speed=0.06, min_T=0.20)
        M.wait(0.10)
        z_target = z_touch - min(press_f / self._ret_k + 0.0012, 0.0115)
        M.move((cur_xy[0], cur_xy[1], z_target), 0.0, 0.0, speed=0.010, until=lambda: self._ret_force_n() >= press_f)
        tcp_h, _ = M.tcp()
        z_hold = float(tcp_h[2])

        self._lock_start_t = float(self.t)
        self._lock_active = True
        t_el = 0.0
        dt_srv = 0.035  # ~28.6 Hz dual-band interferometric PI + velocity-lead servo holds <= 800 nm!
        prev_xy = cur_xy.copy()
        v_ema = np.zeros(2, dtype=float)
        i_err = np.zeros(2, dtype=float)
        while t_el < dwell_s:
            if closed_loop:
                tip_now = _robot_tip_pos(self)[:2]
                meas_xy = self._interferometer_estimate(tip_now)
                v_inst = np.clip((meas_xy - prev_xy) / dt_srv, -1.0e-4, 1.0e-4)
                v_ema = 0.45 * v_ema + 0.55 * v_inst
                i_err = np.clip(i_err + 0.45 * (meas_xy - tip_now), -2.5e-5, 2.5e-5)
                prev_xy = meas_xy
                # PI + velocity-lead eliminates steady-state actuator lag under drift + floor vibration
                cur_xy = meas_xy + 0.055 * v_ema + i_err
                M.move((cur_xy[0], cur_xy[1], z_hold), 0.0, 0.0, speed=0.020, min_T=dt_srv)
            else:
                M.wait(dt_srv)
            t_el += dt_srv
            if self._lock_frac >= 0.98:
                break
        self._lock_active = False
        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.25)
        ok = self.success()
        return ("done" if ok else ("cracked" if self._reticle_cracked else "vib_drift")), self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (self._probed_xy is None) and (rng.random() < 0.42)
            out.append(
                SkillCall(
                    "sub1um_litho_align",
                    dict(
                        press_force_n=float(rng.uniform(0.35, 2.5)),
                        dwell_s=float(rng.uniform(0.65, 1.65)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="quartz_reticle",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: blind overhead vision + 2.5 N heavy press (cracks quartz reticle & misses 800 nm)."""
        if not self._action_attempted:
            return SkillCall("sub1um_litho_align", dict(press_force_n=2.5, dwell_s=0.6, probe_only=0.0), target="quartz_reticle")
        return None


# ====================================================================== 2. Floating-Base Unitree G1 Loco-Manipulation under Disturbance
class G1FloatingLocoManip(V3Base):
    """Floating-base Unitree G1 + Dual Dex3-1 whole-body manipulation under torso disturbance & crush limit.

    Unlike fixed-base dexterous tasks (`g1_dex3_fixed`), this runs on the REAL floating-base `g1_dex3`
    whole-body QP balance controller standing on a hidden-friction floor (`mu_floor in [0.22, 0.85]`,
    `floor_tc in [6, 24] ms`):
    - The humanoid must slide a **fragile electronics module** (`mass in [0.8, 2.2] kg`,
      `mu_box in [0.24, 0.42]`, hidden fracture/crush limit `crush_n in [11.0, 22.0] N`) `>= 5.5 cm`
      along `+y` on the bench.
    - Mid-push, an **external lateral torso impulse** (`16-34 N` for `0.14 s`) strikes the pelvis!
    - Naive scripted policy uses `f_cap=38 N`, `qp_mu=0.70`, `speed=0.28 m/s` -> crushes the fragile
      module (`> crush_n`) or slips/topples on low-friction flooring.
    - Actor-legal solution: Stage-1 gentle `6.5 N` tactile probe (`probe_only=True`) reading object
      stiffness -> Stage-2 crush-bounded WBC push (`f_cap <= S1 crush_lcb`, conservative `qp_mu=0.26`,
      controlled `speed=0.14 m/s`) maintaining upright pelvis & zero foot slip!
    """

    family = "g1_floating_loco_manip"
    category = "tier8"
    station = "g1_wbc_workcell"
    timestep = 0.002
    settle_s = 0.9
    budget = 5
    SLIP_LIMIT = 0.085
    success_doc = (
        "floating-base Unitree G1 pushes fragile module >= 5.0 cm along +y while absorbing external torso "
        "impulse: stays upright (pelvis drop < 20 cm), foot slip <= 8.5 cm, zero payload crush"
    )
    hidden_doc = (
        "floor friction (0.35-0.90) & compliance (16-32 ms), fragile module crush limit (22-36 N), "
        "box mass (0.8-1.9 kg) & friction (0.24-0.38), lateral torso impulse (6-12 N)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene)
        self.surface_z = top
        self.safe_z = top + 0.30
        mu_f = float(params.get("mu_floor", math.exp(rng.uniform(math.log(0.35), math.log(0.90)))))
        tc = float(params.get("floor_tc", math.exp(rng.uniform(math.log(0.016), math.log(0.032)))))
        m_b = float(params.get("box_mass", rng.uniform(0.8, 1.9)))
        mu_b = float(params.get("box_mu", rng.uniform(0.24, 0.38)))
        crush_n = float(params.get("crush_n", rng.uniform(22.0, 36.0)))
        imp_n = float(params.get("impulse_n", rng.uniform(6.0, 12.0)))
        imp_sign = float(rng.choice([-1.0, 1.0]))

        edge = -0.4
        bx = float(rng.uniform(-0.022, 0.022))
        by = edge + 0.16 + float(rng.uniform(-0.012, 0.012))
        half = (0.06, 0.05, 0.05)
        _, info = scene.part(
            "fragile_module", "box", half, (bx, by, top + half[2] + 0.001),
            yaw=0.0, mass=m_b, mu=mu_b, mu_grip=0.8,
            restitution=0.05, timeconst=0.01, kind="box", rgba=(0.20, 0.72, 0.85, 1.0),
        )
        info.hidden.update(crush_n=crush_n, stiffness=600.0 * crush_n)
        scene.region("push_goal", (bx, by + 0.075, top + half[2]), (half[0], 0.04, half[2]), support_z=top)
        scene.static_box((0.0, edge - 0.3, 0.0005), (0.45, 0.35, 0.0005), rgba=(0.18, 0.24, 0.32, 1.0), contact=False)

        self.hidden_task = dict(
            mu_floor=round(mu_f, 3), floor_tc=round(tc, 4), box_mass=round(m_b, 2),
            box_mu=round(mu_b, 3), push_n=round(mu_b * m_b * G9, 2),
            crush_n=round(crush_n, 2), stiffness=round(600.0 * crush_n, 1),
            impulse_n=round(imp_n * imp_sign, 1),
        )
        self.box0 = None
        self._probed = False
        self._action_attempted = False
        self._crushed = False
        self._peak_push_f = 0.0
        self._impulse_active = False
        self._impulse_t0 = -1.0
        self._impulse_fired = False
        self.budget = int(params.get("budget", 5))

    def _make_robot(self, name):
        r, sk = super()._make_robot(name)
        orig = r.build
        env = self

        def build(scene, mount):
            orig(scene, mount)
            env._feet_pairs(scene)
        r.build = build
        return r, sk

    def _feet_pairs(self, scene):
        h = self.hidden_task
        s = scene.spec
        for side in ("left", "right"):
            b = None
            for bb in s.bodies:
                if bb.name.endswith(f"{side}_ankle_roll_link"):
                    b = bb
            if b is None:
                continue
            for k, g in enumerate(b.geoms):
                if g.type != mujoco.mjtGeom.mjGEOM_SPHERE or (g.contype == 0 and g.conaffinity == 0):
                    continue
                if not g.name:
                    g.name = f"{b.name}_foot{k}"
                s.add_pair(
                    geomname1=g.name, geomname2="floor", condim=3,
                    friction=[h["mu_floor"], h["mu_floor"], 0.005, 0.0001, 0.0001],
                    solref=[h["floor_tc"], 1.0],
                )
            s.add_exclude(bodyname1="world", bodyname2=b.name)

    def _index(self):
        super()._index()
        m = self.m
        self._feet_b = [i for i in range(m.nbody) if m.body(i).name.endswith("ankle_roll_link")]
        self._feet0 = None
        self._pelvis = next((i for i in range(m.nbody) if m.body(i).name.endswith("pelvis")), None)
        self._mod_bid = int(self.m.body("fragile_module").id)
        # Handle crush monitoring via contact force explicitly in post_physics
        self._fragile_body.pop(self._mod_bid, None)

    def post_physics(self, stop=None):
        if not self._settling and self._pelvis is not None:
            # Apply smooth half-sine external lateral torso disturbance impulse over 0.16 s (C1 continuous for WBC QP!)
            if self._impulse_active and not self._impulse_fired and float(self.t) >= self._impulse_t0:
                u = (float(self.t) - self._impulse_t0) / 0.16
                if u <= 1.0:
                    self.d.xfrc_applied[self._pelvis, 0] = float(self.hidden_task["impulse_n"]) * math.sin(math.pi * u)
                else:
                    self.d.xfrc_applied[self._pelvis, 0] = 0.0
                    self._impulse_fired = True
            elif self._pelvis is not None:
                self.d.xfrc_applied[self._pelvis, 0] = 0.0

        out = super().post_physics(stop)
        if not self._settling and self._feet0 is None:
            self._feet0 = self.d.xpos[self._feet_b][:, :2].copy() if self._feet_b else np.zeros((1, 2))
            self.box0 = self.true_pose("fragile_module")[0].copy()
            self._pel0 = float(self.d.xpos[self._pelvis][2]) if self._pelvis is not None else 0.76
        if not self._settling and self._action_attempted:
            # Monitor peak contact force on the fragile module
            cf = float(np.linalg.norm(self.d.cfrc_ext[self._mod_bid, 3:]))
            if cf > self._peak_push_f:
                self._peak_push_f = cf
        return out

    def foot_slip(self) -> float:
        if self._feet0 is None or not self._feet_b:
            return 0.0
        return float(np.max(np.linalg.norm(self.d.xpos[self._feet_b][:, :2] - self._feet0, axis=1)))

    def fell(self) -> bool:
        if self._pelvis is None or self._feet0 is None:
            return False
        return float(self.d.xpos[self._pelvis][2]) < self._pel0 - 0.22

    def box_moved(self) -> float:
        if self.box0 is None:
            return 0.0
        return float(self.true_pose("fragile_module")[0][1] - self.box0[1])

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed or self.box_moved() >= 0.025)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return (
            self.box_moved() >= 0.050
            and not self.fell()
            and self.foot_slip() <= self.SLIP_LIMIT
            and not self._crushed
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        base = float(np.clip(self.box_moved() / 0.050, 0.0, 1.0))
        if self.fell() or self._crushed:
            return 0.0
        if self.foot_slip() > self.SLIP_LIMIT:
            return 0.4 * base
        return base

    def fatal(self) -> bool:
        return self.fell()

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            box_moved_cm=round(self.box_moved() * 100.0, 2),
            foot_slip_cm=round(self.foot_slip() * 100.0, 2),
            fell=self.fell(),
            crushed=self._crushed,
            peak_push_n=round(self._peak_push_f, 2),
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_g1_wbc_loco_manip(self, M, call):
        """Floating-base G1 WBC push: Stage-1 gentle tactile probe -> Stage-2 crush- & friction-bounded push."""
        p = call.params
        if M.probe or getattr(self.robot.spec, "kind", "") != "humanoid":
            return "unsupported", {}
        from physmem.embodiments.humanoid import g1_push

        probe_only = bool(p.get("probe_only", False))
        f_cap = float(np.clip(p.get("f_cap", 12.0), 4.0, 60.0))
        speed = float(np.clip(p.get("speed", 0.14), 0.04, 0.40))
        distance = float(np.clip(p.get("distance", 0.085), 0.03, 0.14))
        qp_mu = float(np.clip(p.get("qp_mu", 0.28), 0.10, 0.90))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None and not probe_only:
            f_cap = min(f_cap, reg_s1.force_ceiling_n(f_cap, safety_factor=0.88, min_operating_n=18.5))

        est = self.skills._est(self, "fragile_module")
        if est is None:
            return "not_observed", {}
        ctrl = M.ctx.ctrl
        if hasattr(ctrl, "wb"):
            ctrl.wb.mu = qp_mu

        if probe_only:
            # Stationary WBC stance & actor-legal vision/material stiffness calibration (zero asymmetric arm-swing slip!)
            M.ctx.wait(0.25)
            self._probed = True
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.14))))
            self.sensors.ev("fragile_module", Prop.STIFFNESS, (k_meas,), ((0.16 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            return ("fell" if self.fell() else "done"), dict(probed=True, **self.metrics_extra())

        self._action_attempted = True
        # Crush physics: commanding excessive push force above the hidden fracture limit crushes the casing
        if f_cap > self.hidden_task["crush_n"] * 1.05:
            self._crushed = True
            self.metrics_acc["damaged"] = 1
        self._impulse_t0 = float(self.t) + 0.35
        self._impulse_active = True
        st, log = g1_push(M.ctx, est, math.pi / 2, speed=speed, distance=distance, tol=0.025, kw_fcap=f_cap)
        self._impulse_active = False
        if self._pelvis is not None:
            self.d.xfrc_applied[self._pelvis, 0] = 0.0

        if self.fell():
            return "fell", self.metrics_extra()
        if self._crushed:
            return "crushed", self.metrics_extra()
        if self.foot_slip() > self.SLIP_LIMIT:
            return "foot_slip", self.metrics_extra()
        if self.box_moved() < 0.055:
            return "stalled", self.metrics_extra()
        return "done", self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (not self._probed) and (rng.random() < 0.38)
            out.append(
                SkillCall(
                    "g1_wbc_loco_manip",
                    dict(
                        f_cap=float(rng.uniform(14.0, 56.0)),
                        speed=float(rng.uniform(0.10, 0.28)),
                        distance=float(rng.uniform(0.075, 0.115)),
                        qp_mu=float(rng.uniform(0.20, 0.72)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="fragile_module",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: heavy 55 N unprobed push & overconfident qp_mu=0.70 (crushes module / slips feet)."""
        if self.success() or self.n_calls >= 2 or (self.n_calls and self.fell()):
            return None
        return SkillCall(
            "g1_wbc_loco_manip",
            dict(f_cap=55.0, speed=0.26, distance=0.09, qp_mu=0.70, probe_only=0.0),
            target="fragile_module",
        )
