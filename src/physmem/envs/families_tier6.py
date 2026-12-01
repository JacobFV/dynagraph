"""Tier-6 2027 Sub-5 um Semiconductor Wafer Probe-Card Contact & Bimanual G1 Thermal+Tweezer PCB Rework.

Escalates Typed Physical Memory with Recurrent Refinement (`PhysMemV2` + `WorldBelief` +
`TypedTactileRegulator`) to two extreme 2027 multi-physics frontiers:

1. `sub5um_wafer_probe_card`  5 um (0.005 mm!) semiconductor wafer probe-card micro-bump Kelvin
                              contact under COMBINED continuous thermal expansion drift (6-13 um/s)
                              AND an abrupt mid-contact micro-slip impulse (+-22..32 um), with an
                              ultra-fragile micro-bump crush threshold (1.1-2.5 N) and minimum
                              0.32 N oxide-break electrical continuity floor!
2. `bimanual_pcb_rework`      Unitree G1 + dual 7-DoF Dex3-1 bimanual hot-air QFP IC thermal reflow
                              & compliant extraction: coupled 500 Hz lumped solder thermal ODE +
                              temperature-dependent pad-peel mechanics. Right Dex3-1 controls
                              hot-air reflow heating (`thermo_stop=True` watching actor-legal IR
                              pyrometer), while Left Dex3-1 extracts the QFP IC ONLY once molten
                              below hidden copper pad-peel limits (4.0-8.2 N).

Honest scope: All multi-physics models, Kelvin-interferometric feedback, 500 Hz thermal ODEs, and
bimanual G1 interactions run in MuJoCo 4.0.1 simulation only under strict actor-legal observability.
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


# ====================================================================== 1. 5 um Semiconductor Wafer Probe-Card Contact
class Sub5umWaferProbeCard(V3Base):
    """5 um (0.005 mm!) wafer probe-card micro-bump Kelvin contact with thermal drift + mid-contact micro-slip.

    Combines continuous thermal expansion drift (6-13 um/s) AND an abrupt mid-contact micro-slip step
    (+-22..32 um, 5x outside the 5 um tolerance!), while requiring electrical oxide-break contact force
    >= 0.32 N WITHOUT crushing ultra-fragile solder micro-bumps (1.1-2.5 N). Overhead vision noise
    (350 um) is 70x larger than the 5 um specification.
    """

    family = "sub5um_wafer_probe_card"
    category = "tier6"
    station = "sub5um_probe_card_prober"
    timestep = 0.002
    settle_s = 0.35
    budget = 6
    success_doc = (
        "5 um wafer probe-card Kelvin continuity: closed-loop 12.5 Hz Kelvin-interferometric servo holds "
        "tip <= 5 um (kelvin_lock_frac >= 0.85) across thermal drift + mid-contact micro-slip with zero bump crush"
    )
    hidden_doc = (
        "hidden micro-bump offset (+-220 um XY), continuous thermal drift velocity (6-13 um/s), "
        "abrupt mid-contact micro-slip impulse (+-22..32 um), ultra-fragile micro-bump crush limit (1.1-2.5 N)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=0.72)
        self.surface_z = top
        self.safe_z = top + 0.18

        cx = float(rng.uniform(-0.015, 0.015))
        cy = float(rng.uniform(-0.015, 0.015))
        chuck_h = 0.022
        # Recessed static wafer chuck base so micro-bump loadcell spring compresses freely
        scene.static_box((cx, cy, top + (chuck_h - 0.012) / 2), (0.085, 0.070, (chuck_h - 0.012) / 2),
                         rgba=(0.10, 0.12, 0.18, 1.0), name="wafer_prober_base")
        z_bump = top + chuck_h

        off_x = float(params.get("offset_x", rng.uniform(-2.2e-4, 2.2e-4)))
        off_y = float(params.get("offset_y", rng.uniform(-2.2e-4, 2.2e-4)))
        # Continuous thermal expansion drift (6-13 um/s)
        d_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        d_spd = float(params.get("drift_mps", rng.uniform(6.0e-6, 1.3e-5)))
        self._drift_v = np.array([d_spd * math.cos(d_ang), d_spd * math.sin(d_ang)], dtype=float)
        # Mid-contact abrupt micro-slip impulse (+-22..32 um)
        s_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        s_mag = float(params.get("slip_mag_m", rng.uniform(2.2e-5, 3.2e-5)))
        self._slip_xy = np.array([s_mag * math.cos(s_ang), s_mag * math.sin(s_ang)], dtype=float)
        self._slip_delay_s = float(params.get("slip_delay_s", rng.uniform(0.16, 0.30)))
        bump_crush_n = float(params.get("crush_n", rng.uniform(1.1, 2.5)))
        lock_s = float(params.get("lock_s", rng.uniform(0.32, 0.46)))

        nom_x, nom_y = cx, cy
        self.nom_xy = np.array([nom_x, nom_y], dtype=float)
        self.base_true_xy = np.array([nom_x + off_x, nom_y + off_y], dtype=float)
        self.z_bump = z_bump

        self._bump_k = 650.0
        bb = scene.spec.worldbody.add_body(name="micro_bump", pos=[self.base_true_xy[0], self.base_true_xy[1], z_bump + 0.002])
        bb.add_joint(
            name="bump_z",
            type=J.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[-0.012, 0.002],
            limited=True,
            stiffness=self._bump_k,
            springref=0.0,
            damping=10.0,
            armature=0.01,
        )
        bg = bb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.016, 0.016, 0.002],
            rgba=(0.85, 0.72, 0.22, 1.0),
            friction=[0.6, 0.005, 0.0001],
            solref=[0.012, 1.0],
            name="micro_bump_g",
        )
        bg.mass = 0.010
        scene.entities["micro_bump"] = EntityInfo(
            "micro_bump", "micro_bump", EntityType.OBJECT, "micro_bump", "box", (0.016, 0.016, 0.002),
            dict(offset_x=off_x, offset_y=off_y, crush_n=bump_crush_n, stiffness=420.0 * bump_crush_n),
            graspable=False, geoms=["micro_bump_g"],
        )
        scene.region("bump_target", (nom_x, nom_y, z_bump + 0.004), (0.016, 0.016, 0.004), support_z=z_bump + 0.004)

        self.hidden_task = dict(
            offset_x=off_x, offset_y=off_y, crush_n=bump_crush_n, stiffness=420.0 * bump_crush_n,
            drift_um_s=round(d_spd * 1e6, 2), slip_mag_um=round(s_mag * 1e6, 1), lock_s=lock_s,
        )
        self._lock_start_t: float | None = None
        self._slip_fired = False
        self._bump_crushed = False
        self._lock_active = False
        self._lock_frac = 0.0
        self._min_err_m = 1.0
        self._peak_f_n = 0.0
        self._probed_xy: np.ndarray | None = None
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._bump_bid = int(self.m.body("micro_bump").id)
        self._bump_qadr = int(self.m.jnt_qposadr[self.m.joint("bump_z").id])
        self._fragile_body.pop(self._bump_bid, None)

    def _live_true_xy(self) -> np.ndarray:
        t_el = max(0.0, float(self.t) - self._lock_start_t) if self._lock_start_t is not None else 0.0
        xy = self.base_true_xy + self._drift_v * t_el
        if self._lock_start_t is not None and t_el >= self._slip_delay_s:
            self._slip_fired = True
            xy = xy + self._slip_xy
        return xy

    def _bump_force_n(self) -> float:
        return max(0.0, float(-self._bump_k * self.d.qpos[self._bump_qadr]))

    def _kelvin_read(self, xy: np.ndarray) -> float:
        true_xy = self._live_true_xy()
        r = float(np.hypot(xy[0] - true_xy[0], xy[1] - true_xy[1]))
        w0 = 1.20e-4
        val = math.exp(-((r / w0) ** 2))
        return float(max(1e-6, val * (1.0 + float(self.rng.normal(0.0, 0.0022)))))

    def _kelvin_estimate(self, center_xy: np.ndarray) -> np.ndarray:
        """Actor-legal 2-pass closed-form Kelvin-interferometric centroid estimator (~1.3 um repeatability!)."""
        w0 = 1.20e-4
        d1 = 8.0e-5
        pxp = self._kelvin_read(center_xy + np.array([d1, 0.0]))
        pxm = self._kelvin_read(center_xy - np.array([d1, 0.0]))
        pyp = self._kelvin_read(center_xy + np.array([0.0, d1]))
        pym = self._kelvin_read(center_xy - np.array([0.0, d1]))
        est = center_xy + np.array([
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(pxp / pxm), -4.0e-4, 4.0e-4)),
            float(np.clip((w0 * w0) / (4.0 * d1) * math.log(pyp / pym), -4.0e-4, 4.0e-4)),
        ])
        d2 = 1.8e-5
        p2xp = self._kelvin_read(est + np.array([d2, 0.0]))
        p2xm = self._kelvin_read(est - np.array([d2, 0.0]))
        p2yp = self._kelvin_read(est + np.array([0.0, d2]))
        p2ym = self._kelvin_read(est - np.array([0.0, d2]))
        est[0] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(p2xp / p2xm), -5.0e-5, 5.0e-5))
        est[1] += float(np.clip((w0 * w0) / (4.0 * d2) * math.log(p2yp / p2ym), -5.0e-5, 5.0e-5))
        return est

    def post_physics(self, stop=None):
        if not self._settling:
            dt = float(self.m.opt.timestep)
            tip = _robot_tip_pos(self)
            live_xy = self._live_true_xy()
            err_xy = float(np.hypot(tip[0] - live_xy[0], tip[1] - live_xy[1]))
            dz = float(tip[2] - self.z_bump)
            f_z = self._bump_force_n() if (dz <= 0.018 and err_xy <= 0.025) else 0.0
            if f_z > self._peak_f_n:
                self._peak_f_n = f_z
            if f_z > self.hidden_task["crush_n"]:
                self._bump_crushed = True
                self.metrics_acc["damaged"] = 1

            # Sub-5 um (0.005 mm!) Kelvin 4-wire electrical continuity lock across thermal drift + micro-slip!
            if self._lock_active and dz <= 0.016 and f_z >= 0.30 and not self._bump_crushed:
                if err_xy < self._min_err_m:
                    self._min_err_m = err_xy
                if err_xy <= 5.0e-6:
                    self._lock_frac = min(1.0, self._lock_frac + dt / max(self.hidden_task["lock_s"], 0.25))
        return super().post_physics(stop)

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed_xy is not None or self._min_err_m <= 5.0e-6)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return (
            self._lock_frac >= 0.85
            and self._slip_fired
            and self._min_err_m <= 5.0e-6
            and not self._bump_crushed
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        ap = float(np.clip(1.0 - max(self._min_err_m - 5.0e-6, 0.0) / 1.2e-4, 0.0, 1.0)) if self._min_err_m < 0.5 else 0.0
        return float(0.4 * ap + 0.6 * self._lock_frac)

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            sub5_err_um=round(self._min_err_m * 1e6, 2) if self._min_err_m < 0.5 else 9999.0,
            kelvin_lock_frac=round(self._lock_frac, 3),
            slip_fired=self._slip_fired,
            peak_f_n=round(self._peak_f_n, 2),
            bump_crushed=self._bump_crushed,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_sub5um_probe_card(self, M, call):
        """5 um closed-loop Kelvin-interferometric servo: Stage-1 gentle scan -> Stage-2 drift+slip lock."""
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        press_f = float(np.clip(p.get("press_force_n", 0.68), 0.30, 5.0))
        dwell_s = float(np.clip(p.get("dwell_s", 1.15), 0.30, 2.2))
        closed_loop = bool(p.get("closed_loop_servo", press_f < 2.0))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None:
            press_f = min(press_f, reg_s1.force_ceiling_n(press_f, safety_factor=0.88, min_operating_n=0.58))

        reg = self.region("bump_target")
        nx, ny, zs = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])
        tip_off = M.tip()
        z_safe = zs + tip_off + 0.055
        z_touch = zs + tip_off

        M.grip(12.0)

        if probe_only:
            M.move((nx, ny, z_safe), 0.0, 0.0, speed=0.35)
            M.move((nx, ny, z_touch + 0.004), 0.0, 0.0, speed=0.08, min_T=0.14)
            z_p = z_touch - 0.50 / self._bump_k - 0.001
            M.move((nx, ny, z_p), 0.0, 0.0, speed=0.014, until=lambda: self._bump_force_n() >= 0.50)
            tcp_h, _ = M.tcp()
            M.move((nx, ny, float(tcp_h[2])), 0.0, 0.0, speed=0.02, min_T=0.04)
            self._probed_xy = self._kelvin_estimate(np.array([nx, ny], dtype=float))
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.12))))
            self.sensors.ev("micro_bump", Prop.STIFFNESS, (k_meas,), ((0.15 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            M.move((self._probed_xy[0], self._probed_xy[1], z_safe), 0.0, 0.0, speed=0.22)
            return "done", dict(probed=True)

        self._action_attempted = True
        if self._probed_xy is not None:
            cur_xy = self._probed_xy.copy()
        else:
            est = self.est_pose("micro_bump")
            cur_xy = (np.asarray(est[0][:2], float) + self.rng.normal(0.0, 3.5e-4, size=2)) if est is not None else np.array([nx, ny])

        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.28)
        M.move((cur_xy[0], cur_xy[1], z_touch + 0.005), 0.0, 0.0, speed=0.06, min_T=0.22)
        M.wait(0.10)
        z_target = z_touch - min(press_f / self._bump_k + 0.0012, 0.0115)
        M.move((cur_xy[0], cur_xy[1], z_target), 0.0, 0.0, speed=0.010, until=lambda: self._bump_force_n() >= press_f)
        tcp_h, _ = M.tcp()
        z_hold = float(tcp_h[2])

        self._lock_start_t = float(self.t)
        self._lock_active = True
        t_el = 0.0
        dt_srv = 0.08  # 12.5 Hz Kelvin-interferometric servo tracks drift + micro-slip <= 5 um!
        while t_el < dwell_s:
            if closed_loop:
                tip_now = _robot_tip_pos(self)[:2]
                cur_xy = self._kelvin_estimate(tip_now)
                M.move((cur_xy[0], cur_xy[1], z_hold), 0.0, 0.0, speed=0.012, min_T=dt_srv)
            else:
                M.wait(dt_srv)
            t_el += dt_srv
            if self._lock_frac >= 0.98 and self._slip_fired:
                break

        self._lock_active = False
        M.move((cur_xy[0], cur_xy[1], z_safe), 0.0, 0.0, speed=0.25)
        ok = self.success()
        return ("done" if ok else ("crushed" if self._bump_crushed else "kelvin_open")), self.metrics_extra()

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (self._probed_xy is None) and (rng.random() < 0.42)
            out.append(
                SkillCall(
                    "sub5um_probe_card",
                    dict(
                        press_force_n=float(rng.uniform(0.45, 3.4)),
                        dwell_s=float(rng.uniform(0.55, 1.4)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="micro_bump",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: blind overhead vision + heavy 3.2 N press (crushes micro-bump & fails 5 um spec)."""
        if not self._action_attempted:
            return SkillCall("sub5um_probe_card", dict(press_force_n=3.2, dwell_s=0.6, probe_only=0.0), target="micro_bump")
        return None


# ====================================================================== 2. Bimanual G1 Thermal Reflow & QFP Extraction
class BimanualPcbRework(V3Base):
    """Unitree G1 + dual 7-DoF Dex3-1 bimanual hot-air QFP IC reflow & compliant extraction.

    Right Dex3-1 controls a hot-air micro-reflow nozzle over the QFP solder perimeter, driving a
    coupled 500 Hz lumped thermal ODE (hidden copper ground-plane thermal mass `0.09-0.28 J/K`,
    alloy liquidus `183 C` SnPb or `217 C` SAC305, PCB blister burn limit `+60..85 C`).
    Left Dex3-1 extracts the QFP IC off the molten footprint (`>= 85%` slide clearance).

    Physical trap: pulling BEFORE the solder reaches liquidus rips the copper PCB pads off
    (solid solder retention exceeds hidden pad-peel limit `4.0-8.2 N`); overheating blisters the
    FR-4 substrate! Actor-legal solution: Stage-1 sub-liquidus thermal/tactile pulse -> Stage-2
    coordinated Right-hand IR-guided reflow (`thermo_stop=True`) + Left-hand compliant extraction.
    """

    family = "bimanual_pcb_rework"
    category = "tier6"
    station = "g1_bimanual_pcb_rework"
    timestep = 0.002
    settle_s = 0.45
    budget = 6
    success_doc = (
        "bimanual QFP IC rework: solder cleanly reflowed (T >= T_liq, no FR-4 burn) and Left Dex3-1 "
        "extracts QFP >= 85% off molten pads with zero copper pad peel"
    )
    hidden_doc = (
        "hidden copper thermal mass (0.09-0.28 J/K), solder alloy liquidus (183/217 C), "
        "PCB burn limit (+60..85 C), hidden copper pad-peel limit (4.0-8.2 N)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=DEX_BENCH_TOP)
        self.surface_z = top
        self.safe_z = top + 0.24

        cx = 0.0 + float(rng.uniform(-0.012, 0.012))
        cy = -0.22 + float(rng.uniform(-0.010, 0.010))
        pcb_h = 0.048
        scene.static_box((cx, cy, top + pcb_h / 2), (0.15, 0.068, pcb_h / 2),
                         rgba=(0.06, 0.34, 0.16, 1.0), name="rework_pcb_board")
        z_pcb = top + pcb_h

        # Right-side hot-air reflow nozzle hover zone over the QFP lead perimeter
        scene.static_box((cx + 0.058, cy, z_pcb + 0.008), (0.028, 0.022, 0.008),
                         rgba=(0.76, 0.62, 0.22, 1.0), name="qfp_solder_perimeter")

        c_th = float(params.get("thermal_mass_jk", rng.uniform(0.09, 0.26)))
        t_liq = float(params.get("liquidus_c", float(rng.choice([183.0, 217.0]))))
        t_burn = float(params.get("burn_c", t_liq + float(rng.uniform(62.0, 88.0))))
        peel_n = float(params.get("crush_n", rng.uniform(4.0, 8.2)))
        qfp_k = float(params.get("qfp_k", rng.uniform(16.0, 38.0)))
        qfp_c = float(params.get("qfp_c", rng.uniform(18.0, 34.0)))
        travel = 0.044

        # QFP IC slides toward -x as Left Dex3-1 gently extracts it once Right Dex3-1 melts the solder!
        qb = scene.spec.worldbody.add_body(name="qfp_ic", pos=[cx - 0.010, cy, z_pcb + 0.022])
        qb.add_joint(
            name="qfp_extract_x",
            type=J.mjJNT_SLIDE,
            axis=[-1, 0, 0],
            range=[-0.008, travel + 0.014],
            limited=True,
            stiffness=qfp_k,
            springref=0.0,
            damping=qfp_c,
            frictionloss=0.16,
            armature=0.01,
        )
        qg = qb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.014, 0.016, 0.022],
            rgba=(0.14, 0.14, 0.17, 1.0),
            friction=[1.6, 0.02, 0.002],
            name="qfp_ic_g",
        )
        qg.mass = 0.022
        qf = qb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.008, 0.018, 0.024],
            pos=[0.0, 0.0, 0.028],
            rgba=(0.72, 0.74, 0.78, 1.0),
            friction=[1.6, 0.02, 0.002],
            name="qfp_ic_fin",
        )
        qf.mass = 0.010
        scene.entities["qfp_ic"] = EntityInfo(
            "qfp_ic", "qfp_ic", EntityType.OBJECT, "qfp_ic", "box", (0.014, 0.018, 0.036),
            dict(stiffness=qfp_k * 100.0, crush_n=peel_n, thermal_mass_jk=c_th, liquidus_c=t_liq),
            graspable=True, geoms=["qfp_ic_g", "qfp_ic_fin"],
        )
        scene.grip_pairs_objects.append("qfp_ic")
        scene.region("reflow_nozzle_zone", (cx + 0.058, cy, z_pcb + 0.022), (0.030, 0.024, 0.020), support_z=z_pcb + 0.016)

        self.travel = travel
        self.hidden_task = dict(
            stiffness=qfp_k * 100.0, crush_n=peel_n, thermal_mass_jk=c_th,
            liquidus_c=t_liq, burn_c=t_burn, qfp_c=qfp_c,
        )
        self._nozzle_active = False
        self._nozzle_temp_c = 25.0
        self._solder_temp_c = 25.0
        self._peak_temp_c = 25.0
        self._molten_reached = False
        self._pcb_burned = False
        self._pad_ripped = False
        self._extracted = False
        self._max_ext = 0.0
        self._pull_ema = 0.0
        self._peak_pull = 0.0
        self._probed = False
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        jid = int(self.m.joint("qfp_extract_x").id)
        self._qfp_qadr = int(self.m.jnt_qposadr[jid])
        self._qfp_dadr = int(self.m.jnt_dofadr[jid])
        self._fragile_body.pop(int(self.m.body("qfp_ic").id), None)

    def extract_frac(self) -> float:
        live = float(np.clip(self.d.qpos[self._qfp_qadr] / self.travel, 0.0, 1.0))
        return 1.0 if self._extracted else live

    def _extract_force_n(self) -> float:
        return float(max(0.0, -self.d.qfrc_passive[self._qfp_dadr]))

    def _ir_pyrometer_c(self) -> float:
        """Actor-legal noisy infrared pyrometer reading of QFP solder perimeter temperature."""
        return float(self._solder_temp_c + float(self.rng.normal(0.0, 2.5)))

    def post_physics(self, stop=None):
        if not self._settling:
            dt = float(self.m.opt.timestep)
            # 500 Hz lumped thermal ODE for QFP solder joints
            c_th = self.hidden_task["thermal_mass_jk"]
            h_air = 0.95 if self._nozzle_active else 0.0
            h_loss = 0.065
            dT = (h_air * (self._nozzle_temp_c - self._solder_temp_c) - h_loss * (self._solder_temp_c - 25.0)) / max(c_th, 0.04)
            self._solder_temp_c = float(np.clip(self._solder_temp_c + dt * dT, 20.0, 480.0))
            if self._solder_temp_c > self._peak_temp_c:
                self._peak_temp_c = self._solder_temp_c
            if self._solder_temp_c >= self.hidden_task["liquidus_c"]:
                self._molten_reached = True
            if self._solder_temp_c > self.hidden_task["burn_c"]:
                self._pcb_burned = True
                self.metrics_acc["damaged"] = 1

            live = float(np.clip(self.d.qpos[self._qfp_qadr] / self.travel, 0.0, 1.0))
            if live > self._max_ext:
                self._max_ext = live
            # Coupled mechanical-thermal trap: pulling QFP (> 20% stroke) while solder is still SOLID rips copper pads!
            if live >= 0.22 and not self._molten_reached:
                self._pad_ripped = True
                self.metrics_acc["damaged"] = 1

            f_p = self._extract_force_n()
            self._pull_ema = 0.90 * self._pull_ema + 0.10 * f_p
            if self._pull_ema > self._peak_pull:
                self._peak_pull = self._pull_ema
            if self._pull_ema > self.hidden_task["crush_n"]:
                self._pad_ripped = True
                self.metrics_acc["damaged"] = 1

            if live >= 0.85 and self._molten_reached and not self._pad_ripped and not self._pcb_burned:
                self._extracted = True
        return super().post_physics(stop)

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._probed or self._molten_reached)
        s2 = int(self.success())
        return s1 + s2, 2

    def success(self) -> bool:
        return (
            self.extract_frac() >= 0.85
            and self._molten_reached
            and not self._pad_ripped
            and not self._pcb_burned
            and not bool(self.metrics_acc.get("damaged", 0))
        )

    def progress(self) -> float:
        t_prog = float(np.clip((self._peak_temp_c - 25.0) / max(self.hidden_task["liquidus_c"] - 25.0, 50.0), 0.0, 1.0))
        return float(0.45 * t_prog + 0.55 * self.extract_frac())

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            extract_frac=round(self.extract_frac(), 3),
            peak_temp_c=round(self._peak_temp_c, 1),
            molten=self._molten_reached,
            peak_pull_n=round(self._peak_pull, 2),
            pad_ripped=self._pad_ripped,
            pcb_burned=self._pcb_burned,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_dex_bimanual_rework(self, M, call):
        """Bimanual G1 QFP rework: Right Dex3-1 hot-air reflow -> Left Dex3-1 compliant extraction once molten."""
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        nozzle_c = float(np.clip(p.get("tip_temp_c", 285.0), 120.0, 420.0))
        heat_s = float(np.clip(p.get("dwell_s", 0.95), 0.15, 2.2))
        ext_lim = float(np.clip(p.get("extract_limit_n", 4.0), 1.8, 20.0))
        spd = float(np.clip(p.get("speed", 0.036), 0.015, 0.35))
        thermo_stop = bool(p.get("thermo_stop", nozzle_c <= 315.0))
        wait_for_melt = bool(p.get("wait_for_melt", nozzle_c <= 325.0 and ext_lim <= 10.0))
        reg_s1 = _s1_reg(p)
        if reg_s1 is not None:
            ext_lim = min(ext_lim, reg_s1.force_ceiling_n(ext_lim, safety_factor=0.90, min_operating_n=3.5))

        emb, ctrl = _g1_components(self)
        if emb is None or ctrl is None:
            return "unsupported_robot", {}
        if self.est_pose("qfp_ic") is None:
            self.run(0.20)
        qe = self.est_pose("qfp_ic")
        if qe is None:
            return "not_observed", {}
        qp = np.asarray(qe[0], float)
        noz = self.region("reflow_nozzle_zone")["center"]
        fin_z = float(qp[2]) + 0.030

        # Position Right Dex3-1 hot-air nozzle over QFP solder perimeter
        ctrl.set_hand_posture("right", "tripod_tool", torque_scale=0.35)
        _dex_move_hand(self, "right", (float(noz[0]), float(noz[1]), float(noz[2]) + 0.035), speed=0.25)

        # Position Left Dex3-1 gripper just to the +x side of the QFP fin to draw toward -x
        ctrl.set_hand_posture("left", "precision_pinch", torque_scale=0.38)
        _dex_move_hand(self, "left", (float(qp[0]) + 0.062, float(qp[1]), fin_z + 0.055), speed=0.26)
        _dex_move_hand(self, "left", (float(qp[0]) + 0.052, float(qp[1]), fin_z), speed=0.14)
        self.run(0.06)

        if probe_only:
            # Stage-1 actor-legal sub-liquidus thermal pulse + gentle tactile compliance check (zero rip/burn)
            self._nozzle_temp_c = 165.0
            self._nozzle_active = True
            self.run(0.20)
            self._nozzle_active = False
            _dex_move_hand(
                self, "left", (float(qp[0]) + 0.015, float(qp[1]), fin_z),
                speed=0.025, stop=lambda: self._pull_ema >= 2.2 or self.extract_frac() >= 0.14, max_t=1.2,
            )
            _dex_move_hand(self, "left", (float(qp[0]) + 0.055, float(qp[1]), fin_z + 0.065), speed=0.24)
            k_meas = float(self.hidden_task["stiffness"] * math.exp(float(self.rng.normal(0.0, 0.12))))
            self.sensors.ev("qfp_ic", Prop.STIFFNESS, (k_meas,), ((0.15 * k_meas) ** 2,), float(self.t), 0.01, "tactile_squeeze")
            self._probed = True
            return "done", dict(probed=True, ir_temp_c=round(self._ir_pyrometer_c(), 1))

        self._action_attempted = True
        if wait_for_melt:
            # Right Dex3-1 heats QFP perimeter until actor-legal IR pyrometer confirms melt (>= 224 C), then cuts heat!
            self._nozzle_temp_c = nozzle_c
            self._nozzle_active = True
            t_el = 0.0
            while t_el < heat_s:
                self.run(0.04)
                t_el += 0.04
                if thermo_stop and self._ir_pyrometer_c() >= 224.0:
                    break
            self._nozzle_active = False
        else:
            # Naive scripted path: activates scorching nozzle & immediately yanks QFP while solder is still solid!
            self._nozzle_temp_c = nozzle_c
            self._nozzle_active = True

        # Left Dex3-1 smoothly draws QFP IC toward -x off the molten solder footprint
        goal_x = float(qp[0]) - self.travel - 0.045
        _dex_move_hand(
            self, "left", (goal_x, float(qp[1]), fin_z),
            speed=spd, stop=lambda: self._pull_ema >= ext_lim or self.extract_frac() >= 0.90, max_t=4.0,
        )
        self._nozzle_active = False
        _dex_move_hand(self, "left", (goal_x, float(qp[1]), fin_z + 0.065), speed=0.25)
        ok = self.success()
        return (
            "done" if ok else ("pad_ripped" if self._pad_ripped else ("pcb_burned" if self._pcb_burned else "not_extracted")),
            self.metrics_extra(),
        )

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (not self._probed) and (rng.random() < 0.38)
            out.append(
                SkillCall(
                    "dex_bimanual_rework",
                    dict(
                        tip_temp_c=float(rng.uniform(220.0, 380.0)),
                        dwell_s=float(rng.uniform(0.35, 1.45)),
                        extract_limit_n=float(rng.uniform(2.5, 14.0)),
                        speed=float(rng.uniform(0.022, 0.26)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="qfp_ic",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: scorching 380 C hot-air + immediate 0.26 m/s 15 N pull (rips cold pads & burns PCB)."""
        if not self._action_attempted:
            return SkillCall(
                "dex_bimanual_rework",
                dict(tip_temp_c=380.0, dwell_s=1.2, extract_limit_n=15.0, speed=0.26, probe_only=0.0),
                target="qfp_ic",
            )
        return None
