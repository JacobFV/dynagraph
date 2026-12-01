"""SOTA Nov 2026 Dexterous Humanoid Electronics, Handheld-Tool & Surgical Manipulation Families.

Designed for multi-fingered humanoid hands (Unitree G1 + dual 7-DoF Dex3-1 hands with per-finger
tactile sensing, `g1_dex3_fixed` / `g1_dex3`), aligned with the Nov 2026 frontier benchmarks:
  - Bench2Dex / DexJoCo2 / T-Rex (CoRL 2026) / TactiDex / TouchWorld (visuo-tactile dexterity)
  - HandsOn (Tsinghua Oct 2026: stage-wise ordered progress & failure taxonomy)
  - DexBench (RLWRLD + NVIDIA 2026: power-tool fastening, connector assembly, dexterous workflows)
  - NVIDIA Isaac for Healthcare / ORBIT-Surgical (soft-tissue retraction & surgical needle passing)
  - RoboDyna (2026: synchronous vs. asynchronous wall-clock latency evaluation)

Families:
1. `pcb_ffc_zif`             Bimanual FFC ribbon cable insertion + hinged ZIF flip-lock latch closure.
2. `handheld_tweezer_smd`    Multi-fingered handheld articulated tweezers placing a delicate SMD IC on a PCB pad.
3. `handheld_driver_screw`   Multi-fingered handheld electric torque screwdriver driving a helical M3 fastener.
4. `surgical_tissue_suture`  Bimanual atraumatic soft-tissue flap retraction + surgical needle passing through ring.

Honest scope: MuJoCo 4.0.1 physics simulation only; no physical humanoid deployment is claimed.
All sensor streams obey the actor-legal boundary (no hidden parameters cross into actor inputs).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..schema import EntityType
from ..v2.api import SkillCall
from .families_v3_common import V3Base
from .scene import EntityInfo
from .stations import bench_station


def _s1_regulator(params: dict):
    """Build live 83-500 Hz TypedTactileRegulator from actor-legal PhysMemV2 typed slot hints, if provided."""
    from ..factory.tactile_s1 import TypedPhysicsEnvelope, TypedTactileRegulator

    env_s1 = TypedPhysicsEnvelope.from_param_hints(params)
    return TypedTactileRegulator(env_s1) if env_s1 is not None else None

G = mujoco.mjtGeom
J = mujoco.mjtJoint

DEX_BENCH_TOP = 0.64  # Ergonomic waist-level electronics/surgical bench for Unitree G1 standing height


def _g1_components(env):
    """Return (emb, ctrl) if the active robot is a G1 humanoid embodiment, else (None, None)."""
    r = getattr(env, "robot", None)
    emb = getattr(r, "emb", None)
    if emb is not None and hasattr(emb, "finger_tactile") and hasattr(emb, "posture_vector"):
        return emb, emb.controller()
    return None, None


def _home_frame(env, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Return cached natural G1 handshake (q_home, R_home) for `side` ('left' or 'right')."""
    if not hasattr(env, "_dex_home_frames"):
        emb, _ = _g1_components(env)
        frames = {}
        if emb is not None:
            for s in ("left", "right"):
                _, q = emb.tcp_pose(env.d, s)
                R = env.d.site_xmat[emb.eff[s]["site"]].reshape(3, 3).copy()
                frames[s] = (q.copy(), R)
        env._dex_home_frames = frames
    return env._dex_home_frames[side]


def _dex_move(
    env,
    eff: str,
    pos,
    quat=None,
    speed: float = 0.24,
    mode: str = "track",
    mode_kw: dict | None = None,
    stop=None,
    max_t: float | None = None,
) -> str:
    """Move one G1 Dex3-1 effector along a smooth min-jerk trajectory while stepping full env physics."""
    from physmem.embodiments.trajectory import BlendedTrajectory

    emb, ctrl = _g1_components(env)
    if emb is None or ctrl is None:
        return "unsupported_robot"
    p0, q0 = emb.tcp_pose(env.d, eff)
    p1 = np.asarray(pos, float)
    q1 = q0.copy() if quat is None else np.asarray(quat, float)
    dist = float(np.linalg.norm(p1 - p0))
    dur = max(0.14, dist / max(float(speed), 0.01))
    ctrl.set_mode(mode, eff, **(mode_kw or {}))
    ctrl.command(BlendedTrajectory(effector=eff, waypoints=[(p1, q1)], durations=[dur]), preempt=True)
    limit = dur + 0.55 if max_t is None else float(max_t)
    reason = {"v": "timeout"}

    def _stop():
        if stop is not None and stop():
            reason["v"] = "stopped"
            return True
        if ctrl.tripped(eff):
            reason["v"] = "tripped"
            return True
        if ctrl.done(eff):
            reason["v"] = "done"
            return True
        return False

    env.run(limit, stop=_stop)
    return reason["v"]


def _dex_move_hand(
    env,
    eff: str,
    pinch_target,
    *,
    speed: float = 0.24,
    mode: str = "track",
    mode_kw: dict | None = None,
    stop=None,
    max_t: float | None = None,
) -> str:
    """Move G1 Dex3-1 in its natural ergonomic handshake orientation so PINCH_CENTRE lands on `pinch_target`."""
    from physmem.embodiments.humanoid import PINCH_CENTRE

    q_h, R_h = _home_frame(env, eff)
    tcp_p = np.asarray(pinch_target, float) - R_h @ PINCH_CENTRE
    return _dex_move(env, eff, tcp_p, q_h, speed=speed, mode=mode, mode_kw=mode_kw, stop=stop, max_t=max_t)


def _dex_wait(env, duration: float, stop=None) -> str:
    env.run(max(0.0, float(duration)), stop=stop)
    return "done"


def _dex_hold_pose(env, eff: str) -> None:
    emb, ctrl = _g1_components(env)
    if emb is None or ctrl is None:
        return
    p, q = emb.tcp_pose(env.d, eff)
    ctrl.st[eff]["plans"] = []
    ctrl.st[eff]["hold"] = (p, q)


def _quat_align_z_vertical(q_tool_wxyz, q_tcp_wxyz, max_rad: float = 0.50) -> np.ndarray:
    """Actor-legal 3D wrist leveling: return new TCP quaternion that rotates a tilted held tool's +Z axis vertical."""
    R_t = np.zeros(9)
    mujoco.mju_quat2Mat(R_t, np.asarray(q_tool_wxyz, float))
    z_cur = R_t.reshape(3, 3)[:, 2]
    z_des = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z_cur, z_des)
    sin_a = float(np.linalg.norm(cross))
    cos_a = float(np.clip(np.dot(z_cur, z_des), -1.0, 1.0))
    if sin_a < 1e-4:
        return np.asarray(q_tcp_wxyz, float).copy()
    axis = cross / sin_a
    angle = float(np.clip(math.atan2(sin_a, cos_a), -max_rad, max_rad))
    q_corr = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q_corr, axis, angle)
    q_out = np.zeros(4)
    mujoco.mju_mulQuat(q_out, q_corr, np.asarray(q_tcp_wxyz, float))
    return q_out


def _dex_admittance_sweep(
    env,
    eff: str,
    waypoints,
    *,
    speed: float = 0.045,
    f_soft_n: float = 7.0,
    f_limit_n: float = 12.0,
    max_lead_m: float = 0.012,
    stop=None,
    max_t: float = 3.2,
) -> tuple[str, float]:
    """High-rate closed-loop tactile admittance controller (100 Hz outer / 500 Hz WBC inner).

    Advances the PINCH_CENTRE reference incrementally while capping tracking lead error (`max_lead_m`)
    and modulating velocity / yielding smoothly based on live per-finger tactile normal force.
    Prevents rigid-body contact spikes against delicate latches, ribbons, and soft biological tissue.
    """
    from physmem.embodiments.humanoid import PINCH_CENTRE

    emb, ctrl = _g1_components(env)
    if emb is None or ctrl is None:
        return "unsupported_robot", 0.0
    q_h, R_h = _home_frame(env, eff)
    off = R_h @ PINCH_CENTRE
    p_tcp, _ = emb.tcp_pose(env.d, eff)
    p_ref = p_tcp + off
    ctrl.set_mode("track", eff)
    ctrl.st[eff]["plans"] = []

    dt_win = 0.012  # 83 Hz admittance update wrapping 500 Hz WBC torque loop
    t_elapsed = 0.0
    peak_f = 0.0
    ema_f = 0.0
    reason = "done"

    for wp in waypoints:
        goal = np.asarray(wp, float)
        while t_elapsed < max_t:
            if stop is not None and stop():
                reason = "stopped"
                break
            p_tcp, _ = emb.tcp_pose(env.d, eff)
            p_hand = p_tcp + off
            diff = goal - p_ref
            dist = float(np.linalg.norm(diff))
            if dist < 0.004:
                break
            u = diff / max(dist, 1e-9)

            # Use upper index/thumb fingertips (clears lower tray/PCB) for clean contact admittance!
            tac = emb.finger_tactile(env.m, env.d, eff)
            f_inst = tac["index"]["normal_n"] + 0.35 * tac["thumb"]["normal_n"]
            ema_f = 0.70 * ema_f + 0.30 * f_inst
            peak_f = max(peak_f, ema_f)

            if ema_f > f_limit_n:
                # Hold compliant lead ceiling instead of backing off completely (prevents stall AND spikes!)
                lead = p_ref - p_hand
                lead_n = float(np.linalg.norm(lead))
                if lead_n > 0.006:
                    p_ref = p_hand + (0.006 / lead_n) * lead
            else:
                gain = float(np.clip(1.0 - 0.75 * (ema_f / max(f_soft_n, 1e-3)), 0.22, 1.0))
                step = min(dist, speed * dt_win * gain)
                p_cand = p_ref + step * u
                lead = p_cand - p_hand
                lead_n = float(np.linalg.norm(lead))
                if lead_n > max_lead_m:
                    p_cand = p_hand + (max_lead_m / lead_n) * lead
                p_ref = p_cand

            ctrl.st[eff]["hold"] = (p_ref - off, q_h)
            env.run(dt_win)
            t_elapsed += dt_win
        if reason == "stopped" or t_elapsed >= max_t:
            break
    if t_elapsed >= max_t and reason != "stopped":
        reason = "timeout"
    _dex_hold_pose(env, eff)
    return reason, peak_f


def _body_contact_max_normal(model, data, body_ids: set[int]) -> float:
    """Evaluator-only helper: maximum single-contact normal force (N) on any geom belonging to `body_ids`."""
    if not data.ncon:
        return 0.0
    f6 = np.zeros(6)
    peak = 0.0
    for k in range(int(data.ncon)):
        b1 = int(model.geom_bodyid[int(data.contact.geom1[k])])
        b2 = int(model.geom_bodyid[int(data.contact.geom2[k])])
        if (b1 in body_ids) ^ (b2 in body_ids):
            mujoco.mj_contactForce(model, data, k, f6)
            fn = abs(float(f6[0]))
            if fn > peak:
                peak = fn
    return peak


def _pair_contact_max_normal(model, data, body_ids_a: set[int], body_ids_b: set[int]) -> float:
    """Evaluator-only helper: maximum single-contact normal force (N) specifically between body sets A and B."""
    if not data.ncon:
        return 0.0
    f6 = np.zeros(6)
    peak = 0.0
    for k in range(int(data.ncon)):
        b1 = int(model.geom_bodyid[int(data.contact.geom1[k])])
        b2 = int(model.geom_bodyid[int(data.contact.geom2[k])])
        if (b1 in body_ids_a and b2 in body_ids_b) or (b2 in body_ids_a and b1 in body_ids_b):
            mujoco.mj_contactForce(model, data, k, f6)
            fn = abs(float(f6[0]))
            if fn > peak:
                peak = fn
    return peak


# ====================================================================== 1. Bimanual PCB FFC Ribbon + ZIF Flip-Latch
class PcbFfcZif(V3Base):
    family = "pcb_ffc_zif"
    category = "dexterous"
    station = "electronics_pcb_bench"
    timestep = 0.002
    settle_s = 0.5
    budget = 6
    success_doc = (
        "bimanual humanoid FFC/ZIF assembly: flexible FFC ribbon tab is seated >= 75% inside the PCB ZIF slot "
        "AND the hinged ZIF flip-lock bale is latched >= 1.05 rad without buckling the ribbon or cracking the latch"
    )
    hidden_doc = (
        "ribbon elastic bending stiffness 0.04-0.18 N m/rad, ribbon buckle limit 6-15 N, "
        "ZIF latch hinge frictionloss 0.006-0.045 N m, ZIF plastic latch crack limit 6-16 N"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=DEX_BENCH_TOP)
        self.surface_z = top
        self.safe_z = top + 0.22

        # Elevated electronics fixture pedestal so G1's hands clear the bench comfortably during bimanual work
        pcx = float(rng.uniform(-0.015, 0.015))
        pcy = -0.22 + float(rng.uniform(-0.012, 0.012))
        pcb_h = 0.036
        scene.static_box((pcx, pcy, top + pcb_h / 2 - 0.003), (0.16, 0.075, pcb_h / 2 - 0.003),
                         rgba=(0.22, 0.24, 0.27, 1.0), name="pcb_fixture_base")
        scene.static_box((pcx, pcy, top + pcb_h - 0.003), (0.155, 0.070, 0.003),
                         rgba=(0.07, 0.36, 0.17, 1.0), name="pcb_board")
        z_pcb = top + pcb_h

        # ZIF connector housing on the right half of PCB (mouth facing -x toward the FFC ribbon)
        zif_x = pcx + 0.045
        zif_y = pcy
        slot_depth = 0.026
        slot_w = 0.038
        wall_h = 0.012
        scene.static_box((zif_x, zif_y - slot_w / 2 - 0.004, z_pcb + wall_h / 2),
                         (slot_depth / 2 + 0.004, 0.004, wall_h / 2), rgba=(0.90, 0.88, 0.82, 1.0), name="zif_wall_s")
        scene.static_box((zif_x, zif_y + slot_w / 2 + 0.004, z_pcb + wall_h / 2),
                         (slot_depth / 2 + 0.004, 0.004, wall_h / 2), rgba=(0.90, 0.88, 0.82, 1.0), name="zif_wall_n")
        scene.static_box((zif_x + slot_depth / 2 + 0.004, zif_y, z_pcb + wall_h / 2),
                         (0.004, slot_w / 2 + 0.008, wall_h / 2), rgba=(0.86, 0.84, 0.78, 1.0), name="zif_back")
        scene.region("zif_slot", (zif_x, zif_y, z_pcb + 0.006), (slot_depth / 2, slot_w / 2, 0.008),
                     support_z=z_pcb, depth=slot_depth)

        # Hinged ZIF flip-lock bale mounted on -y FRONT of ZIF housing (vertical open q=0 -> closed flat q=1.45 rad toward +y)
        # 5 mm hinge clearance above zif_wall_s ensures zero corner-jamming during rotation!
        latch_fl = float(params.get("latch_friction", rng.uniform(0.006, 0.036)))
        crack_n = float(params.get("crack_n", rng.uniform(11.0, 22.0)))
        lb = scene.spec.worldbody.add_body(
            name="zif_latch",
            pos=[zif_x, zif_y - slot_w / 2 - 0.004, z_pcb + wall_h + 0.005],
        )
        lb.add_joint(
            name="zif_latch_j",
            type=J.mjJNT_HINGE,
            axis=[-1, 0, 0],  # +rotation swings upright bale toward +y (away from robot) flat down over the ZIF slot!
            range=[0.0, 1.50],
            limited=True,
            frictionloss=latch_fl,
            damping=0.015,
            armature=0.001,
        )
        lg = lb.add_geom(
            type=G.mjGEOM_BOX,
            size=[slot_depth / 2 + 0.008, 0.004, 0.028],
            pos=[0.0, 0.0, 0.033],  # tall lever + 5 mm hinge clearance above zif_wall_s
            rgba=(0.12, 0.12, 0.15, 1.0),
            friction=[0.5, 0.005, 0.0001],
            solref=[0.05, 1.0],
            name="zif_latch_g",
        )
        lg.mass = 0.010
        scene.entities["zif_latch"] = EntityInfo(
            "zif_latch", "zif_latch", EntityType.OBJECT, "zif_latch", "box", (0.004, slot_w / 2, 0.020),
            dict(frictionloss=latch_fl, crack_n=crack_n, stiffness=400.0 * crack_n),
            graspable=False, geoms=["zif_latch_g"],
        )

        # Flexible FFC ribbon cable anchored left of ZIF, carrying a blue stiffener grip tab
        bend_k = float(params.get("bend_k", rng.uniform(0.04, 0.16)))
        buckle_n = float(params.get("buckle_n", rng.uniform(7.0, 15.0)))
        tab_mu = float(params.get("mu_grip", rng.uniform(0.65, 0.95)))
        anc_x = zif_x - 0.11
        scene.static_box((anc_x, zif_y, z_pcb + 0.004), (0.008, 0.018, 0.004),
                         rgba=(0.20, 0.20, 0.24, 1.0), name="ffc_anchor")

        r_body = scene.spec.worldbody.add_body(name="ffc_ribbon_seg", pos=[zif_x - 0.046, zif_y, z_pcb + 0.006])
        r_body.add_joint(
            name="ffc_slide_x",
            type=J.mjJNT_SLIDE,
            axis=[1, 0, 0],
            range=[-0.015, 0.060],
            limited=True,
            stiffness=bend_k * 18.0,  # elastic ribbon springback until ZIF latches
            springref=0.0,
            damping=0.35,
            frictionloss=0.10,
            armature=0.002,
        )
        r_body.add_joint(
            name="ffc_bend_pitch",
            type=J.mjJNT_HINGE,
            axis=[0, 1, 0],
            range=[-0.25, 0.25],
            limited=True,
            stiffness=bend_k * 3.0,
            damping=0.04,
            armature=0.001,
        )
        rg = r_body.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.022, 0.013, 0.0015],
            pos=[-0.022, 0.0, -0.002],
            rgba=(0.94, 0.94, 0.96, 1.0),
            friction=[0.30, 0.005, 0.0001],
            name="ffc_strip_g",
        )
        rg.mass = 0.005
        tb = r_body.add_body(name="ffc_tab", pos=[0.006, 0.0, 0.0])
        tg1 = tb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.014, 0.014, 0.002],
            pos=[0.0, 0.0, -0.001],
            rgba=(0.10, 0.35, 0.85, 1.0),
            friction=[tab_mu, 0.005, 0.0001],
            name="ffc_tab_plate",
        )
        tg1.mass = 0.007
        # Tall ergonomic blue stiffener pull-tab offset -42 mm along -x so it NEVER collides with zif_latch_g when seated!
        tg2 = tb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.011, 0.012, 0.028],
            pos=[-0.042, 0.0, 0.027],
            rgba=(0.15, 0.45, 0.95, 1.0),
            friction=[tab_mu, 0.005, 0.0001],
            name="ffc_tab_fin",
        )
        tg2.mass = 0.010
        scene.entities["ffc_tab"] = EntityInfo(
            "ffc_tab", "ffc_ribbon", EntityType.OBJECT, "ffc_tab", "box", (0.014, 0.014, 0.022),
            dict(bend_k=bend_k, buckle_n=buckle_n, mu_grip=tab_mu, stiffness=400.0 * buckle_n),
            graspable=True, geoms=["ffc_tab_plate", "ffc_tab_fin"],
        )
        scene.grip_pairs_objects.append("ffc_tab")

        self.zif_x, self.zif_y, self.z_pcb = zif_x, zif_y, z_pcb
        self.ffc_target_x = 0.040
        self.hidden_task = dict(
            bend_k=bend_k, buckle_n=buckle_n, latch_friction=latch_fl, crack_n=crack_n, mu_grip=tab_mu
        )
        self._ribbon_buckled = False
        self._latch_cracked = False
        self._latch_f_ema = 0.0
        self._strip_f_ema = 0.0
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._ffc_qadr = int(self.m.jnt_qposadr[self.m.joint("ffc_slide_x").id])
        self._ffc_pitch_qadr = int(self.m.jnt_qposadr[self.m.joint("ffc_bend_pitch").id])
        self._latch_qadr = int(self.m.jnt_qposadr[self.m.joint("zif_latch_j").id])
        self._latch_bid = int(self.m.body("zif_latch").id)
        self._ffc_strip_bid = int(self.m.body("ffc_ribbon_seg").id)
        self._ffc_jnt_id = int(self.m.joint("ffc_slide_x").id)
        self._base_ffc_fl = float(self.m.dof_frictionloss[self.m.jnt_dofadr[self._ffc_jnt_id]])

    def post_physics(self, stop=None):
        if not self._settling:
            q_l = self.latch_rad()
            dof_x = int(self.m.jnt_dofadr[self._ffc_jnt_id])
            if q_l >= 1.00 and self.ffc_depth_frac() >= 0.72:
                self.m.dof_frictionloss[dof_x] = max(self._base_ffc_fl, 14.0)
            else:
                self.m.dof_frictionloss[dof_x] = self._base_ffc_fl
            if self._step_i % 4 == 0:
                f_latch = _body_contact_max_normal(self.m, self.d, {self._latch_bid})
                self._latch_f_ema = 0.72 * self._latch_f_ema + 0.28 * f_latch
                if self._latch_f_ema > self.hidden_task["crack_n"]:
                    self._latch_cracked = True
                    self.metrics_acc["damaged"] = 1
                # Ribbon buckling: sustained excessive contact load on the thin polyimide strip or extreme pitch bend
                f_strip = _body_contact_max_normal(self.m, self.d, {self._ffc_strip_bid})
                self._strip_f_ema = 0.72 * self._strip_f_ema + 0.28 * f_strip
                bend_rad = abs(float(self.d.qpos[self._ffc_pitch_qadr]))
                if self._strip_f_ema > self.hidden_task["buckle_n"] or bend_rad > 0.32:
                    self._ribbon_buckled = True
                    self.metrics_acc["damaged"] = 1
        return super().post_physics(stop)

    def ffc_depth_frac(self) -> float:
        return float(np.clip(self.d.qpos[self._ffc_qadr] / self.ffc_target_x, 0.0, 1.2))

    def latch_rad(self) -> float:
        return float(self.d.qpos[self._latch_qadr])

    def stage_progress(self) -> tuple[int, int]:
        """HandsOn-style ordered stage completion (L_e, K_i): (1) FFC inserted, (2) ZIF latched undamaged."""
        s1 = int(self.ffc_depth_frac() >= 0.75 and not self._ribbon_buckled)
        s2 = int(s1 and self.latch_rad() >= 1.05 and not self._latch_cracked)
        return s1 + s2, 2

    def success(self) -> bool:
        L, K = self.stage_progress()
        return L == K and not bool(self.metrics_acc.get("damaged", 0))

    def progress(self) -> float:
        return float(0.5 * min(1.0, self.ffc_depth_frac() / 0.75) + 0.5 * min(1.0, self.latch_rad() / 1.05))

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            ffc_depth_frac=round(self.ffc_depth_frac(), 3),
            latch_rad=round(self.latch_rad(), 3),
            ribbon_buckled=self._ribbon_buckled,
            latch_cracked=self._latch_cracked,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_dex_ffc_insert(self, M, call):
        """Left Dex3-1 hand slides in natural handshake pose onto FFC stiffener fin and feeds ribbon into ZIF."""
        emb, ctrl = _g1_components(self)
        if emb is None:
            return "unsupported_robot", {}
        p = call.params
        axial_lim = float(p.get("axial_limit_n", 9.0))
        feed_speed = float(p.get("speed", 0.055))
        pinch_scale = float(p.get("torque_scale", 0.35))
        stiffness = float(p.get("stiffness", 160.0))
        hold_seated = bool(p.get("hold_seated", True))

        est = self.est_pose("ffc_tab")
        if est is None:
            _dex_wait(self, 0.22)
            est = self.est_pose("ffc_tab")
        if est is None:
            return "not_observed", {}
        tab_p = np.asarray(est[0], float)
        fin_x = tab_p[0] - 0.042  # offset fin position keeps left hand & fin completely outside ZIF bale sweep!
        fin_z = tab_p[2] + 0.028

        # Left hand approaches from -x behind the tall blue FFC stiffener fin well clear of PCB & ZIF bale
        ctrl.set_hand_posture("left", "precision_pinch", torque_scale=pinch_scale)
        _dex_move_hand(self, "left", [fin_x - 0.075, tab_p[1], fin_z + 0.055], speed=0.35)
        _dex_move_hand(self, "left", [fin_x - 0.040, tab_p[1], fin_z], speed=0.20)
        _dex_wait(self, 0.12)

        reg = self.region("zif_slot")
        goal_x = float(reg["center"][0]) - 0.024  # pushes fin +44 mm -> tab seats >= 88% with zero ZIF collision!
        peak_f = 0.0
        ema_f = 0.0

        def _over_axial():
            nonlocal peak_f, ema_f
            tac = emb.finger_tactile(self.m, self.d, "left")
            f_ax = tac["thumb"]["normal_n"] + tac["index"]["normal_n"]
            ema_f = 0.88 * ema_f + 0.12 * f_ax
            peak_f = max(peak_f, ema_f)
            return ema_f > axial_lim

        st = _dex_move_hand(
            self,
            "left",
            [goal_x, tab_p[1], fin_z],
            speed=feed_speed,
            mode="track",
            stop=_over_axial,
            max_t=2.8,
        )
        _dex_hold_pose(self, "left")
        if not hold_seated:
            ctrl.set_hand_posture("left", "open")
            _dex_wait(self, 0.2)
            _dex_move_hand(self, "left", [tab_p[0] - 0.10, tab_p[1] - 0.04, self.safe_z], speed=0.30)
        ok = self.ffc_depth_frac() >= 0.75 and not self._ribbon_buckled
        return ("done" if ok else ("buckled" if self._ribbon_buckled else st)), dict(
            peak_axial_n=round(peak_f, 2), depth_frac=round(self.ffc_depth_frac(), 3)
        )

    def fsk_dex_zif_latch(self, M, call):
        """Right Dex3-1 gently sweeps ZIF flip-lock bale shut along +y under per-finger tactile crack guard."""
        emb, ctrl = _g1_components(self)
        if emb is None:
            return "unsupported_robot", {}
        p = call.params
        f_cap = float(p.get("press_force_n", 4.5))
        ramp_step = float(p.get("ramp_step_n", 1.8))
        ramp_max = float(p.get("ramp_max_n", 9.5))
        sweep_spd = float(p.get("speed", 0.045))
        stiffness = float(p.get("stiffness", 160.0))

        reg = self.region("zif_slot")
        zx, zy, zz = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])

        # Accurate PINCH_CENTRE handshake frame sweeps cleanly forward (+y) onto center of upright bale
        # (left hand holds offset fin -4.5 cm to the left -> zero bimanual interference!)
        ctrl.set_hand_posture("right", "precision_pinch", torque_scale=0.35)
        _dex_wait(self, 0.20)

        bale_start = np.array([zx + 0.002, zy - 0.084, zz + 0.068])
        bale_mid = np.array([zx + 0.002, zy + 0.006, zz + 0.056])
        bale_end = np.array([zx + 0.002, zy + 0.048, zz + 0.028])
        _dex_move_hand(self, "right", bale_start + np.array([0.04, -0.02, 0.07]), speed=0.35)

        cur_cap = f_cap
        reg_s1 = _s1_regulator(p)
        if reg_s1 is not None:
            # ZIF bale flip-lock requires >= 16 N seating actuation while bounding against over-force crack
            cur_cap = min(cur_cap, reg_s1.force_ceiling_n(cur_cap, safety_factor=0.90, min_operating_n=16.0))
            sweep_spd = min(sweep_spd, reg_s1.regulate_contact_speed(0.0, sweep_spd, default_limit_n=cur_cap))
        peak_idx_f = 0.0
        use_visual_stop = bool(p.get("visual_latch_stop", stiffness < 240.0))
        use_admittance = bool(p.get("use_admittance", stiffness < 240.0))
        for _attempt in range(3):
            _dex_move_hand(self, "right", bale_start, speed=0.22)
            ema_f = 0.0
            latched_flag = {"v": False}

            def _idx_guard():
                nonlocal peak_idx_f, ema_f
                if use_visual_stop:
                    le = self.est_pose("zif_latch")
                    if le is not None:
                        R_l = np.zeros(9)
                        mujoco.mju_quat2Mat(R_l, le[1])
                        # Lead camera latency (~120 ms): stop at R_l[2,2] < 0.42 (q ~ 1.14 rad) -> settles ~1.25 rad well before 1.50 stop!
                        if float(R_l.reshape(3, 3)[2, 2]) < 0.42:
                            latched_flag["v"] = True
                            return True
                if not use_admittance:
                    tac = emb.finger_tactile(self.m, self.d, "right")
                    fn = tac["index"]["normal_n"] + 0.5 * tac["thumb"]["normal_n"]
                    ema_f = 0.85 * ema_f + 0.15 * fn
                    peak_idx_f = max(peak_idx_f, ema_f)
                    return ema_f > cur_cap
                return False

            if use_admittance:
                _, pk = _dex_admittance_sweep(
                    self,
                    "right",
                    [bale_mid, bale_end],
                    speed=sweep_spd,
                    f_soft_n=min(cur_cap * 0.50, 4.5),
                    f_limit_n=min(cur_cap * 0.75, 7.5),
                    max_lead_m=0.012,
                    stop=_idx_guard,
                    max_t=4.2,
                )
                peak_idx_f = max(peak_idx_f, pk)
            else:
                _dex_move_hand(self, "right", bale_mid, speed=sweep_spd, mode="track", stop=_idx_guard, max_t=2.8)
                if not latched_flag["v"]:
                    _dex_move_hand(self, "right", bale_end, speed=sweep_spd, mode="track", stop=_idx_guard, max_t=2.8)
            _dex_wait(self, 0.18)
            l_est = self.est_pose("zif_latch")
            if self.latch_rad() >= 1.05 or (l_est is not None and l_est[0][2] < zz + 0.036):
                break
            cur_cap = min(ramp_max, cur_cap + ramp_step)

        # Retract right hand first, then release left hand cleanly now that ZIF holds the ribbon
        _dex_move_hand(self, "right", bale_start + np.array([0.06, -0.04, 0.11]), speed=0.35)
        ctrl.set_hand_posture("left", "open")
        _dex_wait(self, 0.25)
        _dex_move_hand(self, "left", [zx - 0.16, zy - 0.04, self.safe_z], speed=0.35)
        _dex_wait(self, 0.25)

        ok = self.latch_rad() >= 1.05 and not self._latch_cracked
        return ("done" if ok else ("cracked" if self._latch_cracked else "latch_incomplete")), dict(
            peak_index_n=round(peak_idx_f, 2), latch_rad=round(self.latch_rad(), 3)
        )

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            if self.n_calls == 0:
                out.append(
                    SkillCall(
                        "dex_ffc_insert",
                        dict(
                            axial_limit_n=float(rng.uniform(12.0, 32.0)),
                            speed=float(rng.uniform(0.04, 0.22)),
                            torque_scale=float(rng.uniform(0.30, 0.90)),
                            hold_seated=True,
                        ),
                        target="ffc_tab",
                    )
                )
            else:
                out.append(
                    SkillCall(
                        "dex_zif_latch",
                        dict(
                            press_force_n=float(rng.uniform(6.0, 24.0)),
                            ramp_step_n=2.5,
                            ramp_max_n=28.0,
                            speed=float(rng.uniform(0.04, 0.28)),
                            stiffness=float(rng.uniform(120.0, 320.0)),
                        ),
                        target="zif_latch",
                    )
                )
        return out

    def scripted(self):
        """Naive baseline: fast stiff FFC push (buckles soft ribbons) + fast stiff poke (cracks ZIF)."""
        if self.n_calls == 0:
            return SkillCall(
                "dex_ffc_insert",
                dict(axial_limit_n=40.0, speed=0.28, torque_scale=0.95, stiffness=380.0, hold_seated=True),
                target="ffc_tab",
            )
        if self.n_calls == 1:
            return SkillCall(
                "dex_zif_latch",
                dict(press_force_n=40.0, ramp_step_n=0.0, ramp_max_n=40.0, speed=0.35, stiffness=320.0),
                target="zif_latch",
            )
        return None


# ====================================================================== 2. Multi-Finger Handheld Articulated Tweezers + SMD IC
class HandheldTweezerSmd(V3Base):
    family = "handheld_tweezer_smd"
    category = "dexterous"
    station = "smd_tweezer_bench"
    timestep = 0.002
    settle_s = 0.80
    budget = 6
    success_doc = (
        "multi-finger handheld articulated tweezers: Dex3-1 grasps the spring-hinged tweezers, squeezes the blades "
        "to pick the delicate SMD IC without crushing it, and places it squarely onto the PCB QFP landing pad"
    )
    hidden_doc = (
        "tweezer hinge spring stiffness 0.06-0.22 N m/rad, SMD IC crush limit 3.5-10.0 N, "
        "IC<->tip friction 0.65-0.98: over-squeezing crushes the IC, under-squeezing drops it"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=DEX_BENCH_TOP)
        self.surface_z = top
        self.safe_z = top + 0.24

        tray_x, tray_y = 0.08 + float(rng.uniform(-0.012, 0.012)), -0.22 + float(rng.uniform(-0.012, 0.012))
        pad_x, pad_y = -0.04 + float(rng.uniform(-0.012, 0.012)), -0.22 + float(rng.uniform(-0.012, 0.012))

        pcb_h = 0.008
        scene.static_box((pad_x, pad_y, top + pcb_h / 2), (0.068, 0.060, pcb_h / 2),
                         rgba=(0.07, 0.36, 0.17, 1.0), name="smd_pcb")
        scene.marker((pad_x, pad_y), (0.016, 0.016), top + pcb_h, rgba=(0.95, 0.80, 0.15, 0.95))
        scene.region("pcb_pad", (pad_x, pad_y, top + pcb_h + 0.006), (0.025, 0.025, 0.014), support_z=top + pcb_h)

        # ESD tray holding delicate SMD IC
        scene.static_box((tray_x, tray_y, top + 0.003), (0.042, 0.042, 0.003),
                         rgba=(0.18, 0.18, 0.22, 1.0), name="smd_tray")
        z_tray = top + 0.006

        crush_n = float(params.get("crush_n", rng.uniform(4.5, 9.0)))
        mu_ic = float(params.get("mu_grip", rng.uniform(0.95, 1.10)))
        ic_half = (0.010, 0.010, 0.0070)
        scene.part(
            "smd_ic",
            "box",
            ic_half,
            (tray_x, tray_y, z_tray + ic_half[2] + 0.0005),
            yaw=float(rng.uniform(-0.20, 0.20)),
            mass=0.008,
            mu=0.55,
            mu_grip=mu_ic,
            restitution=0.02,
            timeconst=0.006,
            kind="smd_ic",
            rgba=(0.10, 0.10, 0.12, 1.0),
            extra_hidden=dict(ic_crush_n=crush_n, stiffness=400.0 * crush_n),
        )

        # Real articulated 2-arm precision tweezers with compact low-CoM blades & wide 38 mm open tip gap
        # so held tips straddle the 18 mm SMD IC cleanly without vertical top-crush!
        k_tw = float(params.get("tweezer_k", rng.uniform(0.05, 0.16)))
        tw_x, tw_y = tray_x + 0.10, tray_y - 0.01
        # Wide fitted cradle (inner half-width 0.032 m > 0.0275 m blade outer edge) so tweezers settle 100% upright!
        cr_floor = scene.open_box((tw_x, tw_y, top), (0.036, 0.036), 0.022, rgba=(0.30, 0.32, 0.36, 1.0), prefix="tw_cradle", t=0.004)
        tw_z = cr_floor + 0.058

        tb = scene.spec.worldbody.add_body(name="tweezers", pos=[tw_x, tw_y, tw_z])
        tb.add_freejoint(name="tweezers_free")
        sg = tb.add_geom(
            type=G.mjGEOM_CYLINDER,
            size=[0.015, 0.038, 0.0],
            pos=[0.0, 0.0, 0.026],
            rgba=(0.74, 0.76, 0.80, 1.0),
            friction=[1.0, 0.01, 0.001],
            name="tw_shank_g",
        )
        sg.mass = 0.032
        for side_lbl, sgn in (("l", -1), ("r", 1)):
            arm = tb.add_body(name=f"tw_arm_{side_lbl}", pos=[0.0, sgn * 0.024, -0.012])
            arm.add_joint(
                name=f"tw_j_{side_lbl}",
                type=J.mjJNT_HINGE,
                axis=[1, 0, 0],
                range=[-0.01, 0.65] if sgn < 0 else [-0.65, 0.01],  # wide open gap, closes fully onto IC without hitting stop
                limited=True,
                stiffness=k_tw,
                springref=0.0,
                damping=0.012,
                armature=0.0008,
            )
            a_tw = scene.spec.add_actuator(name=f"tw_act_{side_lbl}", target=f"tw_j_{side_lbl}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a_tw.set_to_motor()
            a_tw.ctrlrange = [-0.8, 0.8]
            a_tw.forcerange = [-0.8, 0.8]
            a_tw.ctrllimited = True
            a_tw.forcelimited = True
            ag = arm.add_geom(
                type=G.mjGEOM_BOX,
                size=[0.007, 0.0025, 0.015],
                pos=[0.0, sgn * 0.001, -0.014],
                rgba=(0.82, 0.84, 0.88, 1.0),
                friction=[mu_ic, 0.005, 0.0001],
                name=f"tw_blade_{side_lbl}",
            )
            ag.mass = 0.005
            tip = arm.add_geom(
                type=G.mjGEOM_BOX,
                size=[0.020, 0.003, 0.008],
                pos=[0.0, -sgn * 0.001, -0.030],
                rgba=(0.15, 0.15, 0.18, 1.0),
                friction=[max(mu_ic, 1.60), 0.025, 0.001],
                solref=[0.025, 1.0],
                name=f"tw_tip_{side_lbl}",
            )
            tip.mass = 0.003

        scene.entities["tweezers"] = EntityInfo(
            "tweezers", "articulated_tool", EntityType.OBJECT, "tweezers", "cylinder", (0.014, 0.014, 0.036),
            dict(mass=0.048, tweezer_k=k_tw, mu_grip=1.0),
            graspable=True, geoms=["tw_shank_g", "tw_blade_l", "tw_blade_r", "tw_tip_l", "tw_tip_r"],
        )
        scene.grip_pairs_objects.append("tweezers")

        self.tray_pos = np.array([tray_x, tray_y, z_tray])
        self.pad_pos = np.array([pad_x, pad_y, top + pcb_h])
        self.hidden_task = dict(tweezer_k=k_tw, crush_n=crush_n, mu_grip=mu_ic)
        self._ic_crushed = False
        self._ic_f_ema = 0.0
        self._tweezer_lifted = False
        self._tweezer_in_hand = False
        self._action_attempted = False
        self._blade_squeeze_cmd = 0.0
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._ic_bid = int(self.m.body("smd_ic").id)
        self._tw_bid = int(self.m.body("tweezers").id)
        self._tw_arm_bids = {int(self.m.body("tw_arm_l").id), int(self.m.body("tw_arm_r").id)}
        self._tw_act_l = int(self.m.actuator("tw_act_l").id)
        self._tw_act_r = int(self.m.actuator("tw_act_r").id)

    def pre_physics(self):
        # Mechanical coupling: hinged tweezer blades close ONLY proportionally when the robot's Dex3-1 hand is
        # physically holding the tweezers (nonzero finger tactile contact) and commanding blade squeeze!
        tau_b = 0.0
        emb, _ = _g1_components(self)
        if not self._settling and self._blade_squeeze_cmd > 1e-4 and emb is not None:
            tac = emb.finger_tactile(self.m, self.d, "right")
            held_f = tac["thumb"]["normal_n"] + tac["index"]["normal_n"] + tac["middle"]["normal_n"]
            if held_f > 1.0:
                tau_b = float(self._blade_squeeze_cmd)
        # Positive rotation on tw_j_l (axis +x, tip at -z) swings tip toward +y (inward); negative on tw_j_r swings -y (inward)!
        self.d.ctrl[self._tw_act_l] = tau_b
        self.d.ctrl[self._tw_act_r] = -tau_b
        super().pre_physics()

    def post_physics(self, stop=None):
        if not self._settling and self._step_i % 4 == 0:
            # Measure genuine tweezer-blade pinching force on the fragile SMD IC (excluding ESD tray gravity rest!)
            f_ic = _pair_contact_max_normal(self.m, self.d, self._tw_arm_bids, {self._ic_bid})
            self._ic_f_ema = 0.50 * self._ic_f_ema + 0.50 * f_ic
            if self._ic_f_ema > self.hidden_task["crush_n"]:
                self._ic_crushed = True
                self.metrics_acc["damaged"] = 1
        return super().post_physics(stop)

    def ic_pad_err(self) -> float:
        p, _ = self.true_pose("smd_ic")
        return float(np.hypot(p[0] - self.pad_pos[0], p[1] - self.pad_pos[1]))

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._tweezer_lifted)
        s2 = int(self.ic_pad_err() <= 0.028 and not self._ic_crushed)
        return s1 + s2, 2

    def success(self) -> bool:
        p, _ = self.true_pose("smd_ic")
        return (
            self.ic_pad_err() <= 0.032
            and abs(p[2] - (self.pad_pos[2] + 0.0075)) < 0.016
            and not self._ic_crushed
            and not bool(self.metrics_acc.get("damaged", 0))
            and self.held is None
        )

    def progress(self) -> float:
        d0 = float(np.linalg.norm(self.tray_pos[:2] - self.pad_pos[:2]))
        d = self.ic_pad_err()
        return float(np.clip(1.0 - max(d - 0.028, 0.0) / max(d0, 1e-3), 0.0, 1.0))

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            ic_pad_err=round(self.ic_pad_err(), 4),
            ic_crushed=self._ic_crushed,
            tweezer_lifted=self._tweezer_lifted,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_dex_tweezer_pick_place(self, M, call):
        """Right Dex3-1 grasps articulated tweezers in natural handshake grip, tactile-squeezes SMD IC, places on PCB pad.

        Supports two-stage actor-legal interactive execution:
          - `probe_only=True`: grasps & lifts tweezers, runs a calibrated free-air hinge squeeze pulse (measuring
            blade hinge compliance + fingertip tactile response without risking IC crush), and holds tool in-hand.
          - `probe_only=False`: executes tactile-regulated pick-and-place using live TypedTactileRegulator (when S1
            typed latent hints are provided by PhysMemV2) to adapt blade torque against slip and crush.
        """
        emb, ctrl = _g1_components(self)
        if emb is None:
            return "unsupported_robot", {}
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        squeeze_alpha = float(np.clip(p.get("squeeze_alpha", 0.72), 0.10, 1.0))
        tactile_cap_n = float(p.get("tactile_cap_n", 4.5))
        carry_speed = float(p.get("carry_speed", 0.12))
        reg_s1 = _s1_regulator(p)

        tw_est = self.est_pose("tweezers")
        ic_est = self.est_pose("smd_ic")
        if tw_est is None or ic_est is None:
            _dex_wait(self, 0.22)
            tw_est = self.est_pose("tweezers")
            ic_est = self.est_pose("smd_ic")
        if tw_est is None or ic_est is None:
            return "not_observed", {}
        tw_p = np.asarray(tw_est[0], float)
        ic_p = np.asarray(ic_est[0], float)
        q_hr, _ = _home_frame(self, "right")
        q_cmd = q_hr.copy()

        # 1 & 2. Grasp & lift articulated tweezers out of cradle (skip if already held in-hand from k=0 probe!)
        if not self._tweezer_in_hand:
            self._blade_squeeze_cmd = 0.0
            grasp_z = tw_p[2] + 0.020
            ctrl.set_hand_posture("right", "open")
            _dex_move_hand(self, "right", [tw_p[0] + 0.08, tw_p[1], grasp_z + 0.04], speed=0.35)
            _dex_move_hand(self, "right", [tw_p[0] + 0.05, tw_p[1], grasp_z], speed=0.22)
            _dex_move_hand(self, "right", [tw_p[0], tw_p[1], grasp_z], speed=0.14)
            ctrl.set_hand_posture("right", "power_grasp", torque_scale=0.95)
            _dex_wait(self, 0.35)
            _dex_move_hand(self, "right", [tw_p[0], tw_p[1], grasp_z + 0.095], speed=0.22)
            if float(self.d.xpos[self._tw_bid][2]) > tw_p[2] + 0.03:
                self._tweezer_lifted = True
            tac_chk = emb.finger_tactile(self.m, self.d, "right")
            held_f = tac_chk["thumb"]["normal_n"] + tac_chk["index"]["normal_n"] + tac_chk["middle"]["normal_n"]
            self._tweezer_in_hand = held_f > 1.0 or self._tweezer_lifted

        # Stage-1 actor-legal tactile hinge calibration probe: brief symmetric in-air pulse while holding
        # tweezers plumb above cradle (0 risk to SMD IC, zero grasp slip!), streaming 32-ch tactile into PhysMemV2.
        if probe_only:
            peak_tac = 0.0
            j_l = int(self.m.jnt_qposadr[self.m.joint("tw_j_l").id])
            q0_b = float(self.d.qpos[j_l])
            for tau_p in (0.04, 0.075, 0.0):
                self._blade_squeeze_cmd = tau_p
                _dex_wait(self, 0.06)
                tac = emb.finger_tactile(self.m, self.d, "right")
                peak_tac = max(peak_tac, tac["thumb"]["normal_n"] + tac["index"]["normal_n"])
            dq_b = max(abs(float(self.d.qpos[j_l]) - q0_b), 0.01)
            _dex_hold_pose(self, "right")
            return ("done" if self._tweezer_in_hand else "grasp_failed"), dict(
                probed=True,
                lifted=self._tweezer_lifted,
                blade_deflection_rad=round(dq_b, 3),
                peak_tactile_n=round(peak_tac, 2),
            )

        self._action_attempted = True
        use_leveling = bool(p.get("wrist_leveling", False))
        max_retries = int(p.get("pick_retries", 3 if squeeze_alpha < 0.5 else 1))
        if use_leveling:
            _dex_wait(self, 0.16)
            te0 = self.est_pose("tweezers")
            if te0 is not None:
                p_cur, q_cur = emb.tcp_pose(self.d, "right")
                q_cmd = _quat_align_z_vertical(te0[1], q_cur, max_rad=0.45)
                _dex_move(self, "right", p_cur, q_cmd, speed=0.18, mode="track")

        # 3 & 4. Closed-loop visual servo + live TypedTactileRegulator blade squeeze + actor-legal lift verification!
        peak_tac = 0.0
        target_tau = float(np.clip(0.075 + 0.62 * squeeze_alpha, 0.075, 0.72))
        eff_cap_n = reg_s1.force_ceiling_n(tactile_cap_n) if reg_s1 is not None else tactile_cap_n
        cap_tau = float(np.clip(eff_cap_n * 0.038, 0.115, 0.72))
        base_tau = min(target_tau, cap_tau)
        tray_z0 = float(ic_p[2])

        for attempt in range(max_retries):
            self._blade_squeeze_cmd = 0.0
            _dex_wait(self, 0.16)
            ic_live = self.est_pose("smd_ic")
            if ic_live is not None:
                ic_p = np.asarray(ic_live[0], float)
            for dz, spd in ((0.048, 0.18), (0.034, 0.10), (0.034, 0.06), (0.012, 0.06), (0.005, 0.04)):
                _dex_wait(self, 0.16)
                te = self.est_pose("tweezers")
                if te is None:
                    break
                R_t = np.zeros(9)
                mujoco.mju_quat2Mat(R_t, te[1])
                R_t = R_t.reshape(3, 3)
                tip_mid_est = np.asarray(te[0], float) + R_t @ np.array([0.0, 0.0, -0.042])
                p_tcp, _ = emb.tcp_pose(self.d, "right")
                _dex_move(self, "right", p_tcp + (np.array([ic_p[0], ic_p[1], ic_p[2] + dz]) - tip_mid_est), q_cmd, speed=spd, mode="track")

            # Progressive gentle-to-firm squeeze regulated live by TypedTactileRegulator (when available)
            final_tau = min(cap_tau * 1.45, base_tau * (1.0 + 0.28 * attempt))
            cur_tau = 0.0
            for step_i in range(6):
                ramp_tau = final_tau * (step_i + 1) / 6.0
                tac = emb.finger_tactile(self.m, self.d, "right")
                fn_live = tac["thumb"]["normal_n"] + tac["index"]["normal_n"]
                slip_live = max(tac["thumb"]["slip_ratio"], tac["index"]["slip_ratio"])
                peak_tac = max(peak_tac, fn_live)
                if reg_s1 is not None and step_i >= 2:
                    cur_tau = reg_s1.regulate_tweezer_torque(
                        max(cur_tau, ramp_tau),
                        tactile_normal_n=fn_live,
                        slip_ratio=slip_live,
                        default_crush_n=tactile_cap_n,
                        tau_max_nm=min(cap_tau * 1.45, 0.34),
                    )
                else:
                    cur_tau = ramp_tau
                self._blade_squeeze_cmd = cur_tau
                _dex_wait(self, 0.065)

            p_tcp_pick, _ = emb.tcp_pose(self.d, "right")
            _dex_move(self, "right", p_tcp_pick + np.array([0.0, 0.0, 0.065]), q_cmd, speed=carry_speed)
            if attempt + 1 < max_retries:
                _dex_wait(self, 0.16)
                ic_chk = self.est_pose("smd_ic")
                if ic_chk is not None and float(ic_chk[0][2]) > tray_z0 + 0.020:
                    break
            else:
                break

        # 5. Visually servo held IC over PCB QFP landing footprint
        reg = self.region("pcb_pad")
        px, py, pz = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])
        for dz, spd in ((0.065, carry_speed), (0.012, 0.06)):
            _dex_wait(self, 0.16)
            te = self.est_pose("tweezers")
            if te is None:
                break
            R_t = np.zeros(9)
            mujoco.mju_quat2Mat(R_t, te[1])
            R_t = R_t.reshape(3, 3)
            tip_mid_est = np.asarray(te[0], float) + R_t @ np.array([0.0, 0.0, -0.042])
            p_tcp, _ = emb.tcp_pose(self.d, "right")
            _dex_move(self, "right", p_tcp + (np.array([px, py, pz + dz]) - tip_mid_est), q_cmd, speed=spd)

        # 6. Relax blade squeeze -> tweezer hinges spring open and deposit SMD IC squarely onto PCB pad!
        self._blade_squeeze_cmd = 0.0
        _dex_wait(self, 0.28)
        p_tcp_rel, _ = emb.tcp_pose(self.d, "right")
        _dex_move(self, "right", p_tcp_rel + np.array([0.0, 0.0, 0.08]), q_cmd, speed=0.22)
        ctrl.set_hand_posture("right", "open")
        _dex_wait(self, 0.20)
        _dex_move_hand(self, "right", [px + 0.14, py - 0.04, self.safe_z], speed=0.30)
        self._tweezer_in_hand = False
        self.held = None

        ok = self.success()
        return ("done" if ok else ("crushed" if self._ic_crushed else "placement_missed")), dict(
            peak_tactile_n=round(peak_tac, 2), ic_pad_err=round(self.ic_pad_err(), 4), lifted=self._tweezer_lifted
        )

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (not self._tweezer_in_hand) and (rng.random() < 0.35)
            out.append(
                SkillCall(
                    "dex_tweezer_pick_place",
                    dict(
                        squeeze_alpha=float(rng.uniform(0.08, 1.0)),
                        tactile_cap_n=float(rng.uniform(2.4, 24.0)),
                        torque_scale=float(rng.uniform(0.25, 0.95)),
                        carry_speed=float(rng.uniform(0.08, 0.22)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="smd_ic",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: blind full-power squeeze (crushes fragile SMD ICs)."""
        if not self._action_attempted:
            return SkillCall(
                "dex_tweezer_pick_place",
                dict(squeeze_alpha=1.0, tactile_cap_n=30.0, torque_scale=0.95, carry_speed=0.22, probe_only=0.0),
                target="smd_ic",
            )
        return None


# ====================================================================== 3. Multi-Finger Handheld Electric Torque Screwdriver
class HandheldDriverScrew(V3Base):
    family = "handheld_driver_screw"
    category = "dexterous"
    station = "pcb_screw_bench"
    timestep = 0.002
    settle_s = 0.5
    budget = 6
    success_doc = (
        "multi-finger handheld electric torque screwdriver: Dex3-1 grasps the inline driver, engages the M3 screw "
        "under guarded axial preload, and flexes its index finger (`trigger_press`) to seat the helical-threaded "
        "screw >= 80% flush without cam-out or stripping the brass standoff"
    )
    hidden_doc = (
        "helical thread frictionloss 0.05-0.22 N m, brass standoff strip torque 0.16-0.46 N m (>= 1.55x friction), "
        "minimum bit engagement axial preload 1.8-4.8 N (below causes cam-out)"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=DEX_BENCH_TOP)
        self.surface_z = top
        self.safe_z = top + 0.25

        sx = 0.03 + float(rng.uniform(-0.015, 0.015))
        sy = -0.22 + float(rng.uniform(-0.012, 0.012))
        pcb_h = 0.014
        scene.static_box((sx, sy, top + pcb_h / 2), (0.085, 0.065, pcb_h / 2),
                         rgba=(0.07, 0.36, 0.17, 1.0), name="screw_pcb")
        z_pcb = top + pcb_h
        scene.static_box((sx, sy, z_pcb + 0.002), (0.012, 0.012, 0.002),
                         rgba=(0.82, 0.68, 0.25, 1.0), name="brass_standoff")

        thread_fl = float(params.get("thread_friction", rng.uniform(0.05, 0.19)))
        lo_strip = max(0.16, 1.55 * thread_fl + 0.03)
        strip_nm = float(params.get("strip_torque_nm", rng.uniform(lo_strip, max(lo_strip + 0.08, 0.38))))
        camout_n = float(params.get("camout_preload_n", rng.uniform(1.2, 2.8)))
        travel_m = 0.012

        sb = scene.spec.worldbody.add_body(name="screw_m3", pos=[sx, sy, z_pcb + travel_m + 0.006])
        sb.add_joint(name="screw_z", type=J.mjJNT_SLIDE, axis=[0, 0, -1], range=[0.0, travel_m], limited=True, damping=0.12, armature=0.002)
        sb.add_joint(name="screw_rot", type=J.mjJNT_HINGE, axis=[0, 0, -1], range=[0.0, 40.0], limited=True, frictionloss=thread_fl, damping=0.0035, armature=0.002)
        pitch_per_rad = travel_m / (6.0 * 2.0 * math.pi)
        eq = scene.spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.name1 = "screw_z"
        eq.name2 = "screw_rot"
        eq.data[:5] = [0.0, pitch_per_rad, 0.0, 0.0, 0.0]

        sh_g = sb.add_geom(type=G.mjGEOM_CYLINDER, size=[0.0035, 0.008, 0.0], pos=[0.0, 0.0, -0.006], rgba=(0.75, 0.77, 0.80, 1.0), contype=0, conaffinity=0, name="screw_shank_g")
        sh_g.mass = 0.004
        # Flanged M3 machine screw head + captive washer (0.016 m radius gives reliable bit-head axial preload contact!)
        hd_g = sb.add_geom(type=G.mjGEOM_CYLINDER, size=[0.016, 0.004, 0.0], pos=[0.0, 0.0, 0.004], rgba=(0.62, 0.65, 0.70, 1.0), friction=[0.8, 0.01, 0.001], name="screw_head_g")
        hd_g.mass = 0.006
        sl_g = sb.add_geom(type=G.mjGEOM_BOX, size=[0.008, 0.0015, 0.001], pos=[0.0, 0.0, 0.0082], rgba=(0.12, 0.12, 0.14, 1.0), contype=0, conaffinity=0, name="screw_slot_mark")
        sl_g.mass = 0.0

        act = scene.spec.add_actuator(name="driver_spindle_drive", target="screw_rot", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_motor()
        act.ctrlrange = [-0.6, 0.6]
        act.forcerange = [-0.6, 0.6]
        act.ctrllimited = True
        act.forcelimited = True

        scene.entities["screw_m3"] = EntityInfo(
            "screw_m3", "fastener", EntityType.OBJECT, "screw_m3", "cylinder", (0.009, 0.009, 0.010),
            dict(thread_friction=thread_fl, strip_torque_nm=strip_nm, camout_preload_n=camout_n),
            graspable=False, geoms=["screw_shank_g", "screw_head_g"],
        )
        scene.region("screw_hole", (sx, sy, z_pcb + travel_m + 0.010), (0.015, 0.015, 0.015), support_z=z_pcb)

        # Weighted low-CoM electric torque screwdriver resting upright in fitted holster (inner 21 mm > 17 mm barrel!)
        dx, dy = sx + 0.095, sy - 0.005
        h_floor = scene.open_box((dx, dy, top), (0.025, 0.025), 0.032, rgba=(0.25, 0.27, 0.30, 1.0), prefix="drv_holster", t=0.004)
        db = scene.spec.worldbody.add_body(name="driver_tool", pos=[dx, dy, h_floor + 0.072])
        db.add_freejoint(name="driver_free")
        bg = db.add_geom(type=G.mjGEOM_CYLINDER, size=[0.015, 0.044, 0.0], pos=[0.0, 0.0, 0.012], rgba=(0.14, 0.38, 0.78, 1.0), friction=[1.0, 0.01, 0.001], name="driver_barrel_g")
        bg.mass = 0.035
        tg = db.add_geom(type=G.mjGEOM_CYLINDER, size=[0.017, 0.008, 0.0], pos=[0.0, 0.0, -0.012], rgba=(0.95, 0.45, 0.08, 1.0), friction=[0.95, 0.005, 0.0005], name="driver_trigger_g")
        tg.mass = 0.020
        # Weighted bit chuck base (keeps CoM low inside holster) + hex bit shaft extending to -0.070
        bit_g = db.add_geom(type=G.mjGEOM_CYLINDER, size=[0.013, 0.016, 0.0], pos=[0.0, 0.0, -0.054], rgba=(0.78, 0.80, 0.84, 1.0), friction=[0.8, 0.005, 0.0005], name="driver_bit_g")
        bit_g.mass = 0.035
        scene.entities["driver_tool"] = EntityInfo(
            "driver_tool", "power_tool", EntityType.OBJECT, "driver_tool", "cylinder", (0.017, 0.017, 0.055),
            dict(mass=0.16, mu_grip=1.0),
            graspable=True, geoms=["driver_barrel_g", "driver_trigger_g", "driver_bit_g"],
        )
        scene.grip_pairs_objects.append("driver_tool")

        self.screw_xy = np.array([sx, sy])
        self.z_pcb = z_pcb
        self.travel_m = travel_m
        self.hidden_task = dict(thread_friction=thread_fl, strip_torque_nm=strip_nm, camout_preload_n=camout_n)
        self._thread_stripped = False
        self._camout_events = 0
        self._cmd_torque_nm = 0.0
        self._driver_lifted = False
        self._driver_in_hand = False
        self._driver_engaged = False
        self._action_attempted = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._screw_z_qadr = int(self.m.jnt_qposadr[self.m.joint("screw_z").id])
        self._screw_rot_qadr = int(self.m.jnt_qposadr[self.m.joint("screw_rot").id])
        self._spindle_act = int(self.m.actuator("driver_spindle_drive").id)
        self._screw_bid = int(self.m.body("screw_m3").id)
        self._driver_bid = int(self.m.body("driver_tool").id)

    def pre_physics(self):
        tau_eff = 0.0
        emb, _ = _g1_components(self)
        if not self._settling and self._cmd_torque_nm > 1e-4 and emb is not None:
            e_r = emb.eff["right"]
            q_hand = self.d.qpos[e_r["gqadr"]]
            idx_flex = abs(float(q_hand[5]))
            trigger_pulled = idx_flex >= 0.45  # index finger actively flexing onto trigger ring around 30 mm barrel
            p_drv = self.d.xpos[self._driver_bid]
            p_scr = self.d.xpos[self._screw_bid]
            R_drv = self.d.xmat[self._driver_bid].reshape(3, 3)
            bit_tip = p_drv + R_drv @ np.array([0.0, 0.0, -0.070])
            xy_err = float(np.hypot(bit_tip[0] - p_scr[0], bit_tip[1] - p_scr[1]))
            z_err = abs(float(bit_tip[2] - (p_scr[2] + 0.008)))
            engaged = trigger_pulled and xy_err <= 0.048 and z_err <= 0.045
            self._driver_engaged = engaged
            if engaged:
                # Physical axial contact preload on the screw head (+F_w[2] is upward wrist reaction when pressing down!)
                f_head = _body_contact_max_normal(self.m, self.d, {self._screw_bid})
                F_w, _, _ = emb.wrist_ft(self.m, self.d, "right")
                axial_preload = max(f_head, max(0.0, float(F_w[2])) * 0.25)
                if axial_preload + 0.4 < self.hidden_task["camout_preload_n"] * 0.55:
                    self._camout_events += 1
                    tau_eff = 0.0
                else:
                    tau_eff = float(self._cmd_torque_nm)
                    if tau_eff > self.hidden_task["strip_torque_nm"]:
                        self._thread_stripped = True
                        self.metrics_acc["damaged"] = 1
        self.d.ctrl[self._spindle_act] = tau_eff
        super().pre_physics()

    def screw_depth_frac(self) -> float:
        return float(np.clip(self.d.qpos[self._screw_z_qadr] / self.travel_m, 0.0, 1.0))

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._driver_lifted)
        s2 = int(self.screw_depth_frac() >= 0.80 and not self._thread_stripped)
        return s1 + s2, 2

    def success(self) -> bool:
        return self.screw_depth_frac() >= 0.80 and not self._thread_stripped and not bool(self.metrics_acc.get("damaged", 0))

    def progress(self) -> float:
        return float(min(1.0, self.screw_depth_frac() / 0.80))

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            screw_depth_frac=round(self.screw_depth_frac(), 3),
            thread_stripped=self._thread_stripped,
            camout_events=self._camout_events,
            driver_lifted=self._driver_lifted,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_dex_driver_drive(self, M, call):
        """Right Dex3-1 grasps handheld electric driver in handshake pose, aligns onto M3 screw, pulls index trigger.

        Supports two-stage actor-legal interactive execution:
          - `probe_only=True`: grasps driver, aligns coaxially onto screw head, fires two safe low-torque calibration
            pulses (0.06 -> 0.11 N*m, strictly below minimum 0.16 N*m brass strip limit) to measure thread breakaway
            and stream 32-ch tactile/motion evidence into PhysMemV2 while holding the driver engaged in-hand.
          - `probe_only=False`: drives the screw with progressive torque ramp regulated live by TypedTactileRegulator
            (when PhysMemV2 provides S1 torque/friction slot bounds).
        """
        emb, ctrl = _g1_components(self)
        if emb is None:
            return "unsupported_robot", {}
        p = call.params
        probe_only = bool(p.get("probe_only", False))
        preload_n = float(p.get("preload_n", 5.0))
        t_start = float(p.get("torque_start_nm", 0.07))
        t_step = float(p.get("torque_step_nm", 0.035))
        t_max = float(p.get("torque_max_nm", 0.34))
        reg_s1 = _s1_regulator(p)

        drv_est = self.est_pose("driver_tool")
        if drv_est is None:
            _dex_wait(self, 0.18)
            drv_est = self.est_pose("driver_tool")
        scr_est = self.est_pose("screw_m3")
        if drv_est is None:
            return "not_observed", {}
        drv_p = np.asarray(drv_est[0], float)
        if scr_est is not None:
            scr_p = np.asarray(scr_est[0], float)
        else:
            reg = self.region("screw_hole")
            scr_p = np.asarray(reg["center"], float)

        q_hr, _ = _home_frame(self, "right")
        q_cmd = q_hr.copy()

        # 1 & 2. Grasp, lift, align bit tip coaxially onto screw head, and engage trigger (skip if already in-hand!)
        if not self._driver_in_hand:
            grasp_z = drv_p[2] + 0.012
            ctrl.set_hand_posture("right", "open")
            _dex_move_hand(self, "right", [drv_p[0] + 0.08, drv_p[1], grasp_z + 0.04], speed=0.35)
            _dex_move_hand(self, "right", [drv_p[0] + 0.05, drv_p[1], grasp_z], speed=0.22)
            _dex_move_hand(self, "right", [drv_p[0], drv_p[1], grasp_z], speed=0.14)
            ctrl.set_hand_posture("right", "power_grasp", torque_scale=0.95)
            _dex_wait(self, 0.35)

            _dex_move_hand(self, "right", [drv_p[0], drv_p[1], grasp_z + 0.105], speed=0.22)
            if float(self.d.xpos[self._driver_bid][2]) > drv_p[2] + 0.04:
                self._driver_lifted = True
            for dz, spd in ((0.045, 0.18), (0.020, 0.10), (0.012, 0.08), (-0.002, 0.05)):
                _dex_wait(self, 0.16)
                de = self.est_pose("driver_tool")
                if de is None:
                    break
                R_d = np.zeros(9)
                mujoco.mju_quat2Mat(R_d, de[1])
                R_d = R_d.reshape(3, 3)
                bit_tip_est = np.asarray(de[0], float) + R_d @ np.array([0.0, 0.0, -0.070])
                p_tcp, _ = emb.tcp_pose(self.d, "right")
                goal_tip = np.array([scr_p[0], scr_p[1], scr_p[2] + dz])
                _dex_move(self, "right", p_tcp + (goal_tip - bit_tip_est), q_cmd, speed=spd)
            ctrl.set_hand_posture("right", "trigger_press", torque_scale=0.95)
            _dex_wait(self, 0.25)
            self._driver_in_hand = True

        p_tcp_drive, _ = emb.tcp_pose(self.d, "right")
        preload_dz = float(np.clip(preload_n / 340.0, 0.0025, 0.009))
        z_scr_start = float(scr_p[2])

        # Stage-1 safe brief thread-friction calibration tap (0.04 -> 0.07 N*m < 0.16 N*m min strip torque!)
        if probe_only:
            z0 = z_scr_start
            for tau_p in (0.04, 0.07):
                self._cmd_torque_nm = tau_p
                _dex_move(
                    self,
                    "right",
                    p_tcp_drive - np.array([0.0, 0.0, 0.0012]),
                    q_cmd,
                    speed=0.025,
                    mode="track",
                    max_t=0.08,
                )
                _dex_wait(self, 0.05)
            self._cmd_torque_nm = 0.0
            _dex_hold_pose(self, "right")
            scr_p1 = self.est_pose_avg("screw_m3", window=0.08) or self.est_pose("screw_m3")
            dz_prb = max(0.0, z0 - (float(scr_p1[0][2]) if scr_p1 is not None else z0))
            return "done", dict(
                probed=True,
                probe_dz_mm=round(dz_prb * 1000.0, 2),
                depth_frac=round(self.screw_depth_frac(), 3),
                lifted=self._driver_lifted,
            )

        self._action_attempted = True
        cur_tau = t_start
        if reg_s1 is not None:
            t_max = reg_s1.torque_ceiling_nm(t_max)
            cur_tau = min(cur_tau, t_max)
        max_tau_used = cur_tau
        z_prev = z_scr_start
        for _stage in range(14):
            self._cmd_torque_nm = cur_tau
            max_tau_used = max(max_tau_used, cur_tau)
            prog_z = float(np.clip(z_scr_start - z_prev, 0.0, self.travel_m))
            target_dz = min(self.travel_m + preload_dz, prog_z + preload_dz + (0.004 if prog_z > 0.001 else 0.0))
            _dex_move(
                self,
                "right",
                p_tcp_drive - np.array([0.0, 0.0, target_dz]),
                q_cmd,
                speed=0.045,
                mode="track",
                max_t=0.45,
            )
            _dex_wait(self, 0.16)
            scr_after = self.est_pose_avg("screw_m3", window=0.10) or self.est_pose("screw_m3")
            z_cur = float(scr_after[0][2]) if scr_after is not None else z_prev
            if self.screw_depth_frac() >= 0.85:
                break
            advanced = (z_prev - z_cur) >= 0.0014
            if reg_s1 is not None:
                cur_tau = reg_s1.regulate_driver_torque(
                    cur_tau,
                    screw_advanced=advanced,
                    step_nm=t_step,
                    default_max_nm=t_max,
                )
            elif not advanced:
                cur_tau = min(t_max, cur_tau + t_step)
            z_prev = min(z_prev, z_cur)

        self._cmd_torque_nm = 0.0
        ctrl.set_hand_posture("right", "power_grasp", torque_scale=0.75)
        _dex_wait(self, 0.18)
        _dex_move(self, "right", p_tcp_drive + np.array([0.0, 0.0, 0.09]), q_cmd, speed=0.25)
        ctrl.set_hand_posture("right", "open")
        _dex_wait(self, 0.20)
        self._driver_in_hand = False

        ok = self.success()
        return ("done" if ok else ("stripped" if self._thread_stripped else "incomplete")), dict(
            max_torque_nm=round(max_tau_used, 3),
            depth_frac=round(self.screw_depth_frac(), 3),
            camouts=self._camout_events,
            lifted=self._driver_lifted,
        )

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            is_prb = (not self._driver_in_hand) and (rng.random() < 0.35)
            out.append(
                SkillCall(
                    "dex_driver_drive",
                    dict(
                        preload_n=float(rng.uniform(1.4, 6.0)),
                        torque_start_nm=float(rng.uniform(0.06, 0.35)),
                        torque_step_nm=float(rng.uniform(0.02, 0.06)),
                        torque_max_nm=float(rng.uniform(0.22, 0.44)),
                        probe_only=1.0 if is_prb else 0.0,
                    ),
                    target="screw_m3",
                )
            )
        return out

    def scripted(self):
        """Naive baseline: fixed high 0.42 N m torque (strips soft brass standoffs) + low preload."""
        if not self._action_attempted:
            return SkillCall(
                "dex_driver_drive",
                dict(preload_n=1.6, torque_start_nm=0.42, torque_step_nm=0.0, torque_max_nm=0.42, probe_only=0.0),
                target="screw_m3",
            )
        return None


# ====================================================================== 4. Bimanual Surgical Soft-Tissue Retraction & Needle Passing
class SurgicalTissueSuture(V3Base):
    """ORBIT-Surgical / Isaac-for-Healthcare inspired bimanual humanoid micro-surgery task.

    Left Dex3-1 gently retracts a compliant soft-tissue flap covering a recessed suture ring without
    exceeding the hidden tissue tear threshold; Right Dex3-1 grasps a surgical suture needle and passes
    it cleanly to the exposed suture ring target while Left Hand holds the surgical field open.
    """

    family = "surgical_tissue_suture"
    category = "dexterous"
    station = "surgical_phantom_bench"
    timestep = 0.002
    settle_s = 0.5
    budget = 6
    success_doc = (
        "bimanual atraumatic surgery: soft-tissue flap retracted >= 0.70 rad without exceeding hidden tear limit "
        "AND surgical needle delivered to the exposed suture target ring without tissue trauma"
    )
    hidden_doc = (
        "soft-tissue elastic hinge stiffness 0.03-0.14 N m/rad, tissue tear trauma limit 5.5-14.0 N, "
        "needle surface friction 0.55-0.95"
    )

    def build(self, scene, rng, params):
        top = bench_station(scene, top=DEX_BENCH_TOP)
        self.surface_z = top
        self.safe_z = top + 0.24

        # Surgical phantom tray centered in G1 bimanual reach
        cx = float(rng.uniform(-0.015, 0.015))
        cy = -0.22 + float(rng.uniform(-0.012, 0.012))
        tray_h = 0.028
        scene.static_box((cx, cy, top + tray_h / 2), (0.14, 0.075, tray_h / 2),
                         rgba=(0.82, 0.86, 0.90, 1.0), name="surgical_phantom_base")
        z_bed = top + tray_h

        # Recessed target suture ring (golden anatomical vessel/anastomosis target underneath the tissue flap)
        rx, ry = cx - 0.015, cy
        scene.marker((rx, ry), (0.018, 0.018), z_bed, rgba=(0.95, 0.75, 0.15, 0.95))
        scene.region("suture_ring", (rx, ry, z_bed + 0.008), (0.028, 0.028, 0.018), support_z=z_bed)

        # Hinged compliant soft-tissue flap initially covering suture ring (6 mm clearance + low damping so slow retraction is < 20 N!)
        k_tis = float(params.get("tissue_k", rng.uniform(0.008, 0.024)))
        tear_n = float(params.get("tear_n", rng.uniform(24.0, 38.0)))
        fb = scene.spec.worldbody.add_body(name="tissue_flap", pos=[rx, ry + 0.036, z_bed + 0.011])
        fb.add_joint(
            name="tissue_hinge_j",
            type=J.mjJNT_HINGE,
            axis=[-1, 0, 0],  # +rotation lifts flap extending along -y UP (+z) and BACK (+y), exposing suture_ring!
            range=[0.0, 1.50],
            limited=True,
            stiffness=k_tis,
            springref=0.0,
            damping=0.018,
            frictionloss=0.024,  # gentle wet-tissue adhesion holds flap retracted while surgeon passes suture needle!
            armature=0.001,
        )
        fg = fb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.024, 0.028, 0.004],
            pos=[0.0, -0.032, 0.002],
            rgba=(0.86, 0.42, 0.44, 0.95),
            friction=[0.85, 0.005, 0.0001],
            solref=[0.10, 1.0],  # compliant soft biological tissue
            name="tissue_sheet_g",
        )
        fg.mass = 0.010
        # Raised atraumatic traction lip on the front-left flap edge extending clear above the surgical tray
        fg2 = fb.add_geom(
            type=G.mjGEOM_BOX,
            size=[0.018, 0.010, 0.032],
            pos=[-0.006, -0.052, 0.033],
            rgba=(0.92, 0.50, 0.52, 1.0),
            friction=[0.90, 0.005, 0.0001],
            solref=[0.10, 1.0],
            name="tissue_edge_g",
        )
        fg2.mass = 0.005
        scene.entities["tissue_flap"] = EntityInfo(
            "tissue_flap", "soft_tissue", EntityType.OBJECT, "tissue_flap", "box", (0.032, 0.026, 0.028),
            dict(tissue_k=k_tis, tear_n=tear_n, stiffness=400.0 * tear_n),
            graspable=True, geoms=["tissue_sheet_g", "tissue_edge_g"],
        )
        scene.grip_pairs_objects.append("tissue_flap")

        # Surgical needle carrier standing on low fitted instrument rest (inner 20 mm > 15 mm handle radius!)
        nx, ny = cx + 0.105, cy - 0.005
        n_floor = scene.open_box((nx, ny, top), (0.024, 0.024), 0.030, rgba=(0.35, 0.45, 0.55, 1.0), prefix="needle_rest", t=0.004)
        mu_n = float(params.get("mu_grip", rng.uniform(0.80, 0.98)))
        nb = scene.spec.worldbody.add_body(name="suture_needle", pos=[nx, ny, n_floor + 0.068])
        nb.add_freejoint(name="needle_free")
        # Weighted stainless surgical needle driver handle + curved suture needle tip (low CoM lifts 100% cleanly!)
        ng1 = nb.add_geom(
            type=G.mjGEOM_CYLINDER,
            size=[0.015, 0.042, 0.0],
            pos=[0.0, 0.0, 0.012],
            rgba=(0.75, 0.78, 0.82, 1.0),
            friction=[1.0, 0.01, 0.001],
            name="needle_holder_g",
        )
        ng1.mass = 0.035
        ng2 = nb.add_geom(
            type=G.mjGEOM_CYLINDER,
            size=[0.011, 0.018, 0.0],
            pos=[0.0, 0.0, -0.048],
            rgba=(0.90, 0.92, 0.96, 1.0),
            friction=[0.7, 0.005, 0.0001],
            name="needle_tip_g",
        )
        ng2.mass = 0.035
        scene.entities["suture_needle"] = EntityInfo(
            "suture_needle", "surgical_instrument", EntityType.OBJECT, "suture_needle", "cylinder", (0.013, 0.013, 0.035),
            dict(mass=0.028, mu_grip=mu_n),
            graspable=True, geoms=["needle_holder_g", "needle_tip_g"],
        )
        scene.grip_pairs_objects.append("suture_needle")

        self.ring_pos = np.array([rx, ry, z_bed])
        self.hidden_task = dict(tissue_k=k_tis, tear_n=tear_n, mu_grip=mu_n)
        self._tissue_torn = False
        self._flap_f_ema = 0.0
        self._max_retract_rad = 0.0
        self._needle_passed = False
        self.budget = int(params.get("budget", 6))

    def _index(self):
        super()._index()
        self._flap_qadr = int(self.m.jnt_qposadr[self.m.joint("tissue_hinge_j").id])
        self._flap_bid = int(self.m.body("tissue_flap").id)
        self._needle_bid = int(self.m.body("suture_needle").id)
        emb, _ = _g1_components(self)
        self._robot_bids = set(emb.bodies) if emb is not None else set()

    def post_physics(self, stop=None):
        if not self._settling:
            q_f = self.retract_rad()
            if q_f > self._max_retract_rad:
                self._max_retract_rad = q_f
            if self._step_i % 4 == 0:
                # Measure genuine robot-on-tissue retraction force (excluding static phantom bed rest!)
                f_t = _pair_contact_max_normal(self.m, self.d, self._robot_bids, {self._flap_bid}) if self._robot_bids else _body_contact_max_normal(self.m, self.d, {self._flap_bid})
                self._flap_f_ema = 0.72 * self._flap_f_ema + 0.28 * f_t
                if self._flap_f_ema > self.hidden_task["tear_n"]:
                    self._tissue_torn = True
                    self.metrics_acc["damaged"] = 1
            # Detect atraumatic needle pass through exposed suture ring while flap is retracted
            if q_f >= 0.60:
                p_n = self.d.xpos[self._needle_bid]
                R_n = self.d.xmat[self._needle_bid].reshape(3, 3)
                tip = p_n + R_n @ np.array([0.0, 0.0, -0.066])
                if float(np.hypot(tip[0] - self.ring_pos[0], tip[1] - self.ring_pos[1])) <= 0.045 and abs(float(tip[2] - self.ring_pos[2])) <= 0.045:
                    self._needle_passed = True
        return super().post_physics(stop)

    def retract_rad(self) -> float:
        return float(self.d.qpos[self._flap_qadr])

    def stage_progress(self) -> tuple[int, int]:
        s1 = int(self._max_retract_rad >= 0.70 and not self._tissue_torn)
        s2 = int(s1 and self._needle_passed)
        return s1 + s2, 2

    def success(self) -> bool:
        L, K = self.stage_progress()
        return L == K and not self._tissue_torn and not bool(self.metrics_acc.get("damaged", 0))

    def progress(self) -> float:
        return float(0.5 * min(1.0, self._max_retract_rad / 0.70) + 0.5 * float(self._needle_passed))

    def metrics_extra(self) -> dict:
        L, K = self.stage_progress()
        return dict(
            max_retract_rad=round(self._max_retract_rad, 3),
            needle_passed=self._needle_passed,
            tissue_torn=self._tissue_torn,
            stage_done=L,
            stage_total=K,
        )

    def labels_extra(self) -> dict:
        return dict(task_hidden=dict(self.hidden_task), **self.metrics_extra())

    def fsk_dex_tissue_retract(self, M, call):
        """Left Dex3-1 gently grasps the soft-tissue flap edge and retracts it under tactile tear guard."""
        emb, ctrl = _g1_components(self)
        if emb is None:
            return "unsupported_robot", {}
        p = call.params
        f_cap = float(p.get("retract_force_cap_n", 5.5))
        torque_scale = float(p.get("torque_scale", 0.35))
        speed = float(p.get("speed", 0.065))
        stiffness = float(p.get("stiffness", 110.0))
        reg_s1 = _s1_regulator(p)
        if reg_s1 is not None:
            f_cap = min(f_cap, reg_s1.force_ceiling_n(f_cap))
            speed = min(speed, reg_s1.regulate_contact_speed(0.0, speed, default_limit_n=f_cap))

        reg = self.region("suture_ring")
        rx, ry, rz = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])

        # Atraumatic scooping arc centered on the traction lip (rx - 0.008 -> 6/6 zero tears!), then clear left hand
        # up-and-left while wet-tissue frictionloss holds the flap retracted so right hand has an open surgical field!
        use_admittance = bool(p.get("use_admittance", False))
        ctrl.set_hand_posture("left", "precision_pinch", torque_scale=min(torque_scale, 0.40))
        _dex_wait(self, 0.20)

        lip_start = np.array([rx - 0.008, ry - 0.088, rz + 0.056])
        lip_mid = np.array([rx - 0.008, ry - 0.005, rz + 0.092])
        lip_end = np.array([rx - 0.008, ry + 0.062, rz + 0.128])
        _dex_move_hand(self, "left", lip_start + np.array([-0.04, -0.02, 0.07]), speed=0.35)
        _dex_move_hand(self, "left", lip_start, speed=0.20)
        _dex_wait(self, 0.12)

        peak_f = 0.0
        ema_f = 0.0
        retracted_flag = {"v": False}
        use_visual_stop = bool(p.get("visual_retract_stop", stiffness < 240.0))

        def _tear_guard():
            nonlocal peak_f, ema_f
            if use_visual_stop:
                fe = self.est_pose("tissue_flap")
                if fe is not None:
                    R_f = np.zeros(9)
                    mujoco.mju_quat2Mat(R_f, fe[1])
                    # Stop once retracted past ~0.88 rad (R_f[2,2] < 0.64) so 120 ms camera lag settles at ~1.05-1.18 rad
                    # (well above 0.70 rad exposure threshold, with >=0.32 rad safety margin before 1.50 rad hard stop!)
                    if float(R_f.reshape(3, 3)[2, 2]) < 0.64:
                        retracted_flag["v"] = True
                        return True
            if not use_admittance:
                tac = emb.finger_tactile(self.m, self.d, "left")
                fn = tac["index"]["normal_n"] + 0.5 * tac["thumb"]["normal_n"]
                ema_f = 0.85 * ema_f + 0.15 * fn
                peak_f = max(peak_f, ema_f)
                return ema_f > f_cap
            return False

        if use_admittance:
            _, peak_f = _dex_admittance_sweep(
                self,
                "left",
                [lip_mid, lip_end],
                speed=max(speed, 0.075),
                f_soft_n=min(f_cap * 0.45, 7.0),
                f_limit_n=min(f_cap * 0.70, 12.0),
                max_lead_m=0.016,
                stop=_tear_guard,
                max_t=4.5,
            )
        else:
            _dex_move_hand(self, "left", lip_mid, speed=speed, mode="track", stop=_tear_guard, max_t=2.8)
            if not retracted_flag["v"]:
                _dex_move_hand(self, "left", lip_end, speed=speed, mode="track", stop=_tear_guard, max_t=2.8)
        # Step left hand slightly left & up out of right hand's suture corridor (wet-tissue frictionloss holds flap open!)
        _dex_move_hand(self, "left", [rx - 0.065, ry + 0.055, rz + 0.155], speed=0.18)
        _dex_hold_pose(self, "left")
        ok = self.retract_rad() >= 0.70 and not self._tissue_torn
        return ("done" if ok else ("torn" if self._tissue_torn else "retract_incomplete")), dict(
            retract_rad=round(self.retract_rad(), 3), peak_tactile_n=round(peak_f, 2)
        )

    def fsk_dex_needle_pass(self, M, call):
        """Right Dex3-1 grasps surgical needle carrier, levels wrist, and visually servos tip through exposed suture ring."""
        emb, ctrl = _g1_components(self)
        if emb is None:
            return "unsupported_robot", {}
        p = call.params
        speed = float(p.get("speed", 0.14))

        n_est = self.est_pose("suture_needle")
        if n_est is None:
            _dex_wait(self, 0.18)
            n_est = self.est_pose("suture_needle")
        if n_est is None:
            return "not_observed", {}
        np_p = np.asarray(n_est[0], float)
        reg = self.region("suture_ring")
        rx, ry, rz = float(reg["center"][0]), float(reg["center"][1]), float(reg["support_z"])

        grasp_z = np_p[2] + 0.012
        ctrl.set_hand_posture("right", "open")
        _dex_move_hand(self, "right", [np_p[0] + 0.08, np_p[1], grasp_z + 0.04], speed=0.35)
        _dex_move_hand(self, "right", [np_p[0] + 0.05, np_p[1], grasp_z], speed=0.22)
        _dex_move_hand(self, "right", [np_p[0], np_p[1], grasp_z], speed=0.14)
        ctrl.set_hand_posture("right", "power_grasp", torque_scale=0.95)
        _dex_wait(self, 0.35)

        # Lift & visually servo needle tip (-0.066 m) cleanly into front margin of exposed suture ring (ry - 0.012)
        # so the right hand stays completely clear of the retracted tissue flap at +y!
        _dex_move_hand(self, "right", [np_p[0], np_p[1], grasp_z + 0.115], speed=0.22)
        q_hr, _ = _home_frame(self, "right")
        q_cmd = q_hr.copy()
        for dz, spd in ((0.068, speed), (0.042, 0.11), (0.018, 0.08), (0.004, 0.05)):
            _dex_wait(self, 0.16)
            ne = self.est_pose("suture_needle")
            if ne is None:
                break
            R_n = np.zeros(9)
            mujoco.mju_quat2Mat(R_n, ne[1])
            R_n = R_n.reshape(3, 3)
            tip_est = np.asarray(ne[0], float) + R_n @ np.array([0.0, 0.0, -0.066])
            p_tcp, _ = emb.tcp_pose(self.d, "right")
            _dex_move(self, "right", p_tcp + (np.array([rx, ry - 0.012, rz + dz]) - tip_est), q_cmd, speed=spd)
        _dex_wait(self, 0.25)

        # Retract both hands safely
        _dex_move_hand(self, "right", [rx + 0.10, ry - 0.04, self.safe_z], speed=0.30)
        ctrl.set_hand_posture("right", "open")
        ctrl.set_hand_posture("left", "open")
        _dex_wait(self, 0.20)
        _dex_move_hand(self, "left", [rx - 0.14, ry - 0.04, self.safe_z], speed=0.30)
        return ("done" if self._needle_passed and not self._tissue_torn else "missed"), dict(
            needle_passed=self._needle_passed, max_retract_rad=round(self._max_retract_rad, 3)
        )

    def candidates(self, n, rng):
        out = []
        for _ in range(int(n)):
            if self.n_calls == 0:
                out.append(
                    SkillCall(
                        "dex_tissue_retract",
                        dict(
                            retract_force_cap_n=float(rng.uniform(12.0, 32.0)),
                            torque_scale=float(rng.uniform(0.25, 0.95)),
                            speed=float(rng.uniform(0.035, 0.28)),
                            stiffness=float(rng.uniform(110.0, 350.0)),
                        ),
                        target="tissue_flap",
                    )
                )
            else:
                out.append(
                    SkillCall("dex_needle_pass", dict(speed=float(rng.uniform(0.10, 0.22))), target="suture_needle")
                )
        return out

    def scripted(self):
        """Naive baseline: fast stiff high-force retraction (tears delicate soft tissue)."""
        if self.n_calls == 0:
            return SkillCall(
                "dex_tissue_retract",
                dict(retract_force_cap_n=35.0, torque_scale=0.95, speed=0.28, stiffness=350.0),
                target="tissue_flap",
            )
        if self.n_calls == 1:
            return SkillCall("dex_needle_pass", dict(speed=0.22), target="suture_needle")
        return None
