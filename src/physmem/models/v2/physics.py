"""Physics-structured features for the v2 outcome head (owner: MODEL-V2; lead request 2026-11-23 ~21:40Z).

Decision-relevant physical quantities computed from (typed-slot latent VALUES in SI) x (named skill params) x
(robot limits from the embodiment vector) x (goal geometry from the scene tokens). Each feature is a signed MARGIN
(positive = good) or a predicted physical quantity; the head derives event logits from these margins (small margin
network) and adds a gated, L2-regularized learned residual. Latent physics still enters ONLY through the typed slots
(these features read the slot values).

  grip margin        log(2 mu_grip F_grip) - log(m sqrt((g+a_lift)^2 + a_lat^2))
  payload/torque     log(min(F_max, 1.3 payload g)) - log(m (g + a))
  push force         log F_max - log(mu m g)              travel = s + v^2 / (2 mu g)  (vs goal distance)
  articulation       log|F| - log F_breakaway ; v = (|F| - 0.3 F_b)/b ; opening = v T (vs goal) ; slam speed
                     position-controlled doors/drawers: log(0.5 F_max) - log(F_b + b v) ; grip vs pull force
  insertion          (clearance + chamfer [+ search radius] - lateral error) / 0.5 mm ; jam ~ sqrt(k) v
  bulk sweep         carry = stroke + 0.6 v^2/(2 mu_b g) vs goal distance ; stall log F_max - log(mu_b M g (1+v/2) depth)
"""
from __future__ import annotations

import math

import torch

from . import spec as S

G = 9.81
K_PHYS = 48
PHYS_NAMES = ["grip_margin", "payload_margin", "log_grip_force", "lift_height", "push_force_margin",
              "push_goal_err", "push_goal_abs", "log_travel", "breakaway_margin", "open_goal_err", "open_goal_abs",
              "slam_speed", "open_grip_margin", "insert_capture", "insert_search", "jam", "sweep_goal_err",
              "sweep_goal_abs", "sweep_stall_margin", "log_mass",
              "crush_margin", "dent_margin", "overweight",
              "dex_force_margin", "dex_tweezer_crush_margin", "dex_tweezer_grip_margin",
              "dex_strip_margin", "dex_drive_margin",
              "smt_delam_margin", "wafer_bond_margin", "harness_snag_margin", "hrc_sep_margin",
              "optical_ferrule_margin", "cable_cinch_margin",
              "mems_nano_margin", "handoff_prism_margin",
              "sub10um_crystal_margin", "suture_tissue_margin",
              "sub5um_bump_margin", "rework_peel_margin",
              "viscous_blowout_margin", "sub2um_cantilever_margin",
              "sub1um_reticle_margin", "g1_wbc_crush_margin",
              "sub250nm_afm_margin", "membrane_drape_margin"]
NK = len(S.SKILLS)
SK = {n: i for i, n in enumerate(S.SKILLS)}
GOAL_T = S.ENT_TYPES.index("goal_region")
POS0 = len(S.ENT_TYPES)


def latents_si(z):
    """normalized typed-slot values (B,L) -> dict of SI tensors (clamped to the physical range |z| <= 4)."""
    z = z.clamp(-4, 4)
    out = {}
    for i, (name, tr, loc, sc, _) in enumerate(S.LATENTS):
        v = z[:, i] * sc + loc
        out[name] = torch.exp(v) if tr == "log" else v
    for k in ("friction", "grip_friction", "bulk_friction"):
        out[k] = out[k].clamp(min=0.02)
    return out


def physics_features(z, call_raw, emb, ent, ent_mask):
    """-> phi (B,K_PHYS), base_cont (B,N_CONT) raw SI physics predictions, base_mask (B,N_CONT) bool."""
    B = z.shape[0]
    lat = latents_si(z)
    o = NK
    P = lambda n: call_raw[:, o + S.P_INDEX[n]]
    H = lambda n: call_raw[:, o + S.N_PARAM + S.P_INDEX[n]] > 0.5
    sk = call_raw[:, :NK]
    is_ = lambda n: sk[:, SK[n]] > 0.5
    fmax = torch.exp(emb[:, 8 + 3]).clamp(min=1.0)
    payload = torch.exp(emb[:, 8 + 1]).clamp(min=0.05)
    vmax = emb[:, 8 + 2].clamp(min=0.05)
    m, mu, mug = lat["mass"], lat["friction"], lat["grip_friction"]
    # goal region (first goal entity), position relative to the target, metres
    gm = (ent[:, :, GOAL_T] > 0.5) & ent_mask
    gi = gm.float().argmax(1)
    goal = ent[torch.arange(B, device=z.device), gi, POS0:POS0 + 3] * 0.1 * gm.any(1, keepdim=True).float()
    gx = goal[:, 0]
    phi = torch.zeros(B, K_PHYS, device=z.device)
    base = torch.zeros(B, S.N_CONT, device=z.device)
    bmask = torch.zeros(B, S.N_CONT, dtype=torch.bool, device=z.device)
    lg = lambda x: torch.log(x.clamp(min=1e-4))

    # ---- pick / lift
    pk = is_("pick").float()
    a = torch.where(H("accel"), P("accel"), P("lift_speed").abs() / 0.25 + 0.5)
    a_lat = torch.where(H("accel") & (P("height") >= 0.05), 6.0 * P("speed").abs().clamp(max=vmax), torch.zeros_like(a))
    F = torch.where(H("grip_force"), P("grip_force").abs(), torch.where(H("suction"), 0.5 * fmax * P("suction").abs(),
                                                                       torch.zeros_like(a)))
    F = torch.minimum(F, 1.2 * fmax)
    need = m * torch.sqrt((G + a) ** 2 + a_lat ** 2)
    phi[:, 0] = pk * (lg(2 * mug * F) - lg(need))
    phi[:, 1] = pk * (lg(torch.minimum(fmax, 1.3 * payload * G)) - lg(m * (G + a)))
    phi[:, 2] = pk * torch.log1p(F) / 4
    phi[:, 3] = pk * (P("height") + P("lift_height")) / 0.1
    # ---- push / slide
    pu = is_("push").float()
    v = P("speed").abs().clamp(max=vmax)
    s = P("dist").abs() + P("distance").abs()
    slide = v ** 2 / (2 * mu * G)
    travel = s + slide
    dirn = torch.where(H("dir"), torch.sign(P("dir")) + (P("dir") == 0).float(), torch.ones_like(v))
    phi[:, 4] = pu * (lg(fmax) - lg(mu * m * G))
    err = torch.where(H("dir"), (dirn * travel - gx) / 0.015, torch.zeros_like(v))
    phi[:, 5] = pu * err
    phi[:, 6] = pu * err.abs()
    phi[:, 7] = pu * lg(travel)
    hd = (is_("push") & H("dir"))
    base[:, 0] = torch.where(hd, dirn * travel, base[:, 0])
    base[:, 6] = torch.where(hd, slide, base[:, 6])
    bmask[:, 0] |= hd
    bmask[:, 6] |= hd
    # ---- open / close (articulated)
    op = (is_("open") | is_("close")).float()
    b_, fb = lat["damping"], lat["breakaway"]
    Fo = P("force")
    synth_open = H("force") & H("duration")
    vss = ((Fo.abs() - 0.3 * fb).clamp(min=0) / b_).clamp(max=vmax)
    opening = torch.sign(Fo) * vss * P("duration")
    need_o = fb + b_ * P("speed").abs()
    phi[:, 8] = op * torch.where(synth_open, lg(Fo.abs()) - lg(fb), lg(0.5 * fmax) - lg(need_o))
    oerr = torch.where(synth_open, (opening - gx) / 0.02, torch.zeros_like(v))
    phi[:, 9] = op * oerr
    phi[:, 10] = op * oerr.abs()
    phi[:, 11] = op * torch.where(synth_open, vss / 0.25, P("speed").abs() / 0.25)
    phi[:, 12] = op * torch.where(H("grip_force"), lg(2 * mug * P("grip_force").abs()) - lg(need_o), torch.zeros_like(v))
    so = (is_("open") | is_("close")) & synth_open
    base[:, 0] = torch.where(so, opening, base[:, 0])
    base[:, 6] = torch.where(so, vss, base[:, 6])
    bmask[:, 0] |= so
    bmask[:, 6] |= so
    # ---- insert
    ins = is_("insert").float()
    c, k = lat["clearance"], lat["stiffness"]
    synth_ins = H("aim_x")
    e = torch.sqrt((lat["offset_x"] - P("aim_x")) ** 2 + (lat["offset_y"] - P("aim_y")) ** 2 + 1e-12)
    cap = c + 0.0012 * (1 - 0.6 * (v / 0.05).clamp(max=1))
    phi[:, 13] = ins * torch.where(synth_ins, (cap - e) / 5e-4, lg(c / 1e-3))
    phi[:, 14] = ins * torch.where(synth_ins, (cap + P("search_r").abs() - e) / 5e-4,
                                   lg((P("search_r").abs() + 5e-4) / (c + 1e-4)))
    phi[:, 15] = ins * (lg(torch.sqrt(k) * v * 20 / 45) + torch.where(H("compliance"), -P("compliance"), torch.zeros_like(v)))
    # ---- sweep (bulk)
    sw = is_("sweep").float()
    mub = lat["bulk_friction"]
    stroke = torch.where(H("stroke"), P("stroke").abs(), (P("x1") - P("x0")).abs())
    carry = stroke + 0.6 * v ** 2 / (2 * mub * G)
    serr = (carry - gx.abs() - 0.03) / 0.05
    phi[:, 16] = sw * serr
    phi[:, 17] = sw * serr.abs()
    depth = torch.where(H("depth"), P("depth").abs(), torch.ones_like(v))
    phi[:, 18] = sw * (lg(fmax) - lg(mub * m * G * (1 + 0.5 * v) * depth))
    phi[:, 19] = lg(m)
    # ---- r5: part force limits and the depalletize exception lane
    crush = lat["crush"]
    gf = torch.where(H("grip_force"), P("grip_force").abs(), torch.zeros_like(v))
    grips = (is_("pick") | is_("open") | is_("close")) & H("grip_force")
    phi[:, 20] = torch.where(grips, lg(crush) - lg(gf.clamp(min=0.5)), torch.zeros_like(v))      # > 0: squeeze below limit
    phi[:, 21] = torch.where(is_("insert") & H("down_force"), lg(crush) - lg(P("down_force").abs().clamp(min=0.5)),
                             torch.zeros_like(v))
    phi[:, 22] = torch.where(is_("handover"), lg(m * G) - lg(payload * G), torch.zeros_like(v))  # > 0: overweight -> flag
    # ---- r10: SOTA 2026 multi-fingered dexterous humanoid physics margins (Unitree G1 + dual Dex3-1)
    dex_f = is_("dex_ffc_insert") | is_("dex_zif_latch") | is_("dex_tissue_retract")
    f_cmd_dex = torch.where(
        is_("dex_ffc_insert"),
        P("axial_limit_n").abs(),
        torch.where(is_("dex_zif_latch"), P("press_force_n").abs(), P("retract_force_cap_n").abs()),
    )
    phi[:, 23] = torch.where(dex_f, lg(crush) - lg(f_cmd_dex.clamp(min=0.5)), torch.zeros_like(v))
    tw = is_("dex_tweezer_pick_place")
    phi[:, 24] = torch.where(tw, lg(crush) - lg(P("tactile_cap_n").abs().clamp(min=0.5)), torch.zeros_like(v))
    tau_tw = (0.075 + 0.62 * P("squeeze_alpha").clamp(0.0, 1.0)).clamp(min=0.02)
    phi[:, 25] = torch.where(tw, lg(tau_tw) - lg((0.30 * lat["stiffness"]).clamp(min=0.005)), torch.zeros_like(v))
    drv = is_("dex_driver_drive")
    t_lim = lat["torque_limit"]
    t_fl = lat["thread_friction"]
    t_cmd = torch.where(H("torque_max_nm"), P("torque_max_nm").abs(), P("torque_start_nm").abs()).clamp(min=0.01)
    phi[:, 26] = torch.where(drv, lg(t_lim) - lg(t_cmd), torch.zeros_like(v))   # > 0: below brass strip torque
    phi[:, 27] = torch.where(drv, lg(t_cmd) - lg(t_fl), torch.zeros_like(v))    # > 0: above thread frictionloss
    # ---- r12: Tier-2 2027 100um SMT solder, wafer die bond, micro-harness & ISO/TS 15066 HRC safety margins
    smt = is_("smt_micro_solder")
    phi[:, 28] = torch.where(smt, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    wfr = is_("wafer_die_bond")
    phi[:, 29] = torch.where(wfr, lg(crush) - lg(P("bond_force_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    hrn = is_("micro_harness_mate")
    phi[:, 30] = torch.where(hrn, lg(crush) - lg(P("snag_limit_n").abs().clamp(min=0.5)), torch.zeros_like(v))
    hrc = is_("hrc_safe_assemble")
    phi[:, 31] = torch.where(hrc, (P("yield_dist_m") - 0.18) / 0.08, torch.zeros_like(v))
    # ---- r13: Tier-3 2027 50um photonic active alignment & bimanual G1 cable-tie cinch margins
    opt = is_("micro_optical_align")
    phi[:, 32] = torch.where(opt, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    cin = is_("dex_cable_cinch")
    phi[:, 33] = torch.where(cin, lg(crush) - lg(P("cinch_limit_n").abs().clamp(min=0.5)), torch.zeros_like(v))
    # ---- r14: Tier-4 2027 25um drift-compensated MEMS & bimanual G1 tactile handoff margins
    mems = is_("nano_piezo_align")
    phi[:, 34] = torch.where(mems, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    hnd = is_("dex_tactile_handoff")
    phi[:, 35] = torch.where(hnd, lg(crush) - lg(P("handoff_limit_n").abs().clamp(min=0.5)), torch.zeros_like(v))
    # ---- r15: Tier-5 2027 10um thermal-shock nanomanipulation & surgical suture tension margins
    s10 = is_("sub10um_thermal_shock")
    phi[:, 36] = torch.where(s10, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    sut = is_("dex_suture_tension")
    phi[:, 37] = torch.where(sut, lg(crush) - lg(P("suture_limit_n").abs().clamp(min=0.5)), torch.zeros_like(v))
    # ---- r16: Tier-6 2027 5um wafer probe-card & bimanual G1 thermal+tweezer PCB rework margins
    s5 = is_("sub5um_probe_card")
    phi[:, 38] = torch.where(s5, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    rwk = is_("dex_bimanual_rework")
    phi[:, 39] = torch.where(rwk, lg(crush) - lg(P("extract_limit_n").abs().clamp(min=0.5)), torch.zeros_like(v))
    # ---- r17: Tier-7 2027 non-Newtonian viscous dispense & 2um piezo flexure margins
    vis = is_("viscous_dispense")
    phi[:, 40] = torch.where(vis, lg(crush) - lg(P("dispense_pressure_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    s2 = is_("sub2um_flexure")
    phi[:, 41] = torch.where(s2, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    # ---- r18: Tier-8 2027 800nm optical lithography & floating-base Unitree G1 WBC loco-manipulation margins
    s1 = is_("sub1um_litho_align")
    phi[:, 42] = torch.where(s1, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.2)), torch.zeros_like(v))
    g1w = is_("g1_wbc_loco_manip")
    phi[:, 43] = torch.where(g1w, lg(crush) - lg(P("f_cap").abs().clamp(min=1.0)), torch.zeros_like(v))
    # ---- r19: Tier-9 2027 250nm AFM tip lock & bimanual compliant membrane alignment margins
    afm = is_("sub250nm_afm_lock")
    phi[:, 44] = torch.where(afm, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.15)), torch.zeros_like(v))
    drp = is_("dex_membrane_drape")
    phi[:, 45] = torch.where(drp, lg(crush) - lg(P("drape_limit_n").abs().clamp(min=0.5)), torch.zeros_like(v))
    # ---- r20: Tier-10 2027 100nm quantum optical-cavity lock & coordinated dual-arm handover margins
    qnt = is_("sub100nm_quantum_lock")
    phi[:, 46] = torch.where(qnt, lg(crush) - lg(P("press_force_n").abs().clamp(min=0.15)), torch.zeros_like(v))
    dho = is_("dex_dual_handover")
    phi[:, 47] = torch.where(dho, lg(crush) - lg(P("handover_limit_n").abs().clamp(min=0.5)), torch.zeros_like(v))
    return phi.clamp(-10, 10), base, bmask
