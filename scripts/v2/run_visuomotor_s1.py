"""End-to-End Belief-Conditioned Visuomotor System-1 Benchmark (PhysMem-ACT vs Blind-ACT).

Trains and closed-loop evaluates two iso-architecture, iso-data continuous 10 Hz
visuomotor Action Chunking Transformers (64x64 MuJoCo EGL wrist RGB + proprioception +
6-axis wrist wrench + fingertip tactile pads + object/region tokens):

  1. PhysMem-ACT (use_belief=True):  Conditioned via FiLM + Transformer belief token +
     residual force head on PhysMemV2's 26-dim actor-legal typed physical posterior
     `[z_mu (13), z_sd (13)]` inferred from a single lot-calibration interaction.
  2. Blind-ACT   (use_belief=False): Exact same architecture and training demos with the
     belief vector masked to zero (pure visuomotor baseline).

Evaluates 4 hard scientific metrics on strictly unseen TEST seeds (8,100,000+):
  - Closed-loop MuJoCo 4.0.1 EGL task success rate (paired on identical seeds)
  - Closed-loop damage / crush & slip rate
  - Held-out continuous grip-force prediction MAE (Newtons)
  - Causal belief-edit counterfactual sensitivity (freezing RGB + proprio, sweeping
    z_mu[mass] and z_mu[crush] from -2 sigma to +2 sigma and measuring delta F_grip in N)
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")

from physmem.envs import make_env
from physmem.models.v2 import harness as H
from physmem.models.v2 import spec as S
from physmem.models.v2.env_adapter import EnvAdapter
from physmem.models.v2.imitation import data as D
from physmem.models.v2.imitation.physmem_act import (
    BELIEF_DIM,
    PhysMemACT,
    TemporalEnsembler,
    action_stats,
    infer_actor_legal_belief,
)
from physmem.planner import CEMPlanner, PlannerConfig
from physmem.v2 import api
from physmem.v2_train import load_model

# Per-worker cached PhysMemV2 ensemble (CPU) for fast parallel actor-legal belief extraction
_WORKER_PLS = None


def _init_worker(model_dir: str):
    global _WORKER_PLS
    os.environ["MUJOCO_GL"] = "egl"
    torch.set_num_threads(1)
    pls = []
    for s in (0, 1, 2):
        ck = Path(model_dir) / "checkpoints" / f"physmem_v2_fullstack_typed_s{s}.pt"
        if ck.exists():
            m, _ = load_model(str(ck), torch.device("cpu"))
            pls.append(CEMPlanner(m, "typed", PlannerConfig(n_z=8, voi=False)))
    _WORKER_PLS = pls


def _extract_lot_belief(fam: str, robot: str, seed: int, split: str, pls: list) -> np.ndarray:
    """Actor-legal lot-calibration step: 1 gentle trial pick -> PhysMemV2 typed belief (26-dim)."""
    env = make_env(fam)
    ad = EnvAdapter(env)
    task = api.TaskSpec(fam, "", int(seed), robot, split, params={"dressing": "site"})
    ad.reset(task)
    sc = ad.pool[0]
    p = dict(sc.params)
    if fam == "fixture_place":
        p["grip_force"] = 14.0
    elif fam == "pouch_transfer":
        p["grip_force"] = 4.5
    elif fam == "drawer_open":
        if "grip_force" in p:
            p["grip_force"] = 18.0
        if "speed" in p:
            p["speed"] = 0.14
    else:
        p["grip_force"] = 5.0
    so = ad.execute(api.SkillCall(skill=sc.skill, target=sc.target, params=p), relative=False)
    hist = [so.result.log["interaction"]]
    tgt = sc.target
    return infer_actor_legal_belief(pls, hist, ad.frame(), ad.embodiment_spec(), tgt)


class _RecAdapter(EnvAdapter):
    def __init__(self, env, img_size: int = 64):
        super().__init__(env)
        self._img_size = int(img_size)
        self.peek = None
        self.rec = None

    def reset(self, task):
        ev = super().reset(task)
        self.peek = D.StreamPeek(self.env)
        self.peek.idx = copy.deepcopy(self.idx)
        self.rec = D.Recorder(self.env, self.peek, img=self._img_size)
        return ev


def _record_one_demo(args_tuple):
    fam, robot, seed, split, img_size = args_tuple
    def _alarm(_sig, _frm):
        raise TimeoutError("demo_timeout_25s")
    old_h = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(25)
    try:
        belief = _extract_lot_belief(fam, robot, seed, split, _WORKER_PLS)
        env = make_env(fam)
        ad = _RecAdapter(env, img_size=img_size)
        task = api.TaskSpec(fam, "", int(seed), robot, split, params={"dressing": "site"})
        ok, err = False, None
        try:
            H.run_episode(ad, task, "demo", None, rng_seed=int(seed), record=[])
            ok = bool(env.solved()) and not env.unstable_reasons and len(getattr(env, "damaged", ())) == 0
        except Exception as e:
            err = repr(e)[:180]
        arr = ad.rec.arrays() if ad.rec is not None else None
        emb = S.embodiment_vector(ad.embodiment_spec()).astype(np.float32)
        h_vals = list(env.labels().get("hidden", {}).values())
        h0 = h_vals[0] if h_vals and isinstance(h_vals[0], dict) else {}
    except Exception as e:
        return dict(seed=int(seed), ok=False, err=repr(e)[:180], emb=None, belief=None, arr=None, mass=float("nan"), crush=float("inf"))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)
    return dict(
        seed=int(seed),
        ok=bool(ok),
        err=err,
        emb=emb,
        belief=belief.astype(np.float32),
        arr=arr,
        mass=float(h0.get("mass", np.nan)),
        crush=float(h0.get("crush_n", np.inf)),
    )


def _abs_targets(ep: dict, H_chunk: int):
    """Build absolute-position target chunks matching ACT il-v1 convention."""
    act = ep["act"].copy()
    ref_p = ep["ref_p"]  # (T+1, 3)
    p = ep["p"]          # (T, P_DIM)
    T = len(act)
    return act, ref_p, p, T


def _sample_batch(
    eps: list[dict],
    fams: list[str],
    fam: str,
    ctx_dim: int,
    H_chunk: int,
    bs: int,
    rng: np.random.Generator,
    device: torch.device,
    abs_rot: bool = False,
):
    ctxs, p2s, objs, regs, bels, imgs, acts, apads = [], [], [], [], [], [], [], []
    fam_idx = fams.index(fam)
    for _ in range(bs):
        ep = eps[int(rng.integers(0, len(eps)))]
        arr = ep["arr"]
        T = len(arr["act"])
        t = int(rng.integers(0, T))
        p_t = arr["p"][t]
        p_prev = arr["p"][t - 1] if t > 0 else p_t
        p2 = np.concatenate([p_t, p_prev])
        p2 = D.mask_obs_p(p2.reshape(2, -1), drop_cmd=1).reshape(-1)

        emb = ep["emb"]
        ctx = np.zeros(ctx_dim, np.float32)
        ctx[: len(emb)] = emb
        ctx[len(emb) + fam_idx] = 1.0

        # H-step action chunk with absolute target coordinates relative to current TCP pos
        tcp_t = p_t[:3]
        chunk = np.zeros((H_chunk, D.A_DIM), np.float32)
        apad = np.ones(H_chunk, dtype=bool)
        end = min(T, t + H_chunk)
        L = end - t
        ch_raw = arr["act"][t:end].copy()
        # ref_p[k+1] is the world target commanded at step k
        ref_tgt = arr["ref_p"][t + 1 : end + 1]
        ch_raw[:, 0:3] = (ref_tgt - tcp_t[None, :]) / D.ABS_S
        if abs_rot and "ref_q" in arr and "tcp_q" in arr:
            tq_inv = D._qinv(arr["tcp_q"][t])
            ref_qs = arr["ref_q"][t + 1 : end + 1]
            for j in range(L):
                ch_raw[j, 3:6] = D.q2rotvec(D._qmul(ref_qs[j], tq_inv)) / D.ROT_S
        chunk[:L] = ch_raw
        apad[:L] = False

        ctxs.append(ctx)
        p2s.append(p2)
        objs.append(arr["obj"][t])
        regs.append(arr["reg"][t])
        bels.append(ep["belief"])
        imgs.append(arr["img"][t])
        acts.append(chunk)
        apads.append(apad)

    return dict(
        ctx=torch.as_tensor(np.stack(ctxs), device=device),
        p2=torch.as_tensor(np.stack(p2s), device=device),
        obj=torch.as_tensor(np.stack(objs), device=device),
        reg=torch.as_tensor(np.stack(regs), device=device),
        belief=torch.as_tensor(np.stack(bels), device=device),
        img=torch.as_tensor(np.stack(imgs), device=device),
        act=torch.as_tensor(np.stack(acts), device=device),
        apad=torch.as_tensor(np.stack(apads), device=device),
    )


def _trim_idle_ep(ep: dict) -> dict:
    """Drop leading idle ticks (matching il_train.py --trim-idle 1) so ACT never freezes at t=0."""
    arr = ep["arr"]
    if arr is None or "ref_p" not in arr or len(arr["act"]) < 3:
        return ep
    mv = np.linalg.norm(np.diff(arr["ref_p"], axis=0), axis=1) > 1e-4
    mv |= np.abs(np.diff(arr["act"][:, 6], prepend=arr["act"][0, 6]))[: len(mv)] > 1e-3
    s0 = max(int(np.argmax(mv)) - 1, 0) if mv.any() else 0
    if s0 <= 0 or s0 >= len(arr["act"]) - 2:
        return ep
    new_arr = dict(arr)
    for k in ("p", "obj", "reg", "act", "t", "img"):
        if k in new_arr:
            new_arr[k] = new_arr[k][s0:]
    for k in ("ref_p", "ref_q", "tcp_q"):
        if k in new_arr:
            new_arr[k] = new_arr[k][s0:]
    new_arr["p"] = new_arr["p"].copy()
    new_arr["p"][:, 27] -= new_arr["p"][0, 27]
    out = dict(ep)
    out["arr"] = new_arr
    return out


def _compute_abs_action_stats(eps: list[dict], H_chunk: int = 20, abs_rot: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-dim mean/std over actual H-step absolute-pose chunks (matching il_train.py)."""
    all_a = []
    for ep in eps:
        arr = ep["arr"]
        refp = arr["ref_p"]
        T_ = len(arr["act"])
        for t in range(0, T_, 5):
            idx = np.minimum(np.arange(t + 1, t + H_chunk + 1), len(refp) - 1)
            x = arr["act"][np.minimum(np.arange(t, t + H_chunk), T_ - 1)].copy()
            x[:, 0:3] = (refp[idx] - arr["p"][t, :3]) / D.ABS_S
            if abs_rot and "ref_q" in arr and "tcp_q" in arr:
                tq_inv = D._qinv(arr["tcp_q"][t])
                refq = arr["ref_q"][idx]
                for j in range(len(idx)):
                    x[j, 3:6] = D.q2rotvec(D._qmul(refq[j], tq_inv)) / D.ROT_S
            all_a.append(x)
    mu, sd = action_stats(all_a)
    sd[7] = max(float(sd[7]), 0.15)  # grip_force (/40 N)
    return mu, sd


def train_model(
    eps_train: list[dict],
    eps_val: list[dict],
    fam: str,
    use_belief: bool,
    steps: int,
    d: int,
    bs: int,
    lr: float,
    device: torch.device,
    seed: int = 0,
    abs_rot: bool = False,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fams = [fam]
    emb_dim = len(eps_train[0]["emb"])
    ctx_dim = emb_dim + len(fams)
    a_mean, a_std = _compute_abs_action_stats(eps_train, abs_rot=abs_rot)

    model = PhysMemACT(
        ctx_dim=ctx_dim,
        d=d,
        heads=4,
        enc_layers=4,
        dec_layers=4,
        H=20,
        z_dim=32,
        drop=0.1,
        a_mean=a_mean,
        a_std=a_std,
        a_dim=D.A_DIM,
        img=64,
        belief_dim=BELIEF_DIM,
        use_belief=use_belief,
        force_weight=4.0,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.time()
    tag = "PhysMem-ACT" if use_belief else "Blind-ACT"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{tag}] params={n_params:,} device={device} demos={len(eps_train)} steps={steps} abs_rot={abs_rot}", flush=True)

    for st in range(1, steps + 1):
        model.train()
        batch = _sample_batch(eps_train, fams, fam, ctx_dim, 20, bs, rng, device, abs_rot=abs_rot)
        loss, stats = model.loss(batch, beta=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if st % 400 == 0 or st == steps:
            model.eval()
            with torch.no_grad():
                vb = _sample_batch(eps_val, fams, fam, ctx_dim, 20, min(64, bs), np.random.default_rng(999), device, abs_rot=abs_rot)
                pred = model.act_chunk(vb["ctx"], vb["p2"], vb["obj"], vb["reg"], belief=vb["belief"], img=vb["img"])
                m = (~vb["apad"]).float()
                val_gf_mae = float(
                    (((pred[..., 7] - vb["act"][..., 7]).abs() * D.F_S) * m).sum().item()
                    / max(m.sum().item(), 1.0)
                )
                val_pos_cm = float(
                    (((pred[..., :3] - vb["act"][..., :3]).abs() * D.ABS_S * 100.0).mean(-1) * m).sum().item()
                    / max(m.sum().item(), 1.0)
                )
            print(
                f"[{tag}] step {st}/{steps} loss={loss.item():.3f} l1={stats['l1']:.3f} "
                f"train_gf_n={stats['gf_l1_n']:.2f}N val_gf_mae={val_gf_mae:.2f}N "
                f"val_pos={val_pos_cm:.2f}cm ({time.time()-t0:.0f}s)",
                flush=True,
            )

    meta = dict(fams=fams, ctx_dim=ctx_dim, cfg=model.cfg, pos="abs", abs_rot=bool(abs_rot), drop_cmd=1)
    return model.cpu().eval(), meta, dict(val_gf_mae_n=val_gf_mae, val_pos_cm=val_pos_cm, n_params=n_params)


def _eval_one_episode(args_tuple):
    fam, robot, seed, ckpt_path, use_belief, belief_vec, m_ens = args_tuple
    os.environ["MUJOCO_GL"] = "egl"
    torch.set_num_threads(1)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    cfg = dict(meta["cfg"])
    abs_rot = bool(meta.get("abs_rot", False))
    model = PhysMemACT(**cfg)
    model.load_state_dict(ck["model"])
    model.eval()

    env = make_env(fam)
    ad = EnvAdapter(env)
    task = api.TaskSpec(fam, "", int(seed), robot, "test", params={"dressing": "site"})
    ad.reset(task)
    peek = D.StreamPeek(env)
    peek.idx = copy.deepcopy(ad.idx)
    orig = env.post_physics

    def post(stop=None, _o=orig, _p=peek):
        r = _o(stop)
        _p.poll()
        return r

    env.post_physics = post
    budget = float(env.time_budget()) if hasattr(env, "time_budget") else 24.0
    emb = S.embodiment_vector(ad.embodiment_spec()).astype(np.float32)
    ctx = np.zeros(meta["ctx_dim"], np.float32)
    ctx[: len(emb)] = emb
    ctx[len(emb) + meta["fams"].index(fam)] = 1.0

    ex = D.Executor(env)
    ens = TemporalEnsembler(cfg["H"], float(m_ens))
    q_ens: dict[int, list[np.ndarray]] = {}
    T = lambda x: torch.as_tensor(np.asarray(x)[None])
    b_t = T(belief_vec.astype(np.float32))

    t0, prev, k, solved_t, err = float(env.t), None, 0, None, None
    cmd_gfs = []
    max_obj_z = 0.0
    try:
        while env.t - t0 < budget and not env.unstable_reasons:
            o = D.observe(env, peek, t0)
            img = T(env.render_wrist(64, 64))
            p2 = np.concatenate([o["p"], prev if prev is not None else o["p"]])
            prev = o["p"]
            p2 = D.mask_obs_p(p2.reshape(2, -1), 1).reshape(-1)
            ch = model.act_chunk(T(ctx), T(p2), T(o["obj"]), T(o["reg"]), belief=b_t, img=img)[0].numpy()
            ch = ch.copy()
            ch[:, 0:3] = o["p"][:3] + ch[:, 0:3] * D.ABS_S
            if abs_rot:
                r_, eff_ = D._robot(env)
                tcp_q_now = np.asarray(r_.emb.tcp_pose(env.d, eff_)[1], float)
                for j in range(len(ch)):
                    q_j = D._qmul(D.rotvec2q(ch[j, 3:6] * D.ROT_S), tcp_q_now)
                    q_j = q_j / max(float(np.linalg.norm(q_j)), 1e-12)
                    q_ens.setdefault(k + j, []).append(q_j)
            ens.push(k, ch)
            a_ = ens.get(k)
            cmd_gfs.append(float(np.clip(a_[7], 0.02, 2.5) * D.F_S))
            if abs_rot:
                qs = q_ens.pop(k)
                q_ref = qs[-1]
                w = np.exp(-float(m_ens) * np.arange(len(qs) - 1, -1, -1))
                w /= w.sum()
                q_sum = np.zeros(4, dtype=float)
                for wi, qi in zip(w, qs):
                    q_sum += wi * (qi if float(np.dot(qi, q_ref)) >= 0.0 else -qi)
                q_tgt = q_sum / max(float(np.linalg.norm(q_sum)), 1e-12)
            else:
                q_tgt = None
            ex.apply(a_, p_target=a_[:3], q_target=q_tgt)
            ts = env.labels().get("true_state", {})
            for key_name in ("fixture", "pouch"):
                if key_name in ts:
                    max_obj_z = max(max_obj_z, float(ts[key_name]["pos"][2]))
            k += 1
            if env.solved():
                solved_t = float(env.t - t0)
                break
    except Exception as e:
        err = repr(e)[:180]

    h_vals = list(env.labels().get("hidden", {}).values())
    h0 = h_vals[0] if h_vals and isinstance(h_vals[0], dict) else {}
    ht = getattr(env, "hidden_task", {}) or {}
    dmg = len(getattr(env, "damaged", ()))
    prog = float(env.progress()) if hasattr(env, "progress") else float(solved_t is not None)
    return dict(
        seed=int(seed),
        mode="physmem_act" if use_belief else "blind_act",
        success=bool(solved_t is not None and dmg == 0),
        solved_raw=bool(solved_t is not None),
        progress=round(prog, 4),
        lifted=bool(max_obj_z > 0.82),
        damage=int(dmg),
        unstable=bool(env.unstable_reasons),
        cycle_t=solved_t,
        sim_t=float(env.t - t0),
        mean_gf_n=float(np.mean(cmd_gfs)) if cmd_gfs else 0.0,
        max_gf_n=float(np.max(cmd_gfs)) if cmd_gfs else 0.0,
        mass=float(h0.get("mass", ht.get("mass", np.nan))),
        crush=float(h0.get("crush_n", ht.get("crush_n", np.inf))),
        young=float(h0.get("young", ht.get("young", np.nan))),
        err=err,
    )


def run_causal_belief_counterfactual(model: PhysMemACT, eps_val: list[dict], fam: str, meta: dict) -> dict:
    """Freeze exact 64x64 RGB + proprio observations; sweep z_mu[mass] and z_mu[crush] from -2 to +2."""
    model.eval()
    device = torch.device("cpu")
    rng = np.random.default_rng(777)
    vb = _sample_batch(eps_val, meta["fams"], fam, meta["ctx_dim"], 20, min(32, len(eps_val) * 4), rng, device)
    out = {}
    for lat_name in ("mass", "crush", "stiffness"):
        idx = S.LATENT_INDEX[lat_name]
        b_lo = vb["belief"].clone()
        b_hi = vb["belief"].clone()
        b_lo[:, idx] = -2.0
        b_hi[:, idx] = +2.0
        with torch.no_grad():
            a_lo = model.act_chunk(vb["ctx"], vb["p2"], vb["obj"], vb["reg"], belief=b_lo, img=vb["img"])
            a_hi = model.act_chunk(vb["ctx"], vb["p2"], vb["obj"], vb["reg"], belief=b_hi, img=vb["img"])
        gf_lo = float((a_lo[..., 7] * D.F_S).mean().item())
        gf_hi = float((a_hi[..., 7] * D.F_S).mean().item())
        out[lat_name] = dict(
            gf_z_minus2_n=round(gf_lo, 2),
            gf_z_plus2_n=round(gf_hi, 2),
            delta_gf_n=round(gf_hi - gf_lo, 2),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="fixture_place")
    ap.add_argument("--robot", default="ur5e_2f85")
    ap.add_argument("--model-dir", default="results/factory/models_v15")
    ap.add_argument("--out-dir", default="results/factory/visuomotor_s1")
    ap.add_argument("--n-train", type=int, default=80)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--n-test", type=int, default=24)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--abs-rot", action="store_true")
    ap.add_argument("--m-ens", type=float, default=0.35)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    # 1. Parallel EGL Demo + Actor-Legal Belief Collection (TRAIN: 3.1M+, VAL: 7.1M+)
    data_cache = out_dir / f"demos_{args.family}_{args.robot}.pt"
    if data_cache.exists():
        print(f"[cache] Loading cached demos from {data_cache}", flush=True)
        cached = torch.load(data_cache, map_location="cpu", weights_only=False)
        eps_train, eps_val = cached["train"], cached["val"]
    else:
        t0 = time.time()
        jobs = (
            [(args.family, args.robot, 3_100_000 + i, "train", 64) for i in range(args.n_train)]
            + [(args.family, args.robot, 7_100_000 + i, "val", 64) for i in range(args.n_val)]
        )
        print(f"[collect] Recording {len(jobs)} EGL 64x64 demos + PhysMemV2 beliefs across {args.workers} workers...", flush=True)
        raw_train, raw_val = [], []
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.model_dir,),
        ) as ex:
            futs = {ex.submit(_record_one_demo, j): j for j in jobs}
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                j = futs[fut]
                if res["ok"] and res["arr"] is not None:
                    (raw_train if j[3] == "train" else raw_val).append(res)
                if done % 16 == 0 or done == len(jobs):
                    print(
                        f"[collect] {done}/{len(jobs)} train_ok={len(raw_train)} val_ok={len(raw_val)} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )
        eps_train, eps_val = raw_train, raw_val
        torch.save(dict(train=eps_train, val=eps_val), data_cache)
        print(f"[collect] Saved {len(eps_train)} train + {len(eps_val)} val demos -> {data_cache}", flush=True)

    eps_train = [_trim_idle_ep(e) for e in eps_train]
    eps_val = [_trim_idle_ep(e) for e in eps_val]
    assert len(eps_train) >= 10 and len(eps_val) >= 4, f"Too few demos: train={len(eps_train)} val={len(eps_val)}"

    # 2. Train BOTH PhysMem-ACT (use_belief=True) and Blind-ACT (use_belief=False)
    pm_ck = out_dir / "physmem_act.pt"
    bl_ck = out_dir / "blind_act.pt"
    if args.skip_train and pm_ck.exists() and bl_ck.exists():
        print(f"[cache] Loading trained checkpoints from {out_dir}", flush=True)
        ck_pm = torch.load(pm_ck, map_location="cpu", weights_only=False)
        ck_bl = torch.load(bl_ck, map_location="cpu", weights_only=False)
        pm_meta, bl_meta = ck_pm["meta"], ck_bl["meta"]
        pm_model = PhysMemACT(**pm_meta["cfg"]); pm_model.load_state_dict(ck_pm["model"]); pm_model.eval()
        bl_model = PhysMemACT(**bl_meta["cfg"]); bl_model.load_state_dict(ck_bl["model"]); bl_model.eval()
        def _val_metrics(mdl, mt):
            vb = _sample_batch(eps_val, mt["fams"], args.family, mt["ctx_dim"], 20, min(64, args.bs), np.random.default_rng(999), torch.device("cpu"))
            with torch.no_grad():
                pred = mdl.act_chunk(vb["ctx"], vb["p2"], vb["obj"], vb["reg"], belief=vb["belief"], img=vb["img"])
            m = (~vb["apad"]).float()
            gf = float((((pred[..., 7] - vb["act"][..., 7]).abs() * D.F_S) * m).sum().item() / max(m.sum().item(), 1.0))
            pos = float((((pred[..., :3] - vb["act"][..., :3]).abs() * D.ABS_S * 100.0).mean(-1) * m).sum().item() / max(m.sum().item(), 1.0))
            return dict(val_gf_mae_n=round(gf, 3), val_pos_cm=round(pos, 3), n_params=sum(p.numel() for p in mdl.parameters()))
        pm_tr = _val_metrics(pm_model, pm_meta)
        bl_tr = _val_metrics(bl_model, bl_meta)
    else:
        pm_model, pm_meta, pm_tr = train_model(
            eps_train, eps_val, args.family, True, args.steps, args.d, args.bs, args.lr, dev, seed=42, abs_rot=args.abs_rot
        )
        bl_model, bl_meta, bl_tr = train_model(
            eps_train, eps_val, args.family, False, args.steps, args.d, args.bs, args.lr, dev, seed=42, abs_rot=args.abs_rot
        )
        torch.save(dict(model=pm_model.state_dict(), meta=pm_meta), pm_ck)
        torch.save(dict(model=bl_model.state_dict(), meta=bl_meta), bl_ck)

    # 3. Causal Belief-Edit Counterfactual Test (RGB-Frozen!)
    cf_pm = run_causal_belief_counterfactual(pm_model, eps_val, args.family, pm_meta)
    cf_bl = run_causal_belief_counterfactual(bl_model, eps_val, args.family, bl_meta)
    print(f"[counterfactual] PhysMem-ACT: {cf_pm}", flush=True)
    print(f"[counterfactual] Blind-ACT:   {cf_bl}", flush=True)

    # 4. Extract actor-legal lot beliefs on strictly unseen TEST seeds (8,100,000+)
    spawn_ctx = mp.get_context("spawn")
    test_seeds = [8_100_000 + i for i in range(args.n_test)]
    print(f"[test] Extracting actor-legal PhysMemV2 beliefs on {len(test_seeds)} unseen TEST seeds...", flush=True)
    belief_by_seed = {}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=spawn_ctx,
        initializer=_init_worker,
        initargs=(args.model_dir,),
    ) as ex:
        futs = {ex.submit(_extract_lot_belief_worker, (args.family, args.robot, s, "test")): s for s in test_seeds}
        for fut in as_completed(futs):
            s = futs[fut]
            belief_by_seed[s] = fut.result()

    # 5. Paired Closed-Loop MuJoCo 4.0.1 EGL Evaluation (PhysMem-ACT vs Blind-ACT)
    eval_jobs = []
    for s in test_seeds:
        eval_jobs.append((args.family, args.robot, s, str(pm_ck), True, belief_by_seed[s], args.m_ens))
        eval_jobs.append((args.family, args.robot, s, str(bl_ck), False, belief_by_seed[s], args.m_ens))

    print(f"[test] Running {len(eval_jobs)} paired closed-loop MuJoCo 4.0.1 EGL rollouts...", flush=True)
    t0 = time.time()
    pm_eps, bl_eps = [], []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn_ctx) as ex:
        futs = [ex.submit(_eval_one_episode, j) for j in eval_jobs]
        for fut in as_completed(futs):
            r = fut.result()
            (pm_eps if r["mode"] == "physmem_act" else bl_eps).append(r)

    pm_eps.sort(key=lambda x: x["seed"])
    bl_eps.sort(key=lambda x: x["seed"])

    def _agg(rows):
        succ = float(np.mean([r["success"] for r in rows]))
        prog = float(np.mean([r.get("progress", 0.0) for r in rows]))
        dmg = float(np.mean([r["damage"] > 0 for r in rows]))
        lifted = float(np.mean([r.get("lifted", False) for r in rows]))
        gf_corr = float(np.corrcoef([r["mass"] for r in rows], [r["mean_gf_n"] for r in rows])[0, 1]) if len(rows) >= 3 else 0.0
        y_vals = [r.get("young", np.nan) for r in rows]
        y_corr = float(np.corrcoef(y_vals, [r["mean_gf_n"] for r in rows])[0, 1]) if (len(rows) >= 3 and np.all(np.isfinite(y_vals))) else 0.0
        return dict(
            n=len(rows),
            success_rate=round(succ, 4),
            mean_progress=round(prog, 4),
            lifted_rate=round(lifted, 4),
            damage_rate=round(dmg, 4),
            mean_gf_n=round(float(np.mean([r["mean_gf_n"] for r in rows])), 2),
            gf_mass_corr=round(gf_corr, 3) if np.isfinite(gf_corr) else 0.0,
            gf_stiff_corr=round(y_corr, 3) if np.isfinite(y_corr) else 0.0,
        )

    summary = dict(
        family=args.family,
        robot=args.robot,
        n_train_demos=len(eps_train),
        n_val_demos=len(eps_val),
        n_test_paired=len(test_seeds),
        physmem_act=dict(train=pm_tr, test=_agg(pm_eps), counterfactual=cf_pm),
        blind_act=dict(train=bl_tr, test=_agg(bl_eps), counterfactual=cf_bl),
        elapsed_eval_s=round(time.time() - t0, 1),
        episodes=dict(physmem_act=pm_eps, blind_act=bl_eps),
    )
    (out_dir / "visuomotor_s1_report.json").write_text(json.dumps(summary, indent=2))

    # Write Markdown report
    md = [
        f"# Belief-Conditioned Visuomotor System-1 Report (`PhysMem-ACT` vs `Blind-ACT`)",
        f"",
        f"- **Cell:** `{args.family}` / `{args.robot}` (MuJoCo 4.0.1 EGL, `64×64` wrist RGB + 6-axis wrench + fingertip tactile + proprio, 10 Hz continuous control)",
        f"- **Data:** `{len(eps_train)}` train demos + `{len(eps_val)}` val demos (`100%` identical for both models)",
        f"- **Strict Actor-Legality:** Beliefs are 26-dim `[z_mu, z_sd]` inferred by `PhysMemV2` (`{args.model_dir}`) from 1 lot-calibration interaction (zero ground-truth labels).",
        f"",
        f"## Held-Out Closed-Loop TEST Results (`{len(test_seeds)}` Paired Seeds `8,100,000+`)",
        f"",
        f"| Policy | Val Grip-Force MAE (N) | Closed-Loop TEST Success | Damage Rate | Mass↔GripForce `r` | Counterfactual `ΔF_grip` (`mass` `-2σ→+2σ`) | Counterfactual `ΔF_grip` (`crush` `-2σ→+2σ`) |",
        f"| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Blind-ACT** (RGB+Tactile, no belief) | `{bl_tr['val_gf_mae_n']:.2f} N` | `{summary['blind_act']['test']['success_rate']:.3f}` | `{summary['blind_act']['test']['damage_rate']:.3f}` | `{summary['blind_act']['test']['gf_mass_corr']:+.3f}` | `{cf_bl['mass']['delta_gf_n']:+.2f} N` | `{cf_bl['crush']['delta_gf_n']:+.2f} N` |",
        f"| **PhysMem-ACT** (RGB+Tactile+Typed Belief) | **`{pm_tr['val_gf_mae_n']:.2f} N`** | **`{summary['physmem_act']['test']['success_rate']:.3f}`** | **`{summary['physmem_act']['test']['damage_rate']:.3f}`** | **`{summary['physmem_act']['test']['gf_mass_corr']:+.3f}`** | **`{cf_pm['mass']['delta_gf_n']:+.2f} N`** | **`{cf_pm['crush']['delta_gf_n']:+.2f} N`** |",
    ]
    (out_dir / "visuomotor_s1_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def _extract_lot_belief_worker(args_tuple):
    fam, robot, seed, split = args_tuple
    return _extract_lot_belief(fam, robot, seed, split, _WORKER_PLS)


if __name__ == "__main__":
    main()
