"""PhysMem-ACT: Belief-Conditioned End-to-End Raw-Pixel RGB + Tactile Visuomotor System-1 Policy.

Bridges slow (~0.3 Hz) typed physical world-model inference (`PhysMemV2` precision-fused
typed latent posterior `(z_mu, z_sd)` over SI physical properties) with fast (10 Hz)
end-to-end continuous visuomotor action chunking (`ACT` with 64x64 wrist-camera RGB +
proprioception + 6-axis wrist wrench + fingertip tactile pads).

Architecture:
  1. FiLM-Conditioned Visual CNN: 64x64x3 wrist RGB -> 4 spatial tokens (2x2), with
     Feature-wise Linear Modulation (FiLM) layers conditioned on `PhysMemV2`'s 26-dim
     actor-legal typed belief `[z_mu (13), z_sd (13)]`.
  2. Typed Belief Transformer Token: Dedicated physical-memory token injected into the
     ACT Transformer encoder alongside `[ctx, prop(t, t-1), z_cvae, belief, obj, reg, img]`.
  3. Physics-Weighted Action Head: Predicts H-step continuous chunks `(A_DIM = 20)`:
     absolute/delta TCP pose, gripper closure, grip-force setpoint (`a[7]`), controller mode
     logits (`a[8:12]`), contact guard threshold (`a[12]`), axis (`a[13:16]`), log impedance
     stiffness (`a[16]`), and 3D force target (`a[17:20]`), with 3x L1 emphasis on force &
     impedance dimensions so subtle hidden-physics shifts (`crush`, `mass`, `stiffness`)
     translate into crisp Newton-level closed-loop control modulation.

Strictly actor-legal:
  - Beliefs are inferred exclusively via `PhysMemV2` forward passes on actor-legal
    interaction history (never `env.labels()` or `entity.hidden`).
  - Supports `use_belief=False` (identical architecture with belief vector zeroed) for
    exact iso-parameter, iso-data ablation (`PhysMem-ACT` vs `Blind-ACT`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import spec as S
from . import data as D
from .act import MODE_SL, TemporalEnsembler, action_stats, cont_dims

BELIEF_DIM = 2 * len(S.LATENTS)  # [z_mu (N_LATENT), z_sd (N_LATENT)] = 26
FORCE_DIMS = (7, 12, 16, 17, 18, 19)  # grip_force, guard_thresh, log_stiff, force_target(3)


class _FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation (zero-initialized residual identity)."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.proj(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + gamma.clamp(-1.5, 1.5)) + beta


class BeliefFiLMCNN(nn.Module):
    """Lightweight 64x64 wrist-camera RGB encoder modulated by PhysMemV2 typed belief."""

    def __init__(self, d: int, belief_dim: int = BELIEF_DIM):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2)
        self.c2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.film2 = _FiLMBlock(64, belief_dim)
        self.c3 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)
        self.film3 = _FiLMBlock(64, belief_dim)
        self.c4 = nn.Conv2d(64, d, kernel_size=3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(2)

    def forward(self, img_u8: torch.Tensor, belief: torch.Tensor) -> torch.Tensor:
        # img_u8: (B, H, W, 3) uint8/float in [0, 255]
        x = img_u8.permute(0, 3, 1, 2).float() / 255.0 - 0.5
        x = F.gelu(self.c1(x))
        x = F.gelu(self.film2(self.c2(x), belief))
        x = F.gelu(self.film3(self.c3(x), belief))
        x = self.pool(self.c4(x))  # (B, d, 2, 2)
        return x.flatten(2).transpose(1, 2)  # (B, 4, d)


class PhysMemACT(nn.Module):
    """Belief-Conditioned Raw-Pixel RGB + Tactile Visuomotor Action Chunking Transformer."""

    def __init__(
        self,
        ctx_dim: int,
        d: int = 256,
        heads: int = 4,
        enc_layers: int = 4,
        dec_layers: int = 4,
        H: int = 20,
        z_dim: int = 32,
        drop: float = 0.1,
        a_mean=None,
        a_std=None,
        a_dim: int = D.A_DIM,
        img: int = 64,
        belief_dim: int = BELIEF_DIM,
        use_belief: bool = True,
        force_weight: float = 3.0,
    ):
        super().__init__()
        self.H = int(H)
        self.z_dim = int(z_dim)
        self.ctx_dim = int(ctx_dim)
        self.a_dim = int(a_dim)
        self.img = int(img)
        self.belief_dim = int(belief_dim)
        self.use_belief = bool(use_belief)
        self.force_weight = float(force_weight)
        self.cfg = dict(
            ctx_dim=self.ctx_dim,
            d=d,
            heads=heads,
            enc_layers=enc_layers,
            dec_layers=dec_layers,
            H=self.H,
            z_dim=self.z_dim,
            drop=drop,
            a_dim=self.a_dim,
            img=self.img,
            belief_dim=self.belief_dim,
            use_belief=self.use_belief,
            force_weight=self.force_weight,
        )
        self.register_buffer(
            "a_mean",
            torch.zeros(a_dim) if a_mean is None else torch.as_tensor(a_mean).float(),
        )
        self.register_buffer(
            "a_std",
            torch.ones(a_dim) if a_std is None else torch.as_tensor(a_std).float(),
        )
        if self.img:
            self.cnn = BeliefFiLMCNN(d, belief_dim=self.belief_dim)
            self.img_typ = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        self.ctx = nn.Linear(ctx_dim, d)
        self.prop = nn.Sequential(nn.Linear(2 * D.P_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.belief_enc = nn.Sequential(
            nn.Linear(self.belief_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.obj = nn.Sequential(nn.Linear(D.O_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.reg = nn.Sequential(nn.Linear(D.R_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.zin = nn.Linear(z_dim, d)
        # token type embeddings: ctx, prop, z_cvae, belief, obj, reg
        self.typ = nn.Parameter(torch.randn(6, d) * 0.02)

        def _enc_layer():
            return nn.TransformerEncoderLayer(
                d, heads, 4 * d, drop, batch_first=True, norm_first=True
            )

        self.enc = nn.TransformerEncoder(_enc_layer(), enc_layers, enable_nested_tensor=False)
        self.q = nn.Parameter(torch.randn(self.H, d) * 0.02)
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d, heads, 4 * d, drop, batch_first=True, norm_first=True
            ),
            dec_layers,
        )
        # Main action head + belief-modulated residual head for force/impedance precision
        self.head = nn.Linear(d, a_dim)
        self.belief_force_head = nn.Sequential(
            nn.Linear(d + self.belief_dim, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, a_dim),
        )
        nn.init.zeros_(self.belief_force_head[-1].weight)
        nn.init.zeros_(self.belief_force_head[-1].bias)

        # CVAE posterior encoder over action chunk
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.ain = nn.Linear(a_dim, d)
        self.apos = nn.Parameter(torch.randn(self.H, d) * 0.02)
        self.venc = nn.TransformerEncoder(_enc_layer(), 2, enable_nested_tensor=False)
        self.zhead = nn.Linear(d, 2 * z_dim)

    def _effective_belief(self, belief: torch.Tensor | None, B: int, device: torch.device) -> torch.Tensor:
        if (not self.use_belief) or (belief is None):
            return torch.zeros(B, self.belief_dim, device=device, dtype=torch.float32)
        b = belief.float().to(device)
        if b.ndim == 1:
            b = b.unsqueeze(0).expand(B, -1)
        return torch.nan_to_num(b, nan=0.0, posinf=4.0, neginf=-4.0).clamp(-6.0, 6.0)

    def norm_act(self, a: torch.Tensor) -> torch.Tensor:
        return (a - self.a_mean) / self.a_std

    def encode(self, ctx, p2, obj, reg, z, belief=None, img=None):
        B = ctx.shape[0]
        b = self._effective_belief(belief, B, ctx.device)
        toks = [
            self.ctx(ctx)[:, None] + self.typ[0],
            self.prop(p2)[:, None] + self.typ[1],
            self.zin(z)[:, None] + self.typ[2],
            self.belief_enc(b)[:, None] + self.typ[3],
            self.obj(obj) + self.typ[4],
            self.reg(reg) + self.typ[5],
        ]
        pads = [
            torch.zeros(B, 4, dtype=torch.bool, device=ctx.device),
            obj[..., -1] < 0.5,
            reg[..., -1] < 0.5,
        ]
        if self.img and img is not None:
            f = self.cnn(img, b)  # (B, 4, d)
            toks.append(f + self.img_typ)
            pads.append(torch.zeros(B, 4, dtype=torch.bool, device=ctx.device))
        x = torch.cat(toks, 1)
        pad = torch.cat(pads, 1)
        return self.enc(x, src_key_padding_mask=pad), pad, b

    def posterior(self, p2, act_n, apad):
        B = p2.shape[0]
        x = torch.cat(
            [self.cls.expand(B, 1, -1), self.prop(p2)[:, None], self.ain(act_n) + self.apos],
            1,
        )
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=x.device), apad], 1)
        h = self.venc(x, src_key_padding_mask=pad)[:, 0]
        mu, lv = self.zhead(h).chunk(2, -1)
        return mu, lv.clamp(-8.0, 4.0)

    def forward(self, ctx, p2, obj, reg, belief=None, act=None, apad=None, img=None):
        B = ctx.shape[0]
        if act is not None:
            mu, lv = self.posterior(p2, self.norm_act(act), apad)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            mu = lv = None
            z = torch.zeros(B, self.z_dim, device=ctx.device)
        mem, pad, b = self.encode(ctx, p2, obj, reg, z, belief=belief, img=img)
        h = self.dec(self.q.expand(B, -1, -1), mem, memory_key_padding_mask=pad)  # (B, H, d)
        b_exp = b.unsqueeze(1).expand(-1, self.H, -1)
        out = self.head(h) + self.belief_force_head(torch.cat([h, b_exp], dim=-1))
        return out, mu, lv

    def loss(self, batch: dict, beta: float = 5.0):
        out, mu, lv = self(
            batch["ctx"],
            batch["p2"],
            batch["obj"],
            batch["reg"],
            belief=batch.get("belief"),
            act=batch["act"],
            apad=batch["apad"],
            img=batch.get("img"),
        )
        tgt = self.norm_act(batch["act"])
        m = (~batch["apad"]).float()[..., None]
        cd = cont_dims(self.a_dim)
        c = torch.as_tensor(cd, device=out.device)
        w = torch.ones(len(cd), device=out.device)
        for j, dim_idx in enumerate(cd):
            di = int(dim_idx)
            if di in (0, 1, 2, 6):  # XYZ target + gripper closure precision
                w[j] = 2.5
            elif di in FORCE_DIMS:
                w[j] = self.force_weight
        err = (out[..., c] - tgt[..., c]).abs() * w.view(1, 1, -1) * m
        l1 = err.sum() / (m.sum() * w.sum()).clamp(min=1.0)
        mode_t = batch["act"][..., MODE_SL].argmax(-1)
        ce = (
            F.cross_entropy(out[..., MODE_SL].reshape(-1, 4), mode_t.reshape(-1), reduction="none")
            * m.reshape(-1)
        ).sum() / m.sum().clamp(min=1.0)
        kl = (
            (-0.5 * (1.0 + lv - mu ** 2 - lv.exp()).sum(-1)).mean()
            if beta > 0.0
            else torch.zeros((), device=out.device)
        )
        # Track pure grip-force L1 in physical Newtons for diagnostic logging
        gf_idx = 7
        gf_l1_n = (
            ((out[..., gf_idx] - tgt[..., gf_idx]).abs() * self.a_std[gf_idx] * D.F_S * m.squeeze(-1)).sum()
            / m.sum().clamp(min=1.0)
        )
        return l1 + ce + beta * kl, dict(
            l1=float(l1.detach().item()),
            ce=float(ce.detach().item()),
            kl=float(kl.detach().item()),
            gf_l1_n=float(gf_l1_n.detach().item()),
        )

    @torch.no_grad()
    def act_chunk(self, ctx, p2, obj, reg, belief=None, img=None) -> torch.Tensor:
        out, _, _ = self(ctx, p2, obj, reg, belief=belief, img=img)
        a = out * self.a_std + self.a_mean
        mode = out[..., MODE_SL].argmax(-1)
        a[..., MODE_SL] = F.one_hot(mode, 4).float()
        return a


def pack_belief_vector(z_mu: np.ndarray, z_logvar: np.ndarray) -> np.ndarray:
    """Pack PhysMemV2 posterior (z_mu, z_logvar) into a 26-dim actor-legal float32 belief vector."""
    mu = np.asarray(z_mu, dtype=np.float32).reshape(-1)
    sd = np.exp(0.5 * np.clip(np.asarray(z_logvar, dtype=np.float32).reshape(-1), -10.0, 4.0))
    mu = np.nan_to_num(mu, nan=0.0, posinf=4.0, neginf=-4.0).clip(-4.0, 4.0)
    sd = np.nan_to_num(sd, nan=1.0, posinf=3.0, neginf=0.01).clip(0.01, 3.0)
    return np.concatenate([mu, sd]).astype(np.float32)


@torch.no_grad()
def infer_actor_legal_belief(planners: list, history: list, frame, emb_spec, query: str) -> np.ndarray:
    """Run PhysMemV2 typed ensemble on actor-legal interaction history -> 26-dim belief vector."""
    if not planners:
        return np.zeros(BELIEF_DIM, dtype=np.float32)
    emb = S.embodiment_vector(emb_spec)
    mus, lvs = [], []
    for pl in planners:
        _, mem = pl._prepare(history, frame, emb, query)
        mus.append(mem["z_mu"][0].detach().cpu().numpy())
        lvs.append(mem["z_logvar"][0].detach().cpu().numpy())
    mu = np.mean(mus, axis=0)
    var = np.mean(np.exp(np.clip(lvs, -10.0, 4.0)), axis=0) + np.var(mus, axis=0)
    lv = np.log(np.clip(var, 1e-4, 16.0))
    return pack_belief_vector(mu, lv)


__all__ = [
    "BELIEF_DIM",
    "FORCE_DIMS",
    "BeliefFiLMCNN",
    "PhysMemACT",
    "TemporalEnsembler",
    "action_stats",
    "infer_actor_legal_belief",
    "pack_belief_vector",
]
