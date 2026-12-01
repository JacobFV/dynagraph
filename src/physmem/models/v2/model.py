"""v2 typed physical-memory world model (owner: MODEL-V2). See docs/MODEL_V2.md.

variants
  typed    : per-interaction sysID (conv+transformer over raw segments + analytic features) -> per-latent Gaussian,
             precision-fused (with a learned equicorrelation correction) into TYPED SLOTS; outcome head reads latent
             physics ONLY through the slots (FiLM + concat). Slots are readable and overwriteable (interventions).
  generic  : same encoders and head; interaction segments are pooled into an unsupervised memory vector that is
             projected into the same FiLM input width (no typed slots, no sysID loss). "no typed memory, no sysID".
  nomem    : same head, no interaction history at all (z input = 0).
  oracle   : typed model evaluated with the true latents written into the slots (labelled oracle; eval only).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import spec as S
from .tensorize import V2Batch, V2Labels
from .physics import K_PHYS, physics_features

L = S.N_LATENT
TF_LOGVAR = math.log(0.05 ** 2)   # slot log-variance used when a latent is "known" (teacher forcing / oracle)


def mlp(i, h, o, n=2, act=nn.GELU):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class SegmentEncoder(nn.Module):
    """raw interaction time series -> embedding. (B,K,T,C) -> (B,K,d)."""

    def __init__(self, d=128, layers=2, calln=None):
        super().__init__()
        C = S.N_CH
        self.conv = nn.Sequential(
            nn.Conv1d(C, d, 5, padding=2), nn.GELU(),
            nn.Conv1d(d, d, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(d, d, 5, stride=2, padding=2), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, S.SEG_T // 4, d) * 0.02)
        el = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(el, layers, enable_nested_tensor=False)
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, 4, batch_first=True)
        self.call = mlp(calln or S.CALLN_DIM, d, d)
        self.an = mlp(S.N_AN, d, d)
        self.emb = mlp(S.EMB_DIM, d, d)
        self.out = mlp(4 * d, 2 * d, d)

    def forward(self, seg, call, an, emb):
        B, K, T, C = seg.shape
        x = seg.reshape(B * K, T, C).transpose(1, 2)
        h = self.conv(x).transpose(1, 2) + self.pos                     # (BK, T/4, d)
        h = self.tf(h)
        p, _ = self.pool(self.pool_q.expand(B * K, -1, -1), h, h)
        p = p.reshape(B, K, -1)
        e = self.emb(emb)[:, None].expand(-1, K, -1)
        return self.out(torch.cat([p, self.call(call), self.an(an.clamp(-20, 20)), e], -1))


class SlotPool(nn.Module):
    """slot attention (Locatello et al.) over a variable number of entity tokens -> S slots."""

    def __init__(self, d=128, n_slots=8, iters=2):
        super().__init__()
        self.n, self.iters = n_slots, iters
        self.mu = nn.Parameter(torch.randn(1, n_slots, d) * 0.1)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.gru = nn.GRUCell(d, d)
        self.ln_in, self.ln_s = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = mlp(d, 2 * d, d)

    def forward(self, x, mask):
        B, N, d = x.shape
        x = self.ln_in(x)
        k, v = self.k(x), self.v(x)
        s = self.mu.expand(B, -1, -1)
        for _ in range(self.iters):
            q = self.q(self.ln_s(s))
            logits = torch.einsum("bsd,bnd->bsn", q, k) / math.sqrt(d)
            logits = logits.masked_fill(~mask[:, None], -1e4)
            a = logits.softmax(1) + 1e-8                                  # compete over slots
            a = a * mask[:, None]
            a = a / a.sum(-1, keepdim=True).clamp(min=1e-6)
            upd = torch.einsum("bsn,bnd->bsd", a, v)
            s = self.gru(upd.reshape(-1, d), s.reshape(-1, d)).reshape(B, self.n, d)
            s = s + self.ff(s)
        return s


class SceneEncoder(nn.Module):
    """current entity state (+ embodiment) -> context. Never sees interaction histories."""

    def __init__(self, d=128, n_slots=8):
        super().__init__()
        self.ent = mlp(S.ENT_DIM + 1, d, d)
        self.pool = SlotPool(d, n_slots)
        self.emb = mlp(S.EMB_DIM, d, d)
        el = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(el, 2, enable_nested_tensor=False)
        self.out = mlp(3 * d, 2 * d, d)

    def forward(self, ent, ent_mask, target, emb):
        B, N, _ = ent.shape
        cnt = torch.log1p(ent_mask.sum(1).float())[:, None, None].expand(-1, N, 1)
        e = self.ent(torch.cat([ent, cnt], -1))
        tgt = e[torch.arange(B, device=e.device), target]
        slots = self.pool(e, ent_mask)
        toks = torch.cat([tgt[:, None], self.emb(emb)[:, None], slots], 1)
        h = self.tf(toks)
        return self.out(torch.cat([h[:, 0], h[:, 1], h[:, 2:].mean(1)], -1)), tgt


class FiLMHead(nn.Module):
    """skill-conditioned outcome / effort / risk head.
    r4 (physics-structured): event logits = MarginNet(physics margins, skill) + sigmoid(gate) * residual;
    continuous outcomes with a physics prediction (base_mask) = physics base + sigmoid(gate) * residual;
    the learned residual trunk is FiLM-modulated by the typed slots + physics features. Latent physics enters ONLY
    through zin (typed-slot values) and the physics features computed from them."""

    def __init__(self, d=128, h=256, n_layers=3, zdim=2 * L, phys=True, n_skills=None):
        super().__init__()
        self.phys = phys
        self.n_skills = n_skills or len(S.SKILLS)
        calln = self.n_skills + 2 * S.N_PARAM
        kp = K_PHYS if phys else 0
        self.call = mlp(calln, d, d)
        self.inp = nn.Linear(2 * d + zdim + kp, h)
        self.layers = nn.ModuleList([nn.Linear(h, h) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(h, elementwise_affine=False) for _ in range(n_layers + 1)])
        self.film = mlp(zdim + kp + calln, h, 2 * h * (n_layers + 1))
        self.n_layers = n_layers
        self.cont = nn.Linear(h, 2 * S.N_CONT)
        self.ev = nn.Linear(h, S.N_EVENTS)
        self.eff = nn.Linear(h, 2)
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        if phys:
            self.margin = mlp(K_PHYS + self.n_skills, 64, S.N_EVENTS + 1, n=3)   # events + effort base
            self.gate_ev = nn.Parameter(torch.tensor(-1.0))
            self.gate_cont = nn.Parameter(torch.tensor(-1.0))

    def forward(self, ctx, call, zin, phys=None):
        """phys = (phi (B,K), base_norm (B,N_CONT), base_mask (B,N_CONT)) or None."""
        extra = [phys[0]] if self.phys else []
        x = self.inp(torch.cat([ctx, self.call(call), zin] + extra, -1))
        gb = self.film(torch.cat([zin] + extra + [call], -1)).chunk(2 * (self.n_layers + 1), -1)
        for i in range(self.n_layers + 1):
            x = self.norms[i](x) * (1 + gb[2 * i]) + gb[2 * i + 1]
            x = F.gelu(x)
            if i < self.n_layers:
                x = x + self.layers[i](x)
        c = self.cont(x)
        e = self.eff(x)
        cont_mu, ev, eff_mu = c[:, :S.N_CONT], self.ev(x), e[:, 0]
        out = {}
        if self.phys:
            phi, base, bmask = phys
            mg = self.margin(torch.cat([phi, call[:, :self.n_skills]], -1))
            ge, gc = torch.sigmoid(self.gate_ev), torch.sigmoid(self.gate_cont)
            out["ev_res"], out["cont_res"] = ev, torch.where(bmask, cont_mu, torch.zeros_like(cont_mu))
            ev = mg[:, :S.N_EVENTS] + ge * ev
            eff_mu = mg[:, S.N_EVENTS] + eff_mu
            cont_mu = torch.where(bmask, base + gc * cont_mu, cont_mu)
        out.update(cont_mu=cont_mu, cont_logvar=c[:, S.N_CONT:].clamp(-12, 6), ev_logits=ev,
                   eff_mu=eff_mu, eff_logvar=e[:, 1].clamp(-8, 4))
        return out


class BeliefRefiner(nn.Module):
    """Weight-tied K-pass recurrent belief refiner over the L typed physical latent slots.

    Propagates cross-latent physical couplings (e.g. stiffness <-> crush, thread_friction <-> torque_limit,
    mass + grip_friction <-> breakaway) via slot self-attention and re-attends to encoded 32-ch interaction
    segments `h` before applying a gated GRU residual update to `(z_mu, z_lv)`.
    """

    def __init__(self, d: int = 128, n_refine: int = 2):
        super().__init__()
        self.d = d
        self.n_refine = int(n_refine)
        self.slot_emb = nn.Parameter(torch.randn(1, L, d) * 0.02)
        self.in_proj = nn.Linear(2 + d, d)
        self.ln_slot = nn.LayerNorm(d)
        self.slot_attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.ln_cross = nn.LayerNorm(d)
        self.obs_attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.gru = nn.GRUCell(d, d)
        self.ln_out = nn.LayerNorm(d)
        self.delta = nn.Linear(d, 2)
        # Zero-init delta so step 0 starts at exact precision-weighted Gaussian fusion
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, z_mu: torch.Tensor, z_lv: torch.Tensor, h: torch.Tensor, m: torch.Tensor, ctx_tgt: torch.Tensor):
        B = z_mu.shape[0]
        K = h.shape[1]
        s = self.slot_emb.expand(B, -1, -1) + ctx_tgt[:, None, :] * 0.1
        passes = [(z_mu, z_lv)]
        has_obs = m.sum(1) > 0.5  # (B,)
        key_pad = ~(m > 0.5)  # (B, K) True = ignore
        for _ in range(self.n_refine):
            inp = torch.cat([z_mu.unsqueeze(-1), z_lv.unsqueeze(-1), s], dim=-1)
            x = self.in_proj(inp)
            # 1. Cross-slot physical message passing across all L=13 typed slots
            q1 = self.ln_slot(x)
            sa, _ = self.slot_attn(q1, q1, q1, need_weights=False)
            x = x + sa
            # 2. Re-attend to encoded 32-ch interaction segments conditioned on current belief
            if K > 0 and has_obs.any():
                # Avoid all-masked rows inside MHA by unmasking col 0 for empty rows and zeroing their output
                safe_pad = key_pad.clone()
                safe_pad[~has_obs, 0] = False
                q2 = self.ln_cross(x)
                ca, _ = self.obs_attn(q2, h, h, key_padding_mask=safe_pad, need_weights=False)
                x = x + ca * has_obs[:, None, None].to(ca.dtype)
            # 3. Gated recurrent slot update + bounded residual refinement
            s = self.gru(x.reshape(B * L, self.d), s.reshape(B * L, self.d)).reshape(B, L, self.d)
            d_out = self.delta(self.ln_out(s))
            z_mu = (z_mu + 0.5 * torch.tanh(d_out[..., 0])).clamp(-4.5, 4.5)
            z_lv = (z_lv + 0.5 * torch.tanh(d_out[..., 1])).clamp(-6.0, 4.0)
            passes.append((z_mu, z_lv))
        return z_mu, z_lv, passes


class PhysMemV2(nn.Module):
    def __init__(self, variant="typed", d=128, n_slots=8, seg_layers=2, phys=True, n_skills=None, n_refine=0):
        super().__init__()
        self.n_skills = n_skills or len(S.SKILLS)
        self.n_refine = int(n_refine) if variant == "typed" else 0
        calln = self.n_skills + 2 * S.N_PARAM
        assert variant in ("typed", "generic", "nomem")
        self.variant = variant
        self.phys = phys
        self.seg = SegmentEncoder(d, seg_layers, calln) if variant != "nomem" else None
        self.scene = SceneEncoder(d, n_slots)
        self.head = FiLMHead(d, phys=phys, n_skills=self.n_skills)
        if variant == "typed":
            self.est = mlp(d, d, 2 * L)
            self.prior = mlp(d + S.EMB_DIM, d, 2 * L)            # prior from target token + embodiment
            self.rho = nn.Parameter(torch.full((L,), -2.0))      # equicorrelation of per-interaction errors
            self.refiner = BeliefRefiner(d, self.n_refine) if self.n_refine > 0 else None
        elif variant == "generic":
            self.mem = mlp(d + 1, d, d)
            self.to_z = nn.Linear(d, 2 * L)
            self.refiner = None
        else:
            self.refiner = None
        # info head: predicted per-latent log-variance a candidate call would yield (planner VOI)
        self.info = mlp(d + calln, d, L) if variant == "typed" else None
        # outcome scalers (raw = norm*std + mean), fit on train
        self.register_buffer("cont_mean", torch.zeros(S.N_CONT))
        self.register_buffer("cont_std", torch.ones(S.N_CONT))
        self.register_buffer("eff_mean", torch.zeros(()))
        self.register_buffer("eff_std", torch.ones(()))
        # per-skill call-parameter scalers (SkillCall.vector carries raw SI params of very different scales)
        self.register_buffer("ev_supervised", torch.ones(S.N_EVENTS, dtype=torch.bool))  # events with training labels
        self.register_buffer("z_var_scale", torch.ones(L))   # post-hoc per-latent variance temperature (fit on val)
        # per-NAME param scalers for the named call encoding [skill(10), values(P), mask(P)]
        self.register_buffer("call_mean", torch.zeros(S.N_PARAM))
        self.register_buffer("call_std", torch.ones(S.N_PARAM))

    def norm_call(self, call):
        """full-width named call [skills(len(S.SKILLS)), values, mask] -> model width (n_skills one-hot columns)."""
        nk, P = len(S.SKILLS), S.N_PARAM
        vals = ((call[..., nk:nk + P] - self.call_mean) / self.call_std).clamp(-8, 8) * call[..., nk + P:]
        return torch.cat([call[..., :self.n_skills], vals, call[..., nk + P:]], -1)

    def head_eval(self, ctx, call_raw, zin, emb, ent, ent_mask):
        """the ONLY path from (context, candidate call, typed-slot values) to outcomes; physics features are computed
        from the typed-slot values (typed variant) or from prior means (generic / nomem: no typed memory)."""
        phys = None
        if self.phys:
            zv = zin[:, :L] if self.variant == "typed" else torch.zeros_like(zin[:, :L])
            phi, base, bmask = physics_features(zv, call_raw, emb, ent, ent_mask)
            phys = (phi, (base - self.cont_mean) / self.cont_std, bmask)
        return self.head(ctx, self.norm_call(call_raw), zin, phys)

    def norm_batch(self, b: V2Batch) -> V2Batch:
        if getattr(b, "_normed", False):
            return b
        nb = V2Batch(**{f: getattr(b, f) for f in b.__dataclass_fields__})
        nb.call_raw = b.call
        nb.call = self.norm_call(b.call)
        nb.seg_call = self.norm_call(b.seg_call)
        nb.seg = torch.nan_to_num(b.seg).clamp(-200, 200)         # robustness to simulator blow-ups
        nb.ent = torch.nan_to_num(b.ent).clamp(-100, 100)
        nb.seg_an = torch.nan_to_num(b.seg_an).clamp(-1e3, 1e3)
        nb._normed = True
        return nb

    # ------------------------------------------------------------- memory
    def per_interaction(self, b: V2Batch):
        """per-interaction latent estimates: (mu (B,K,L), logvar (B,K,L), h (B,K,d))."""
        h = self.seg(b.seg, b.seg_call, b.seg_an, b.emb)
        if self.variant != "typed":
            return None, None, h
        o = self.est(h)
        return o[..., :L], o[..., L:].clamp(-9, 6), h

    def memory(self, b: V2Batch, ctx_tgt=None):
        """-> dict(z_mu, z_logvar (B,L) typed slots ; seg_mu, seg_logvar per interaction ; zin (B,2L))."""
        B = b.call.shape[0]
        out = {}
        if self.variant == "nomem":
            out["zin"] = torch.zeros(B, 2 * L, device=b.call.device)
            return out
        mu_k, lv_k, h = self.per_interaction(b)
        m = (b.seg_mask & b.seg_on_target).float()
        if self.variant == "generic":
            pooled = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            mem = self.mem(torch.cat([pooled, torch.log1p(m.sum(1, keepdim=True))], -1))
            out["zin"] = self.to_z(mem)
            out["mem"] = mem
            return out
        pr = self.prior(torch.cat([ctx_tgt, b.emb], -1))
        mu0, lv0 = pr[:, :L], pr[:, L:].clamp(-6, 4)
        p0 = torch.exp(-lv0)
        pk = torch.exp(-lv_k) * m[..., None]
        n = m.sum(1, keepdim=True)
        rho = torch.sigmoid(self.rho)[None]
        infl = 1 + rho * (n - 1).clamp(min=0)               # n equicorrelated measurements ~ n/(1+rho(n-1)) effective
        psum = pk.sum(1) / infl
        musum = (pk * mu_k).sum(1) / infl
        prec = p0 + psum
        z_mu = (p0 * mu0 + musum) / prec
        z_lv = -torch.log(prec)
        refine_passes = None
        if self.refiner is not None:
            z_mu, z_lv, refine_passes = self.refiner(z_mu, z_lv, h, m, ctx_tgt)
        z_lv = z_lv + torch.log(self.z_var_scale)[None]
        out.update(z_mu=z_mu, z_logvar=z_lv, seg_mu=mu_k, seg_logvar=lv_k, prior_mu=mu0, prior_logvar=lv0, h=h)
        if refine_passes is not None:
            out["refine_passes"] = refine_passes
        out["zin"] = self.slot_input(z_mu)          # plug-in posterior mean (planner uses posterior samples)
        return out

    @staticmethod
    def slot_input(z_mu, z_logvar=None):
        """head input for typed slots: a latent VALUE presented as known (sample form). The slot's posterior
        log-variance is kept in mem / used by the planner through sampling, not fed to the head."""
        return torch.cat([z_mu, torch.full_like(z_mu, 0.5 * TF_LOGVAR)], -1)

    # ------------------------------------------------------------- forward
    def forward(self, b: V2Batch, z_override: Optional[tuple] = None, z_mask_override=None, return_mem=False):
        """z_override=(mu (B,L), logvar (B,L)) overwrites typed slots (all latents, or only where
        z_mask_override (B,L) is True). Returns dict with raw-unit outcome predictions."""
        b = self.norm_batch(b)
        ctx, tgt = self.scene(b.ent, b.ent_mask, b.target, b.emb)
        mem = self.memory(b, tgt)
        zin = mem["zin"]
        if z_override is not None:
            assert self.variant == "typed", "interventions need typed slots"
            mu, lv = z_override
            if z_mask_override is not None:
                mu = torch.where(z_mask_override, mu, mem["z_mu"])
                lv = torch.where(z_mask_override, lv, mem["z_logvar"])
            zin = self.slot_input(mu, lv)
            mem = dict(mem, z_mu=mu, z_logvar=lv, zin=zin)
        o = self.head_eval(ctx, b.call_raw, zin, b.emb, b.ent, b.ent_mask)
        o["ctx"] = ctx
        o["mem"] = mem
        return o

    def decode(self, o):
        """normalized head outputs -> raw units: cont mean/var, event probs, effort (cost), risk prob."""
        cm = o["cont_mu"] * self.cont_std + self.cont_mean
        cv = torch.exp(o["cont_logvar"]) * self.cont_std ** 2
        p = torch.sigmoid(o["ev_logits"])
        ri = [S.OUT_EVENTS.index(e) for e in S.RISK_EVENTS if bool(self.ev_supervised[S.OUT_EVENTS.index(e)])]
        risk = 1 - torch.prod(1 - p[:, ri], -1) if ri else torch.zeros_like(p[:, 0])
        logc = (o["eff_mu"] * self.eff_std + self.eff_mean).clamp(-10, 15)
        eff = torch.exp((logc + 0.5 * torch.exp(o["eff_logvar"]) * self.eff_std ** 2).clamp(-12, 20)) - 1e-3
        return dict(cont=cm, cont_var=cv, p=p, risk=risk, effort=eff.clamp(min=0), log_effort=logc,
                    success=p[:, S.OUT_EVENTS.index("success")])


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------- losses
def gauss_nll(mu, lv, y, mask):
    l = 0.5 * (lv + (y - mu) ** 2 * torch.exp(-lv))
    m = mask.float()
    return (l * m).sum() / m.sum().clamp(min=1)


def v2_loss(model: PhysMemV2, b: V2Batch, lab: V2Labels, tf_prob=0.5, w_sysid=1.0, w_info=0.1, detach_est=True):
    """total loss + logs. teacher forcing: with prob tf_prob per sample, labelled latents are written into the slots
    (known, small variance) so the slot->outcome mapping is learned independent of estimation quality; otherwise the
    (detached) fused posterior is used so the head learns to act under real estimation uncertainty."""
    b = model.norm_batch(b)
    ctx, tgt = model.scene(b.ent, b.ent_mask, b.target, b.emb)
    mem = model.memory(b, tgt)
    logs = {}
    loss = 0.0
    if model.variant == "typed":
        zm = lab.z_mask
        seg_m = (b.seg_mask & b.seg_on_target)[..., None] & zm[:, None]
        l_seg = gauss_nll(mem["seg_mu"], mem["seg_logvar"], lab.z[:, None].expand_as(mem["seg_mu"]), seg_m)
        if "refine_passes" in mem:
            passes = mem["refine_passes"]
            # Per-pass belief supervision: initial fusion + every recurrent refinement pass
            l_post = sum(gauss_nll(pmu, plv, lab.z, zm) for pmu, plv in passes) / len(passes)
        else:
            l_post = gauss_nll(mem["z_mu"], mem["z_logvar"], lab.z, zm)
        l_prior = gauss_nll(mem["prior_mu"], mem["prior_logvar"], lab.z, zm)
        loss = loss + w_sysid * (l_seg + l_post + 0.5 * l_prior)
        logs.update(l_seg=l_seg.item(), l_post=l_post.item(), l_prior=l_prior.item())
        z_mu, z_lv = mem["z_mu"], mem["z_logvar"]
        if detach_est:
            if getattr(model, "n_refine", 0) > 0:
                # Soft straight-through outcome coupling (15% grad) sharpens refined slots while keeping pure slot bottleneck
                z_mu = 0.15 * z_mu + 0.85 * z_mu.detach()
                z_lv = 0.15 * z_lv + 0.85 * z_lv.detach()
            else:
                z_mu, z_lv = z_mu.detach(), z_lv.detach()
        B = z_mu.shape[0]
        # sample-form slot input (exactly what the planner feeds): each latent is either its TRUE value (teacher
        # forcing, labelled latents, prob tf_prob per sample) or a SAMPLE from the fused posterior, always presented
        # as a known value. Unlabelled / irrelevant latents are posterior(prior) samples -> the head learns to ignore
        # them where they do not matter, and expected costs over samples integrate latent uncertainty correctly.
        tf = (torch.rand(B, 1, device=z_mu.device) < tf_prob) & zm
        z_s = z_mu + torch.exp(0.5 * z_lv) * torch.randn_like(z_mu)
        z_in_mu = torch.where(tf, lab.z, z_s)
        zin = model.slot_input(z_in_mu, torch.full_like(z_lv, TF_LOGVAR))
        # info head regression: predicted per-interaction logvar for the call that produced it
        if model.info is not None and w_info > 0:
            hm = (b.seg_mask & b.seg_on_target)
            if hm.any():
                pred = model.info(torch.cat([ctx.detach()[:, None].expand(-1, b.seg_call.shape[1], -1),
                                             b.seg_call], -1))
                l_info = (((pred - mem["seg_logvar"].detach()) ** 2) * (hm[..., None] & zm[:, None])).sum() / \
                         ((hm[..., None] & zm[:, None]).sum().clamp(min=1))
                loss = loss + w_info * l_info
                logs["l_info"] = l_info.item()
    else:
        zin = mem["zin"]
    o = model.head_eval(ctx, b.call_raw, zin, b.emb, b.ent, b.ent_mask)
    yc = (lab.cont - model.cont_mean) / model.cont_std
    l_cont = gauss_nll(o["cont_mu"], o["cont_logvar"], yc, lab.cont_mask)
    em = lab.events_mask.float()
    l_ev = (F.binary_cross_entropy_with_logits(o["ev_logits"], lab.events.float(), reduction="none") * em).sum() / \
        em.sum().clamp(min=1)
    ye = (lab.effort - model.eff_mean) / model.eff_std
    l_eff = gauss_nll(o["eff_mu"], o["eff_logvar"], ye, torch.ones_like(ye, dtype=torch.bool))
    loss = loss + l_cont + l_ev + 0.5 * l_eff
    if "ev_res" in o:   # keep the learned residual small: physics margins should carry the decision
        l_res = 0.01 * ((o["ev_res"] ** 2).mean() + (o["cont_res"] ** 2).mean())
        loss = loss + l_res
        logs["l_res"] = l_res.item()
    logs.update(l_cont=l_cont.item(), l_ev=l_ev.item(), l_eff=l_eff.item(), loss=float(loss.item()))
    return loss, logs
