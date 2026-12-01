"""Unit tests for PhysMem-ACT (Belief-Conditioned Raw-Pixel RGB + Tactile Visuomotor S1)."""
from __future__ import annotations

import numpy as np
import torch

from physmem.models.v2.imitation import data as D
from physmem.models.v2.imitation.physmem_act import (
    BELIEF_DIM,
    PhysMemACT,
    pack_belief_vector,
)


def _dummy_batch(B: int = 4, H: int = 10, ctx_dim: int = 17, img: int = 64):
    torch.manual_seed(0)
    act = torch.randn(B, H, D.A_DIM)
    # make mode one-hot valid
    act[..., 8:12] = 0.0
    act[..., 8] = 1.0
    return dict(
        ctx=torch.randn(B, ctx_dim),
        p2=torch.randn(B, 2 * D.P_DIM),
        obj=torch.randn(B, D.K_OBJ, D.O_DIM),
        reg=torch.randn(B, D.K_REG, D.R_DIM),
        belief=torch.randn(B, BELIEF_DIM),
        img=torch.randint(0, 255, (B, img, img, 3), dtype=torch.uint8),
        act=act,
        apad=torch.zeros(B, H, dtype=torch.bool),
    )


def test_physmem_act_forward_loss_and_grad_flow():
    batch = _dummy_batch()
    model = PhysMemACT(ctx_dim=17, d=64, heads=4, enc_layers=2, dec_layers=2, H=10, img=64, use_belief=True)
    loss, stats = model.loss(batch)
    assert torch.isfinite(loss)
    assert stats["gf_l1_n"] >= 0.0
    loss.backward()
    # Verify gradients reach belief encoder, FiLM visual blocks, and belief-force residual head
    assert model.belief_enc[0].weight.grad is not None
    assert model.belief_enc[0].weight.grad.abs().sum().item() > 0.0
    assert model.cnn.film2.proj.weight.grad is not None
    assert model.cnn.film2.proj.weight.grad.abs().sum().item() > 0.0
    assert model.belief_force_head[-1].weight.grad is not None
    assert model.belief_force_head[-1].weight.grad.abs().sum().item() > 0.0


def test_blind_act_is_strictly_invariant_to_belief():
    batch = _dummy_batch()
    blind = PhysMemACT(ctx_dim=17, d=64, heads=4, enc_layers=2, dec_layers=2, H=10, img=64, use_belief=False)
    blind.eval()
    b1 = torch.full((4, BELIEF_DIM), -2.5)
    b2 = torch.full((4, BELIEF_DIM), +2.5)
    a1 = blind.act_chunk(batch["ctx"], batch["p2"], batch["obj"], batch["reg"], belief=b1, img=batch["img"])
    a2 = blind.act_chunk(batch["ctx"], batch["p2"], batch["obj"], batch["reg"], belief=b2, img=batch["img"])
    assert torch.allclose(a1, a2, atol=1e-6), "Blind-ACT must ignore belief vector completely"


def test_physmem_act_responds_to_causal_belief_edit():
    batch = _dummy_batch(B=2)
    model = PhysMemACT(ctx_dim=17, d=64, heads=4, enc_layers=2, dec_layers=2, H=10, img=64, use_belief=True)
    # One gradient step activates zero-init FiLM / residual head
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss, _ = model.loss(batch)
    opt.zero_grad()
    loss.backward()
    opt.step()
    model.eval()
    b_fragile = torch.zeros(2, BELIEF_DIM)
    b_fragile[:, 9] = -2.5  # low crush
    b_rigid = torch.zeros(2, BELIEF_DIM)
    b_rigid[:, 9] = +2.5  # high crush
    a_f = model.act_chunk(batch["ctx"], batch["p2"], batch["obj"], batch["reg"], belief=b_fragile, img=batch["img"])
    a_r = model.act_chunk(batch["ctx"], batch["p2"], batch["obj"], batch["reg"], belief=b_rigid, img=batch["img"])
    diff = (a_f - a_r).abs().max().item()
    assert diff > 1e-4, f"PhysMem-ACT failed to respond to causal belief edit (diff={diff})"


def test_pack_belief_vector_sanitizes_nonfinite():
    mu = np.zeros(BELIEF_DIM // 2, dtype=np.float32)
    lv = np.zeros(BELIEF_DIM // 2, dtype=np.float32)
    mu[0] = np.nan
    mu[1] = 1e9
    lv[2] = np.inf
    lv[3] = -1e9
    vec = pack_belief_vector(mu, lv)
    assert vec.shape == (BELIEF_DIM,)
    assert np.all(np.isfinite(vec))
    assert float(vec.min()) >= -4.0 and float(vec.max()) <= 4.0
