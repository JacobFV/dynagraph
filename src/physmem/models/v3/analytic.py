"""Inference-only analytic rollout for the learned-estimator diagnostic."""

import numpy as np
import torch
from torch import nn

from . import belief as B
from . import chain as C


class AnalyticStoreRollout(nn.Module):
    """Consume the same typed parameters and current state as the learned rollout."""

    @torch.no_grad()
    def forward(self, pm, x0, v0, batch, _ids, block_edges=None):
        as_array = lambda x: x.detach().float().cpu().numpy()
        size = as_array(batch.size)
        edges = batch.edges.cpu().numpy()
        active = batch.edge_mask.cpu().numpy().copy()
        if block_edges is not None:
            active &= ~block_edges.cpu().numpy()
        lengths = (batch.ent_type.cpu().numpy() == C.ENT_BOX).sum(1)
        spring = ((edges[..., 2] == C.EDGE_SPRING) & active).any(1)
        rest = as_array(batch.x_rest)
        x = as_array(x0 * B.X_SC).astype(np.float64)
        v = as_array(v0 * B.V_SC).astype(np.float64)
        physical = {key: as_array(value) for key, value in B.p_to_si(pm.clamp(-4, 4)).items()}
        force, duration = as_array(batch.action).T
        xm = np.broadcast_to(x[..., None], (*x.shape, B.NT)).copy()
        vm = np.zeros_like(xm)
        shape = (*active.shape, B.NI)
        f = np.zeros(shape)

        for length, has_spring in sorted(set(zip(lengths, spring))):
            sel = (lengths == length) & (spring == has_spring)
            initial = x[sel, :length + 1].copy()
            half = size[sel, 1:length + 1]
            rad = np.column_stack([np.full(half.shape[0], C.PUSHER_R), half])
            for j in range(1, length + 1):
                minimum = initial[:, j - 1] + rad[:, j - 1] + rad[:, j]
                initial[:, j] = np.where(active[sel, j - 1], np.maximum(minimum, initial[:, j]), initial[:, j])
            sim = C.AnalyticChain.run(
                initial, half, physical["mass"][sel, 1:length + 1], physical["mu"][sel, 1:length + 1],
                physical["k"][sel, length], has_spring, force[sel], duration[sel], x_rest=rest[sel],
                v0=v[sel, :length + 1], contact_mask=active[sel, :length], record_dynamics=True,
                rec_dt=float(C.TAU[1]), span=float(C.TAU[-1]),
            )
            xm[sel, :length + 1] = sim["x"].transpose(0, 2, 1)
            vm[sel, :length + 1] = sim["v"].transpose(0, 2, 1)
            f[sel, :length] = (np.diff(sim["impulse"], axis=1) / np.diff(C.TAU)[None, :, None]).transpose(0, 2, 1)

        arr = lambda a: torch.as_tensor(a, device=pm.device, dtype=pm.dtype)
        xmean, vmean = arr(xm / B.X_SC), arr(vm / B.V_SC)
        contact = arr(np.where(f > 0.05, 8.0, -8.0))
        # Deterministic comparator. Zero log-variance is a placeholder and its
        # coverage must not be interpreted as learned calibration.
        return (xmean, vmean, torch.zeros_like(xmean), torch.zeros_like(vmean),
                torch.cat([contact[..., :1], contact], dim=-1), arr(f / B.F_SC))
