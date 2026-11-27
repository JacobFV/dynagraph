"""Known-mechanism rollout from actor-supplied contact-chain beliefs."""

import numpy as np
import torch
from torch import nn

from . import belief as B, chain as C


class SimulatorStoreRollout(nn.Module):
    """Run the chain mechanism using the actor's state, geometry and parameters.

    Coordinates are in the actor's pusher frame. The spring rest location
    comes from the actor map. This is an inference-only hybrid reference.
    """

    @torch.no_grad()
    def forward(self, pm, x0, v0, batch, _ids, block_edges=None):
        pose = (x0 * B.X_SC).float().cpu().numpy().astype(float)
        vel = (v0 * B.V_SC).float().cpu().numpy().astype(float)
        physical = {key: value.float().cpu().numpy() for key, value in B.p_to_si(pm.clamp(-4, 4)).items()}
        sizes = batch.size.float().cpu().numpy()
        lengths = (batch.ent_type.cpu().numpy() == C.ENT_BOX).sum(1)
        active = batch.edge_mask.cpu().numpy().copy()
        if block_edges is not None:
            active &= ~block_edges.cpu().numpy()
        kinds = batch.edges[..., 2].cpu().numpy()
        actions = batch.action.float().cpu().numpy()
        rest = batch.x_rest.float().cpu().numpy()
        x = np.repeat(pose[..., None], B.NT, axis=-1)
        v = np.zeros_like(x)
        contact = np.full((*active.shape, B.NT), -8.0)
        force = np.zeros((*active.shape, B.NI))
        for i, length in enumerate(lengths):
            missing = np.flatnonzero(~active[i, :length])
            retained = int(missing[0]) if len(missing) else int(length)
            if retained < 1:
                raise ValueError("This rollout supports blocking contact edges downstream of the pusher")
            spring = (retained == length) and bool(np.any(active[i] & (kinds[i] == C.EDGE_SPRING)))
            start = pose[i, :retained + 1].copy()
            half = sizes[i, 1:retained + 1].astype(float)
            radii = np.r_[C.PUSHER_R, half]
            for j in range(1, retained + 1):
                start[j] = max(start[j], start[j - 1] + radii[j - 1] + radii[j])
            gaps = np.maximum(np.diff(start[1:]) - half[:-1] - half[1:], 0.0)
            gap = max(float(start[1] - start[0] - radii[0] - radii[1]), 0.0)
            params = C.ChainParams(
                L=retained, mass=physical["mass"][i, 1:retained + 1].astype(float),
                mu=physical["mu"][i, 1:retained + 1].astype(float), half=half, gaps=gaps,
                spring=spring, k=float(physical["k"][i, retained]) if spring else 0.0,
                actions=[tuple(map(float, actions[i]))], pusher_gap=[gap],
            )
            origin = float(rest[i] - C.box_x0(params)[-1]) if spring else 0.0
            trajectory = C.simulate(params, windows=1, init_state=(start - origin, vel[i, :retained + 1]))
            xx, vv, touching = C.grid_truth(trajectory, 0)
            x[i, :retained + 1] = xx.T + origin
            v[i, :retained + 1] = vv.T
            contact[i, :retained] = np.where(touching.T, 8.0, -8.0)
            force[i, :retained] = trajectory["fint"][0]

        def tensor(value):
            return torch.as_tensor(value, device=pm.device, dtype=pm.dtype)

        xm, vm = tensor(x / B.X_SC), tensor(v / B.V_SC)
        return xm, vm, torch.zeros_like(xm), torch.zeros_like(vm), tensor(contact), tensor(force / B.F_SC)


class SplitEstimatorSimulator(B.LBSI):
    """Use independently fitted current-state and parameter estimates."""

    def __init__(self, state, parameters):
        nn.Module.__init__(self)
        if not all(isinstance(model, B.LBSI) and model.paired for model in (state, parameters)):
            raise ValueError("Both estimators must use the action-independent loop")
        self.kind = "split_estimator_simulator"
        self.paired = True
        self.state = state
        self.parameters_estimator = parameters
        self.roll = SimulatorStoreRollout()

    def loop(self, *args, **kwargs):
        states, clamps = self.state.loop(*args, **kwargs)
        properties, _ = self.parameters_estimator.loop(*args, **kwargs)
        return [
            B.Store.from_parts(
                torch.cat([p.pm(), s.means()[..., B.NP:]], dim=-1),
                torch.cat([p.plv(), s.lvs()[..., B.NP:]], dim=-1),
                s.edge,
            )
            for s, p in zip(states, properties, strict=True)
        ], clamps
