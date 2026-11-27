"""Graph-addressed System I belief writes through the Inkling middle layers."""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..inkling import _XAttn, instrumented_forward
from ..inkling_quant import QuantExperts
from ..sys12 import inject_gated_lora, remove_lora
from .belief import LBSI


class InklingBeliefStore(LBSI):
    """Each graph query gets its own physical sequence.

    Its graph-attention read and current state are the two inputs to the native
    middle layers. The readout produces proposals for that query's typed fields.
    Only typed writes cross refinement passes, including when evidence arrives
    late. The learned dynamics rollout reads parameters and the current state.
    """

    def __init__(self, tm, d=128, *, seed=0, lora_rank=8):
        super().__init__(d, paired=True)
        self.kind = "arm_i_inkling"
        del self.core
        self.tm = tm.eval().requires_grad_(False)
        dev = tm.embed_tokens.weight.device
        width = tm.config.hidden_size
        scale = tm.embed_tokens.weight.detach().float().std().item()
        self.graph_read = _XAttn(d, d, d)
        self.query_proj = nn.Linear(d, width)
        self.context_proj = nn.Linear(d, width)
        self.output_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d))
        self.mode_embed = nn.Parameter(torch.randn(width, device=dev) * scale)
        for proj in (self.query_proj, self.context_proj):
            nn.init.normal_(proj.weight, std=scale / d ** 0.5)
            nn.init.zeros_(proj.bias)
        lo, hi = tm.config.loop_layer_index_start, tm.config.loop_layer_index_end
        remove_lora(tm)
        self.lora = inject_gated_lora(tm, range(lo, hi), r=lora_rank, seed=seed) if lora_rank else []
        self.to(dev)

    def train(self, mode=True):
        super().train(mode)
        # Frozen language layers use their native inference semantics throughout.
        self.tm.eval()
        return self

    def loop(self, batch, passes, ids, *args, **kwargs):
        # Identity is used by the graph mask for addressing. Numeric entity
        # assignments must have no effect on the physical estimate.
        return super().loop(batch, passes, torch.zeros_like(ids), *args, **kwargs)

    def write_future(self, store, batch, ids, *args, **kwargs):
        return super().write_future(store, batch, torch.zeros_like(ids), *args, **kwargs)

    def _adapter_names(self):
        return {name for name, p in self.named_parameters() if p.requires_grad}

    def adapter_state(self):
        names = self._adapter_names()
        return {name: p.detach().cpu() for name, p in self.named_parameters() if name in names}

    @torch.no_grad()
    def load_adapter_state(self, state):
        if set(state) != self._adapter_names():
            raise ValueError("Inkling belief adapter checkpoint does not match the model")
        params = dict(self.named_parameters())
        for name, value in state.items():
            params[name].copy_(value)

    def _core(self, embeds, refine):
        # The physical sequence is isolated from System II. Restore settings even
        # when checkpoint replay exits early or the native forward raises.
        modes = [layer.mode for layer in self.lora]
        fast = QuantExperts.FAST
        try:
            for layer in self.lora:
                layer.mode = "always"
            QuantExperts.FAST = True
            # Reconstruct native Q/K/V/MLP messages from the typed query and
            # current graph read instead of passing native hidden state forward.
            blocks = embeds[:, None, 1:].expand(-1, embeds.shape[1], -1, -1)

            def messages(layer_index):
                return self.tm.message_input(blocks, embeds, layer_index)

            hidden, _ = instrumented_forward(self.tm, embeds, stop_after_core=True, num_passes=1,
                                             initial_loop_messages=messages if refine else None)
        finally:
            QuantExperts.FAST = fast
            for layer, mode in zip(self.lora, modes):
                layer.mode = mode
        return hidden[:, -1].float()

    def step(self, store, b, ids, evtok, mask, k):
        state = self.encode_state(store, b, ids, k)
        # A half-life of one observed window limits stale evidence's influence.
        # All authorized writes still persist in the store until updated.
        age = torch.cat([state.new_zeros(state.shape[:2]), b.ev_age.to(state.dtype)], dim=1)
        bias = (-math.log(2) * age[:, None, :]).expand_as(mask)
        bias = bias.masked_fill(~mask, -torch.inf)
        # Zero unavailable values too: a masked NaN must not poison an allowed key.
        obs = torch.where(mask[..., state.shape[1]:].any(1)[..., None], evtok, 0.0)
        context = self.graph_read(state, torch.cat([state, obs], dim=1), bias)
        mode = self.mode_embed.expand(*state.shape[:2], -1)
        query = self.query_proj(state)
        prefix = self.context_proj(context)
        sequence = torch.stack([mode, prefix, query], dim=2).flatten(0, 1)
        sequence = sequence.to(self.tm.embed_tokens.weight.dtype)
        if torch.is_grad_enabled():
            # Queries have independent native sequences. Recompute one at a
            # time so frozen expert weights saved for backward fit the GPU cap.
            readout = torch.cat([
                checkpoint(self._core, query_sequence, k > 0, use_reentrant=False)
                for query_sequence in sequence.split(1)
            ])
        else:
            readout = self._core(sequence, k > 0)
        update = self.output_proj(readout).reshape_as(state)
        return self.write_state(store, state + update)
