"""TRAIN-only force-response cache and rollout fine-tuning for the V3 chain."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .models.v3 import chain as C
from .v3_chain_eval import DELTA, F_GRID, PLAN_T, edit_plan, perturb, sim_window, true_params


def generate(data, cache, n):
    rng = np.random.default_rng(0)
    with np.load(data / "train.npz") as archive:
        z = {key: archive[key] for key in archive.files if key.startswith(("eval_", "lab_"))
             or key in ("L", "action")}
    n = min(n, len(z["L"]))
    positions = np.zeros((n, 2, 2, C.N_ENT, C.N_TAU), np.float32)
    forces = np.empty((n, 2), np.float32)
    edits = np.empty((n, 3), np.float32)
    for plan in edit_plan(z, n, 0):
        episode, box, prop, sign = (plan[key] for key in ("e", "box", "prop", "sign"))
        factual = true_params(z, episode)
        edited = perturb(factual, box, prop, sign)
        forces[episode] = rng.choice(F_GRID, size=2, replace=False)
        edits[episode] = (box + 1, prop, sign * DELTA)
        for world, params in enumerate((factual, edited)):
            for command, force in enumerate(forces[episode]):
                x, _ = sim_window(params, z, episode, C.N_WIN - 1, force, PLAN_T)
                positions[episode, world, command, :params.L + 1] = x.T
        if (episode + 1) % 128 == 0 or episode == n - 1:
            print(f"Force cache {episode + 1}/{n}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, positions=positions, forces=forces, edits=edits)
    os.replace(tmp, cache)


def fit(args):
    import torch
    import torch.nn.functional as func

    from .models.v3 import belief as B
    from .v3_chain import RESULTS, load
    from .v3_chain_eval import repeat_batch, with_action

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        cap = 5 * 2**30 / torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap))
    model, ck = load(args.checkpoint, device)
    if ck["kind"] != "arm_i_paired":
        raise ValueError("Force training requires the paired-rollout checkpoint")
    with np.load(args.cache) as cache:
        x, forces, edits = (torch.as_tensor(cache[key], device=device) for key in ("positions", "forces", "edits"))
    data = B.ChainStore(str(args.data / "train.npz"), device, max_episodes=len(x))
    opt = torch.optim.AdamW(model.roll.parameters(), lr=1e-4)
    gen = torch.Generator(device=device).manual_seed(0)
    history = []
    for step in range(1, args.steps + 1):
        episode = torch.randint(len(x), (args.batch,), device=device, generator=gen)
        window = torch.full_like(episode, C.N_WIN - 1)
        b, labels = data.gather(torch.stack([episode, window], dim=1))
        ids = torch.randn(len(episode), C.N_ENT, B.ID_D, generator=gen, device=device)
        with torch.no_grad():
            estimates, _ = model.loop(b, 4, ids)
            current = estimates[-1]
            true_params, mask, *_ = B.label_targets(b, labels)
            factual = torch.where(mask, true_params, current.pm())
            edited = factual.clone()
            ent, prop, delta = edits[episode].unbind(1)
            edited[torch.arange(len(episode), device=device), ent.long(), prop.long()] += delta
            params = torch.stack([factual, edited], dim=1).repeat_interleave(2, dim=1).flatten(0, 1)
        query = with_action(repeat_batch(b, 4), forces[episode].repeat(1, 2).flatten(), PLAN_T)
        expanded = B.Store(current.ent.repeat_interleave(4, 0), current.edge.repeat_interleave(4, 0))
        pred = model.write_future(expanded, query, ids.repeat_interleave(4, 0), params)
        pred = pred.xm().reshape(len(episode), 2, 2, C.N_ENT, C.N_TAU)[..., 1:]
        origin = data.xhat_w[episode, window, 0]
        label = (x[episode, ..., 1:] - origin[:, None, None, None, None]) / B.X_SC
        valid = ((b.ent_type == C.ENT_PUSHER) | (b.ent_type == C.ENT_BOX))[:, None, None, :, None]

        def score(a, target):
            err = func.smooth_l1_loss(a, target, beta=0.1, reduction="none")
            return (err * valid).sum() / valid.expand_as(err).sum()

        absolute = score(pred, label)
        force = score(pred.diff(dim=2), label.diff(dim=2))
        edit = score(pred.diff(dim=1), label.diff(dim=1))
        total = absolute + force + edit
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.roll.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            row = dict(step=step, absolute=absolute.item(), force=force.item(), edit=edit.item())
            history.append(row)
            print(json.dumps(row), flush=True)
    output = Path(RESULTS) / "checkpoints" / f"{args.run}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp.pt")
    digests = {}
    for key, path in (("parent", args.checkpoint), ("force_cache", args.cache)):
        with path.open("rb") as stream:
            digests[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    detail = dict(seed=0, batch=args.batch, steps=args.steps, lr=1e-4, sha256=digests, curve=history)
    torch.save({**ck, "state": model.state_dict(), "force_pair_finetune": detail}, tmp)
    os.replace(tmp, output)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    gen = sub.add_parser("gen")
    train = sub.add_parser("train")
    for command in (gen, train):
        command.add_argument("--data", type=Path, default=Path("data/v3_chain"))
        command.add_argument("--cache", type=Path, required=True)
    gen.add_argument("--episodes", type=int, default=1024)
    train.add_argument("--run", default="arm_i_force_pairs_s0")
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--steps", type=int, default=1000)
    train.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if args.mode == "gen":
        generate(args.data, args.cache, args.episodes)
    else:
        fit(args)


if __name__ == "__main__":
    main()
