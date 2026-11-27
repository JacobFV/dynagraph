"""TRAIN-only state refit of an Arm I checkpoint with its rollout frozen."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from physmem.models.v3 import belief as B, chain as C
from physmem.v3_chain import load
from physmem.v3_chain_eval import _ids


@torch.inference_mode()
def state_errors(model, data, episodes):
    rows = torch.tensor([[i, C.N_WIN - 1] for i in episodes], device=data.device)
    b, lab = data.gather(rows)
    ids = torch.cat([_ids(1, data.device, 777 + e) for e in episodes])
    states, _ = model.loop(b, 4, ids)
    boxes = b.ent_type == C.ENT_BOX
    pred_x = states[-1].xm()[..., 0] * B.X_SC
    pred_v = states[-1].vm()[..., 0] * B.V_SC
    return dict(pose_mae_mm=float((pred_x - lab.X[..., 0])[boxes].abs().mean() * 1e3),
                velocity_mae_mm_s=float((pred_v - lab.V[..., 0])[boxes].abs().mean() * 1e3))


def fit(args):
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 5 * 2**30 / total))
    model, checkpoint = load(args.checkpoint, device)
    if not isinstance(model, B.LBSI) or not model.paired or model.kind == "arm_i_inkling":
        raise ValueError("Expected a compact action-independent Arm I checkpoint")
    model.roll.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    rng = torch.Generator(device=device).manual_seed(0)
    data = B.ChainStore(str(args.data / "train.npz"), device)
    val = B.ChainStore(str(args.data / "val.npz"), device)
    episodes = [r["e"] for r in json.loads(args.cases.read_text())[:100]]
    source_metrics = state_errors(model, val, episodes)
    rows = data.rows()
    for step in range(1, args.steps + 1):
        r = rows[torch.randint(len(rows), (args.batch,), device=device, generator=rng)]
        b, labels = data.gather(r)
        ids = torch.randn(args.batch, C.N_ENT, B.ID_D, generator=rng, device=device)
        late = torch.zeros_like(b.ev_mask)
        width = C.N_ENT * C.N_MOD
        delayed = torch.rand(args.batch, 1, generator=rng, device=device) < 0.2
        late[:, :width] = b.ev_mask[:, :width] & delayed
        states, _ = model.loop(b, 4, ids, late_ev=late, late_from=2)
        targets = B.label_targets(b, labels)
        box = b.ent_type == C.ENT_BOX
        loss = sum((1.0 if i == 3 else 0.3) * B.estimator_stage_loss(st, targets, box, 1.0)[0]
                   for i, st in enumerate(states))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (1, args.steps) or step % 200 == 0:
            print(json.dumps({"step": step, "loss": float(loss.detach())}), flush=True)
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    meta = dict(seed=0, steps=args.steps, batch=args.batch, lr=3e-4, parent_sha256=digest,
                parent=source_metrics, refit=state_errors(model, val, episodes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp.pt")
    torch.save({**checkpoint, "state": model.state_dict(), "state_refit": meta}, tmp)
    tmp.replace(args.output)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/v3_chain"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/v3/checkpoints/arm_i_force_pairs_s0.pt"))
    parser.add_argument("--cases", type=Path, default=Path("results/v3/eval/simcf_val.json"))
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    fit(parser.parse_args())
