"""Measure planner sensitivity to arbitrary numeric entity IDs on VAL."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from decompose_decisions import summarize
from physmem.models.v3 import belief as B, chain as C
from physmem.models.v3.analytic import AnalyticStoreRollout
from physmem.v3_chain import load
from physmem.v3_chain_eval import DELTA, F_GRID, PLAN_T, _ids, repeat_batch, with_action


@torch.inference_mode()
def evaluate(args):
    data = B.ChainStore(str(args.data / "val.npz"), "cpu")
    rows = json.loads(args.cases.read_text())[:100]
    model, _ = load(args.checkpoint, "cpu")
    analytic = AnalyticStoreRollout()
    cuda_ids = np.load(args.cuda_ids) if args.cuda_ids else None
    width = 8 + 1 + int(cuda_ids is not None)
    arms = {}
    nc, window = len(F_GRID), C.N_WIN - 1
    for i, row in enumerate(rows, 1):
        e, prop, entity = row["e"], row["prop"], row["box"] + 1
        b, _ = data.gather(torch.tensor([[e, window]]))
        length = int((b.ent_type == C.ENT_BOX).sum())
        vectors = [_ids(1, "cpu", 777 + e + 100000 * j) for j in range(8)]
        vectors.append(torch.zeros_like(vectors[0]))
        if cuda_ids is not None:
            vectors.append(torch.from_numpy(cuda_ids[e:e+1]))
        ids = torch.cat(vectors)
        estimates, _ = model.loop(repeat_batch(b, width), 4, ids)
        st = estimates[-1]
        factual, edited = st.pm(), st.pm().clone()
        edited[:, entity, prop] += row["sign"] * DELTA
        pm = torch.stack([factual, edited], dim=1).flatten(0, 1).repeat_interleave(nc, 0)
        x, v = st.xm()[..., 0], st.vm()[..., 0]
        tracker = b.xhat.clone()
        tracker[:, 1:length+1] = torch.where(b.age[:, 1:length+1] < 10, tracker[:, 1:length+1], -torch.inf)
        tracker = (tracker / B.X_SC).expand_as(x)
        tiled = with_action(repeat_batch(b, len(pm)), np.tile(F_GRID, 2 * width), PLAN_T)
        origin = float(data.xhat_w[e, window, 0])
        configs = (("learned", model.roll, x, v), ("analytic", analytic, tracker, torch.zeros_like(v)))
        # Missing tracker values fall back to the nearest nonpenetrating coordinate.
        # The analytic rollout projects these coordinates onto contact in edge order.
        for kind, rollout, xs, vs in configs:
            predictions = rollout(pm, xs.repeat_interleave(2 * nc, 0), vs.repeat_interleave(2 * nc, 0),
                                  tiled, ids.repeat_interleave(2 * nc, 0))[0][:, length, -1]
            err = (predictions * B.X_SC + origin - row["goal_abs"]).abs().reshape(width, 2, nc)
            settings = {"single": err[0], "averaged": err[:8].mean(0), "zero": err[8]}
            if cuda_ids is not None:
                settings["cuda_assignment"] = err[9]
            for setting, error in settings.items():
                name = "learned/learned/learned" if (kind, setting) == ("learned", "single") else f"{kind}/{setting}"
                arms.setdefault(name, []).append(error.argmin(-1).tolist())
        if i % 20 == 0:
            print(f"Identity VAL cases {i}/{len(rows)}", flush=True)
    scores = summarize(arms, rows)
    args.output.write_text(json.dumps(dict(arms=scores, n=len(rows)), indent=2) + "\n")
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/v3_chain"))
    ap.add_argument("--checkpoint", type=Path, default=Path("results/v3/checkpoints/arm_i_force_pairs_s0.pt"))
    ap.add_argument("--cases", type=Path, default=Path("results/v3/eval/simcf_val.json"))
    ap.add_argument("--cuda-ids", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    evaluate(ap.parse_args())
