"""Factorial diagnostic on cached VAL cases. True inputs are evaluator ceilings."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from physmem.models.v3 import belief as B, chain as C
from physmem.models.v3.analytic import AnalyticStoreRollout
from physmem.v3_chain import load
from physmem.v3_chain_eval import Classical, DELTA, F_GRID, PLAN_T, _ids, boot_ci, repeat_batch, with_action


def classical_slots(estimator, episode, window, template, length, spring):
    theta, _ = estimator.fit(episode, window)
    pm = template.clone()
    pm[0, 1:length + 1, 0] = torch.as_tensor(theta[:length])
    pm[0, 1:length + 1, 1] = torch.as_tensor(theta[length:2 * length])
    if spring:
        pm[0, length, 2] = float(theta[2 * length])
    return pm


def summarize(arms, rows):
    factual = np.array([r["errs0"] for r in rows])
    edited = np.array([r["errs1"] for r in rows])
    truth_sign = np.sign(edited.argmin(1) - factual.argmin(1))
    eligible = truth_sign != 0
    baseline = np.array(arms["learned/learned/learned"])
    reference = (np.sign(baseline[:, 1] - baseline[:, 0]) == truth_sign)[eligible].astype(float)
    ix = np.arange(len(rows))
    result = {}
    for key, decisions in arms.items():
        i0, i1 = np.array(decisions).T
        accepted = (np.sign(i1 - i0) == truth_sign)[eligible].astype(float)
        gain = (edited[ix, i1] - edited[ix, i0]) * 1e3
        result[key] = dict(actor_legal="true" not in key, a3=accepted.mean(),
                           a3_paired_delta=float((accepted - reference).mean()),
                           a3_paired_ci=boot_ci(accepted - reference),
                           ties=int((i1[eligible] == i0[eligible]).sum()),
                           endpoint=int(np.isin(i0[eligible], [0, len(F_GRID)-1]).sum()),
                           factual_mm=float(factual[ix, i0].mean() * 1e3), edit_delta_mm=float(gain.mean()),
                           edit_delta_ci_mm=boot_ci(gain), n_eligible=int(eligible.sum()))
    return result


@torch.inference_mode()
def evaluate(args):
    raw = dict(np.load(args.data / "val.npz"))
    data = B.ChainStore(str(args.data / "val.npz"), "cpu")
    rows = json.loads(args.cases.read_text())[:args.n]
    model, _ = load(args.checkpoint, "cpu")
    if not isinstance(model, B.LBSI) or not model.paired:
        raise ValueError("Expected an action-independent Arm I estimator")
    classical = Classical(raw)
    raw_keys = ("learned", "classical", "true")
    state_keys = ("learned", "tracker", "true")
    cells = tuple(product(raw_keys, state_keys))
    rollouts = {"learned": model.roll, "analytic": AnalyticStoreRollout()}
    choices = {f"{r}/{p}/{s}": [] for r in rollouts for p, s in cells}
    nc = len(F_GRID)
    win = C.N_WIN - 1
    for i, row in enumerate(rows, 1):
        e, entity, prop = row["e"], row["box"] + 1, row["prop"]
        b, lab = data.gather(torch.tensor([[e, win]]))
        length = int((b.ent_type == C.ENT_BOX).sum())
        spring = bool((b.edge_mask & (b.edges[..., 2] == C.EDGE_SPRING)).any())
        ids = _ids(1, "cpu", 777 + e)
        estimates, _ = model.loop(b, 4, ids)
        state = estimates[-1]
        x0, v0 = state.xm()[..., 0], state.vm()[..., 0]
        pm_t, valid, *_ = B.label_targets(b, lab)
        params = {
            "learned": state.pm(),
            "classical": classical_slots(classical, e, win, state.pm(), length, spring),
            "true": torch.where(valid, pm_t, state.pm()),
        }
        _, tracker_w, _ = classical._row_inputs(e, win)
        origin = raw["xhat"][e, win, 0]
        tracker = x0.clone()
        tracker[0, :length+1] = torch.as_tensor((tracker_w-origin)/B.X_SC, dtype=x0.dtype)
        tx, tv = x0.clone(), v0.clone()
        tx[0, :length+1] = lab.X[0, :length+1, 0] / B.X_SC
        tv[0, :length+1] = lab.V[0, :length+1, 0] / B.V_SC
        states = {"learned": (x0, v0), "tracker": (tracker, torch.zeros_like(v0)), "true": (tx, tv)}
        p0 = torch.cat([params[p] for p, _ in cells])
        p1 = p0.clone()
        p1[:, entity, prop] += row["sign"] * DELTA
        pm = torch.stack([p0, p1], dim=1).flatten(0, 1).repeat_interleave(nc, 0)
        x = torch.cat([states[s][0] for _, s in cells]).repeat_interleave(2*nc, 0)
        v = torch.cat([states[s][1] for _, s in cells]).repeat_interleave(2*nc, 0)
        query = with_action(repeat_batch(b, len(pm)), np.tile(F_GRID, 2*len(cells)), PLAN_T)
        for name, rollout in rollouts.items():
            pred = rollout(pm, x, v, query, ids.expand(len(pm), -1, -1))[0][:, length, -1]
            errors = (pred * B.X_SC + origin - row["goal_abs"]).abs().reshape(len(cells), 2, nc)
            for (p, s), decision in zip(cells, errors.argmin(-1).tolist()):
                choices[f"{name}/{p}/{s}"].append(decision)
        if i % 10 == 0:
            print(f"VAL decisions {i}/{len(rows)}", flush=True)
    scores = summarize(choices, rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(arms=scores, checkpoint=args.checkpoint.name, n=len(rows)), indent=2) + "\n")
    for key, val in scores.items():
        print(key, round(val["a3"], 3), round(val["factual_mm"], 2), val["ties"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/v3_chain"))
    ap.add_argument("--checkpoint", type=Path, default=Path("results/v3/checkpoints/arm_i_force_pairs_s0.pt"))
    ap.add_argument("--cases", type=Path, default=Path("results/v3/eval/simcf_val.json"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100)
    evaluate(ap.parse_args())
