"""Summarize the complete fixed-checkpoint simulator-backed confirmation."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from physmem.v3_chain_eval import boot_ci, primary_criteria, summarize_causal
from physmem.v3_chain_report import causal_episode, paired, row_metric


ACTOR = "arm_i_state_refit_s0_simulator"
N_EPISODES = 200


def complete_records(path):
    rows = json.loads(path.read_text())
    if len(rows) != N_EPISODES or [r["e"] for r in rows] != list(range(N_EPISODES)):
        raise ValueError(f"Incomplete or reordered confirmation episodes: {path}")
    return rows


def compare(actor, reference):
    keys = ("e", "box", "prop", "sign", "goal_abs", "F_or0", "F_or1")
    if any(any(a[k] != b[k] for k in keys) for a, b in zip(actor, reference)):
        raise ValueError("Classical and learned-estimator cases do not match")
    comparison = {}
    for key, a, b in zip(("own_box_sign", "action_sign", "factual_error_m"),
                         causal_episode(actor), causal_episode(reference)):
        mean, low, high, n = paired(a, b)
        comparison[key] = dict(mean=mean, ci95=[low, high], n=n)
    return comparison


def causal_seconds(path):
    progress = re.findall(rf"causal {N_EPISODES}/{N_EPISODES} (\d+)s", path.read_text())
    if len(progress) != 1:
        raise ValueError(f"Missing unique final causal timing: {path}")
    return int(progress[0])


def report(directory, data, logs):
    records, arms = {}, {}
    for split in ("test3", "test3_L4"):
        manifest = json.loads((data / split / "manifest.json").read_text())[f"{split}.npz"]
        rows = complete_records(directory / f"{ACTOR}_exact_edges_{split}_causal.json")
        records[split] = rows
        scores = summarize_causal(rows)
        indicator = list(causal_episode(rows)[1].values())
        scores["action_sign_ci95"] = boot_ci(indicator)
        verdict = primary_criteria(scores)
        verdict["A6"] = (scores["p_err_late"] <= 1.10 * scores["p_err_ontime"]
                         and scores["p_err_late_minus_never_ci"][1] < 0)
        verdict["A7"] = scores["edge_block_frac_B2_suppressed"] >= .80 and scores["edge_block_B1_sign"] >= .80
        errors = row_metric(directory / f"{ACTOR}_{split}_full_K4.npz", k_sel=(1, 2, 3))
        if set(errors) != set(range(N_EPISODES)):
            raise ValueError(f"Incomplete factual predictions for {split}")
        arms[split] = dict(scores=scores, passed=verdict, history_error_mm=float(np.mean(list(errors.values())) * 1e3),
                           manifest=manifest)
    classical = complete_records(directory / "classical_exact_edges_test3_causal.json")
    matched = complete_records(directory / "classical_simulator_exact_edges_test3_causal.json")
    matched_scores = summarize_causal(matched)
    timing = {
        arm: causal_seconds(logs / f"confirm_{arm}_test3.log")
        for arm in ("simulator", "classical", "classical_simulator")
    }
    ratio = arms["test3_L4"]["history_error_mm"] / arms["test3"]["history_error_mm"]
    return dict(actor=arms, classical_test3=summarize_causal(classical),
                actor_minus_classical=compare(records["test3"], classical),
                classical_simulator_test3=dict(scores=matched_scores, passed=primary_criteria(matched_scores)),
                actor_minus_classical_simulator=compare(records["test3"], matched),
                causal_run_wall_seconds=timing,
                held_out_length_ratio=ratio, A8=ratio <= 1.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, default=Path("results/v3/eval"))
    parser.add_argument("--data", type=Path, default=Path("data/v3_confirm"))
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    args = parser.parse_args()
    print(json.dumps(report(args.eval, args.data, args.logs), indent=2, allow_nan=False))
