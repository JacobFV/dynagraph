"""V3 §0e pre-registered selection rule (VAL only): pick the arm-I configuration for test2.
score = number of A1..A4 passed on VAL (A1: own sign >= .85 & Spearman >= .6 & other sign >= .75; A2: t03 & t06 sign
>= .80 & impulse sign >= .75; A3: action sign >= .80; A4: CI upper < 0); ties -> arm_i2. Prints the chosen run stem."""
import json
import sys

from physmem.v3_chain_eval import primary_criteria, summarize_causal


def score(path):
    s = summarize_causal(json.load(open(path)))
    criteria = primary_criteria(s)
    return sum(criteria.values()), criteria


cands = {"arm_i": "results/v3/eval/arm_i_s0_val_causal.json", "arm_i2": "results/v3/eval/arm_i2_s0_val_causal.json"}
sc = {k: score(p) for k, p in cands.items()}
best = max(sc, key=lambda k: (sc[k][0], k == "arm_i2"))
json.dump(dict(scores={k: v[1] for k, v in sc.items()}, chosen=best), open("results/v3/eval/arm_selection.json", "w"),
          indent=1)
print(best)
