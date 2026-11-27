#!/usr/bin/env bash
# Conditional VAL follow-up to paired_val.sh in the integration tree.
set -euo pipefail
export PYTHONPATH=src MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PYTHON:-$HOME/dynagraph/.venv/bin/python}
CACHE=data/force_pairs_train.npz
PARENT=results/v3/checkpoints/arm_i_paired_s0.pt
RUN=arm_i_force_pairs_s0
if [[ ${1:-} != --gpu ]]; then
    if ! "$PY" - <<'PYEOF'
import json
from physmem.v3_chain_eval import summarize_causal

with open("results/v3/eval/arm_i_paired_s0_val_causal.json") as stream:
    score = summarize_causal(json.load(stream))["sign_action"]
raise SystemExit(0 if score < 0.80 else 1)
PYEOF
    then
        echo "Force-pair follow-up requires a completed paired VAL run with A3 below 0.80" >&2
        exit 1
    fi
    [[ -f "$CACHE" ]] || nice -n 19 "$PY" -m physmem.v3_force_pairs gen --cache "$CACHE"
    exec "$HOME/dynagraph/scripts/v2/gpu_small.sh" v3_integration_force_pairs_val \
        'cd ~/dynagraph_integration && bash scripts/v3/force_pairs_val.sh --gpu'
fi
CK="results/v3/checkpoints/$RUN.pt"
[[ -f "$CK" ]] || nice -n 19 "$PY" -m physmem.v3_force_pairs train --cache "$CACHE" --checkpoint "$PARENT" --run "$RUN"
nice -n 19 "$PY" -m physmem.v3_chain_eval predict --ckpt "$CK" --split val --passes 4
nice -n 19 "$PY" -m physmem.v3_chain_eval causal --ckpt "$CK" --split val --n 100
