#!/usr/bin/env bash
# Fixed checkpoint confirmation. Run this in the integration worktree.
set -euo pipefail
export CUDA_VISIBLE_DEVICES= PYTHONPATH=src MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PYTHON:-$HOME/dynagraph/.venv/bin/python}
SPLIT=${1:?test3 or test3_L4 required}
ACTOR=results/v3/checkpoints/arm_i_state_refit_s0.pt
case "$SPLIT" in
    test3|test3_L4) ;;
    *) exit 2 ;;
esac
D="data/v3_confirm/$SPLIT"
printf '%s  %s\n' 'e488fc2da5d12d339e78f14cd71e15281e11389129f5b065653b877f8ef58f6d' "$ACTOR" | sha256sum -c -
case "${2:-}" in
    --classical|--classical-simulator)
        test "$SPLIT" = test3
        until [[ -f results/v3/eval/simcf_exact_edges_test3.ready ]]; do sleep 10; done
        rollout=()
        [[ "$2" != --classical-simulator ]] || rollout=(--simulator-rollout)
        exec nice -n 19 "$PY" -m physmem.v3_chain_eval causal --split test3 --data "$D" --ckpt classical \
            --n 200 --exact-edge-removal "${rollout[@]}"
        ;;
    "") ;;
    *) exit 2 ;;
esac
if [[ ! -f "$D/$SPLIT.npz" ]]; then
    nice -n 19 "$PY" -m physmem.v3_chain gen --out "$D" --split "$SPLIT" --n 200
fi
if [[ ! -f "results/v3/eval/simcf_exact_edges_$SPLIT.ready" ]]; then
    nice -n 19 "$PY" -m physmem.v3_chain_eval simcf --data "$D" --split "$SPLIT" --n 200 --exact-edge-removal
    touch "results/v3/eval/simcf_exact_edges_$SPLIT.ready"
fi
nice -n 19 "$PY" -m physmem.v3_chain_eval causal --split "$SPLIT" --data "$D" --n 200 \
    --ckpt "$ACTOR" --simulator-rollout --exact-edge-removal
nice -n 19 "$PY" -m physmem.v3_chain_eval predict --split "$SPLIT" --data "$D" \
    --ckpt "$ACTOR" --simulator-rollout --passes 4
