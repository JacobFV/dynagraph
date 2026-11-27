#!/usr/bin/env bash
# Run under the shared small GPU lock in the integration worktree.
set -euo pipefail
export PYTHONPATH=src MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PYTHON:-$HOME/dynagraph/.venv/bin/python}
RUN=arm_i_calibrated_rollout_s0
PARENT=results/v3/checkpoints/arm_i_state_refit_s0.pt
CK=results/v3/checkpoints/$RUN.pt
if [[ ! -f "$CK" ]]; then
    nice -n 19 "$PY" -m physmem.v3_chain train --kind arm_i_paired --run "$RUN" \
        --rollout-refit-from "$PARENT" --steps 2400 --bs 256 --lr 0.0003 --seed 0 \
        --pmin 4 --pmax 4 --cf-frac 0.5 --late-frac 0.2 --eval-every 1200
fi
nice -n 19 "$PY" -m physmem.v3_chain_eval causal --split val --n 100 --ckpt "$CK"
