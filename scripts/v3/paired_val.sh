#!/usr/bin/env bash
# Run in the integration tree on gb10-direct. Link data/v3_chain to the existing data.
set -euo pipefail
export PYTHONPATH=src MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PYTHON:-$HOME/dynagraph/.venv/bin/python}
RUN=arm_i_paired_s0
CHECKPOINT="results/v3/checkpoints/$RUN.pt"
mkdir -p results/v3/eval
if [[ ! -f results/v3/eval/simcf_val.json ]]; then
    nice -n 19 "$PY" -m physmem.v3_chain_eval simcf --split val --n 100
fi
if [[ ! -f "$CHECKPOINT" ]]; then
    nice -n 19 "$PY" -m physmem.v3_chain train --kind arm_i_paired --run "$RUN" \
        --cf-frac 0.5 --late-frac 0.2 --steps 4000 --bs 256 --seed 0 --pmax 5 \
        --log-every 200 --eval-every 1000
fi
nice -n 19 "$PY" -m physmem.v3_chain_eval predict --ckpt "$CHECKPOINT" --split val --passes 4
nice -n 19 "$PY" -m physmem.v3_chain_eval causal --ckpt "$CHECKPOINT" --split val --n 100
