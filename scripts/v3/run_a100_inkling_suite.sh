#!/usr/bin/env bash
# Turnkey A100 GPU Cluster Launcher for the Inkling-2-Mini System I/II Physical-Memory Ablation Suite.
#
# Tests whether explicit Typed Physical Memory + multi-pass looped recurrence works INSIDE
# the real pretrained Inkling-2-Mini foundation model (100% end-to-end --from-scratch,
# ZERO dependency on any standalone 28M PhysMemV2 checkpoint):
#
#   Arm 1: inkling_typed_p3   (Full thesis: 13 typed SI slots + 3-pass Inkling loop + 48 physics margins)
#   Arm 2: inkling_typed_p1   (Recurrence ablation: 1-pass Inkling core + 13 typed SI slots + physics)
#   Arm 3: inkling_generic_p3 (Opaque memory ablation: unstructured pooled memory + 3-pass Inkling loop)
#   Arm 4: inkling_nomem      (Stateless vanilla Inkling: LoRA + scene tokens only, no memory, no physics)
#
# Automatically parallelizes across 1, 2, or 4+ A100-80GB GPUs, generates the 35-family dataset if
# missing, and runs full closed-loop MuJoCo 4.0.1 + Zero-Shot + System-II bit-exact + Lang->Slot eval.
#
# Usage:
#   INKLING_PATH=/path/to/Inkling-2-Mini bash scripts/v3/run_a100_inkling_suite.sh
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
INKLING_PATH="${INKLING_PATH:-ckpt/Inkling-2-Mini}"
DATA_DIR="${DATA_DIR:-results/factory/data/fullstack_v18}"
OUT_ROOT="${OUT_ROOT:-results/inkling_a100}"
STEPS="${STEPS:-6000}"
BS="${BS:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-2.0e-4}"
LORA_RANK="${LORA_RANK:-16}"
D_MEM="${D_MEM:-256}"
SAVE_EVERY="${SAVE_EVERY:-500}"
EVAL_SUITE="${EVAL_SUITE:-ablation}"
EVAL_SEEDS="${EVAL_SEEDS:-8}"
DATA_WORKERS="${DATA_WORKERS:-$(nproc)}"
CACHE_FLAG="${CACHE_FLAG:---cache-core-layers}"
GRAD_CKPT_FLAG="${GRAD_CKPT_FLAG:---no-grad-ckpt}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

echo "========================================================================"
echo "[a100-inkling] Repo:          $REPO_ROOT"
echo "[a100-inkling] Inkling ckpt:  $INKLING_PATH"
echo "[a100-inkling] Dataset dir:   $DATA_DIR"
echo "[a100-inkling] Output root:   $OUT_ROOT"
echo "[a100-inkling] Hyperparams:   steps=$STEPS bs=${BS}x${GRAD_ACCUM} lr=$LR lora_rank=$LORA_RANK d=$D_MEM"
echo "[a100-inkling] A100 flags:    $CACHE_FLAG $GRAD_CKPT_FLAG $EXTRA_FLAGS"
echo "========================================================================"

# 1. Verify Inkling-2-Mini checkpoint & transformers support
if [[ ! -d "$INKLING_PATH" ]]; then
  echo "[ERROR] Inkling-2-Mini checkpoint directory not found at: $INKLING_PATH"
  echo "        Set INKLING_PATH=/path/to/Inkling-2-Mini and re-run."
  exit 1
fi
"$PYTHON" -c "import torch, mujoco, transformers; from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration; print('[check] OK: torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count(), 'mujoco', mujoco.__version__, 'transformers', transformers.__version__)"

# 2. Collect 35-family MuJoCo dataset if missing
if [[ ! -d "$DATA_DIR" ]] || [[ -z "$(ls -A "$DATA_DIR" 2>/dev/null || true)" ]]; then
  echo "[a100-inkling] Dataset $DATA_DIR not found; generating 35-family MuJoCo dataset on $DATA_WORKERS CPU cores..."
  "$PYTHON" scripts/v2/collect_fullstack.py --out "$DATA_DIR" --workers "$DATA_WORKERS"
fi

mkdir -p "$OUT_ROOT/logs"
NUM_GPUS="$("$PYTHON" -c 'import torch; print(max(torch.cuda.device_count(), 1))')"
echo "[a100-inkling] Detected $NUM_GPUS CUDA GPU(s)."

run_arm() {
  local gpu_id="$1"
  local arm_name="$2"
  shift 2
  local arm_dir="$OUT_ROOT/$arm_name"
  local log_file="$OUT_ROOT/logs/${arm_name}.log"
  if [[ -f "$arm_dir/best.pt" && "${FORCE_RETRAIN:-0}" != "1" ]]; then
    echo "[a100-inkling] Skipping $arm_name (found $arm_dir/best.pt; set FORCE_RETRAIN=1 to overwrite)"
    return 0
  fi
  echo "[a100-inkling] Launching arm=$arm_name on GPU=$gpu_id -> $log_file"
  CUDA_VISIBLE_DEVICES="$gpu_id" "$PYTHON" scripts/v3/finetune_inkling_fullstack.py \
    --inkling-path "$INKLING_PATH" \
    --data "$DATA_DIR" \
    --out-dir "$arm_dir" \
    --from-scratch \
    --d "$D_MEM" \
    --n-refine 0 \
    --steps "$STEPS" \
    --bs "$BS" \
    --grad-accum "$GRAD_ACCUM" \
    --lr "$LR" \
    --lora-rank "$LORA_RANK" \
    --save-every "$SAVE_EVERY" \
    $CACHE_FLAG \
    $GRAD_CKPT_FLAG \
    $EXTRA_FLAGS \
    "$@" > "$log_file" 2>&1
  echo "[a100-inkling] FINISHED arm=$arm_name (GPU=$gpu_id)"
}

# 3. Run all 4 controlled end-to-end Inkling-2-Mini arms (parallelized by GPU count)
if (( NUM_GPUS >= 4 )); then
  echo "[a100-inkling] Running all 4 arms IN PARALLEL across GPUs 0,1,2,3..."
  run_arm 0 inkling_typed_p3   --variant typed   --passes 3 &
  P0=$!
  run_arm 1 inkling_typed_p1   --variant typed   --passes 1 &
  P1=$!
  run_arm 2 inkling_generic_p3 --variant generic --passes 3 &
  P2=$!
  run_arm 3 inkling_nomem      --variant nomem   --passes 1 --no-phys &
  P3=$!
  wait "$P0" "$P1" "$P2" "$P3"
elif (( NUM_GPUS >= 2 )); then
  echo "[a100-inkling] Running 2 arms at a time across GPUs 0,1..."
  run_arm 0 inkling_typed_p3   --variant typed   --passes 3 &
  P0=$!
  run_arm 1 inkling_typed_p1   --variant typed   --passes 1 &
  P1=$!
  wait "$P0" "$P1"
  run_arm 0 inkling_generic_p3 --variant generic --passes 3 &
  P2=$!
  run_arm 1 inkling_nomem      --variant nomem   --passes 1 --no-phys &
  P3=$!
  wait "$P2" "$P3"
else
  echo "[a100-inkling] Running all 4 arms sequentially on GPU 0..."
  run_arm 0 inkling_typed_p3   --variant typed   --passes 3
  run_arm 0 inkling_typed_p1   --variant typed   --passes 1
  run_arm 0 inkling_generic_p3 --variant generic --passes 3
  run_arm 0 inkling_nomem      --variant nomem   --passes 1 --no-phys
fi

# 4. Head-to-head closed-loop MuJoCo 4.0.1 + Zero-Shot + System-II Bit-Exact + Lang->Slot Steering eval
echo "[a100-inkling] Launching unified closed-loop + zero-shot + System-II evaluation on GPU 0..."
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/v3/eval_inkling_closed_loop.py \
  --inkling-path "$INKLING_PATH" \
  --data "$DATA_DIR" \
  --arms \
    "inkling_typed_p3=$OUT_ROOT/inkling_typed_p3/best.pt" \
    "inkling_typed_p1=$OUT_ROOT/inkling_typed_p1/best.pt" \
    "inkling_generic_p3=$OUT_ROOT/inkling_generic_p3/best.pt" \
    "inkling_nomem=$OUT_ROOT/inkling_nomem/best.pt" \
  --suite "$EVAL_SUITE" \
  --seeds "$EVAL_SEEDS" \
  --include-zeroshot \
  $CACHE_FLAG \
  --out-dir "$OUT_ROOT/eval" \
  | tee "$OUT_ROOT/logs/eval.log"

echo "========================================================================"
echo "[a100-inkling] COMPLETE! Report written to:"
echo "  $OUT_ROOT/eval/inkling_ablation_report.md"
echo "  $OUT_ROOT/eval/inkling_ablation_report.json"
echo "========================================================================"
