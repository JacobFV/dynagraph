# Running the `Inkling-2-Mini` System I/II Physical-Memory Ablation Suite on an A100 Cluster

This runbook tests the core research thesis **directly inside the real pretrained `Inkling-2-Mini` looped foundation model** — with **zero dependency on any standalone 28M `PhysMemV2` checkpoint** (`--from-scratch` end-to-end training of the tactile encoder + typed slots jointly with `Inkling-2-Mini`'s looped core).

---

## 1. Scientific Question & Controlled 4-Arm Matrix

All 4 arms share the **identical frozen `Inkling-2-Mini` backbone**, identical `LoRA rank=16` (`gated` position-masking so System-II language stays `rtol=0, atol=0` bit-exact), identical 35-family MuJoCo dataset, identical optimizer/batch size, and identical held-out TEST seeds (`8,500,000+`):

| Arm | Flags | What It Tests |
|---|---|---|
| **`inkling_typed_p3`** | `--variant typed --passes 3` | **Full thesis:** 13 explicit typed SI physical slots cross-attended across all 3 native Inkling looped passes + 48 analytical physics margins |
| **`inkling_typed_p1`** | `--variant typed --passes 1` | **Recurrence ablation:** Does multi-pass looping (`3` vs `1`) inside `Inkling-2-Mini` actually improve physical belief refinement and closed-loop yield? |
| **`inkling_generic_p3`** | `--variant generic --passes 3` | **Typed vs. opaque memory ablation:** Unstructured pooled latent vector inside `Inkling-2-Mini` (no SI slots, no language-to-slot editability) |
| **`inkling_nomem`** | `--variant nomem --passes 1 --no-phys` | **True stateless vanilla Inkling:** Position-gated LoRA + scene tokens only (zero physical memory, zero physics margins) |

*(Optional 5th control: `--lora-mode always` verifies that ungated LoRA corrupts System-II language outputs while `gated` preserves `max_abs_diff = 0.0`.)*

---

## 2. Cluster Environment Setup (A100-80GB Linux)

```bash
# 1. Clone repo & create Python 3.12 virtualenv
git clone https://github.com/JacobFV/dynagraph.git
cd dynagraph
python3 -m venv .venv && source .venv/bin/activate

# 2. System OpenGL / EGL libraries for headless MuJoCo 4.0.1
# (Skip on managed Slurm clusters that already expose libEGL/libGL)
sudo apt-get update && sudo apt-get install -y libegl1 libgl1 libglfw3 libosmesa6-dev

# 3. Install PyTorch (CUDA), dynagraph + humanoid proxsuite QP solver
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[all]"

# 4. Install the Inkling-enabled transformers wheel (requires Inkling2LoopForConditionalGeneration)
# Verify with:
python3 -c "from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration; print('Inkling OK')"
```

### Required External Assets on the Cluster
1. **`Inkling-2-Mini` checkpoint** (e.g. `ckpt/Inkling-2-Mini`, `~19 GB`) — pass via `INKLING_PATH=/path/to/Inkling-2-Mini`.
2. **MuJoCo Menagerie robot XMLs** (`unitree_g1`, `universal_robots_ur5e`, `franka_emika_panda`, `robotiq_2f85`, `stanford_tidybot`, `unitree_z1`) — set `export PHYSMEM_ASSETS=/path/to/assets` (containing `menagerie/...`).
3. **35-family dataset** (`results/factory/data/fullstack_v18`, `~2.2 GB`) — either `rsync` from `gb10-direct:~/dynagraph-cluster/results/factory/data/fullstack_v18` OR let `run_a100_inkling_suite.sh` auto-generate it on the cluster's CPU cores via `scripts/v2/collect_fullstack.py`.

---

## 3. One-Command Launch (1×, 2×, or 4× A100-80GB)

The launcher automatically detects GPU count and runs all 4 arms **in parallel on 4× A100s** (1 arm per GPU), 2-at-a-time on 2× A100s, or sequentially on 1× A100 — then runs the full head-to-head closed-loop + zero-shot + System-II bit-exact + Language→Slot causal steering benchmark:

```bash
export PHYSMEM_ASSETS=/path/to/assets
export INKLING_PATH=/path/to/Inkling-2-Mini

# Default full A100-80GB run (6,000 steps, eff bs=64, HBM core expert caching ON, grad-ckpt OFF)
bash scripts/v3/run_a100_inkling_suite.sh
```

### Quick Smoke Test First (5 minutes on 1× A100)
```bash
STEPS=200 SAVE_EVERY=100 EVAL_SUITE=quick EVAL_SEEDS=4 \
  INKLING_PATH=/path/to/Inkling-2-Mini \
  bash scripts/v3/run_a100_inkling_suite.sh
```

### High-Scale Publication Run (15,000 steps, full 46-cell + 6 zero-shot robots)
```bash
STEPS=15000 BS=16 GRAD_ACCUM=4 LORA_RANK=16 EVAL_SUITE=full EVAL_SEEDS=8 \
  INKLING_PATH=/path/to/Inkling-2-Mini \
  bash scripts/v3/run_a100_inkling_suite.sh
```

### A100-40GB Note
If running on **40 GB A100s** instead of 80 GB A100s, disable HBM core-layer caching and keep gradient checkpointing enabled (`~22 GiB` VRAM per GPU):
```bash
CACHE_FLAG="" GRAD_CKPT_FLAG="" BS=8 GRAD_ACCUM=8 \
  INKLING_PATH=/path/to/Inkling-2-Mini \
  bash scripts/v3/run_a100_inkling_suite.sh
```

---

## 4. Expected Memory & Throughput on A100-80GB

| Config | VRAM / GPU | Step Time (eff bs=64) | 6,000 Steps Wall-Clock (4× A100) |
|---|---:|---:|---:|
| `--cache-core-layers --no-grad-ckpt` (80 GB A100 default) | `~44–56 GiB` | `~0.4–0.7 s` | `~45–70 min` (all 4 arms parallel) |
| `--cache-core-layers` + grad ckpt (safer for `passes=3`) | `~36–42 GiB` | `~0.6–0.9 s` | `~60–90 min` (all 4 arms parallel) |
| Packed experts + grad ckpt (40 GB A100 / GB10) | `~21–24 GiB` | `~1.8–3.2 s` | `~3–5 hrs` |

---

## 5. Slurm Job Example (`sbatch`)

```bash
#!/bin/bash
#SBATCH --job-name=dynagraph-inkling-sys12
#SBATCH --gpus=a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm_%j.out

source .venv/bin/activate
export PHYSMEM_ASSETS=/scratch/$USER/dynagraph_assets
export INKLING_PATH=/scratch/$USER/ckpt/Inkling-2-Mini
bash scripts/v3/run_a100_inkling_suite.sh
```

---

## 6. Outputs Produced

- `results/inkling_a100/<arm>/{best.pt,latest.pt,status.json}` — self-contained checkpoints (`~40–65 MB` each; reloadable without any standalone 28M model)
- `results/inkling_a100/eval/inkling_ablation_report.{md,json}` — publication table comparing:
  - 35-family held-out VAL AUC & Brier across all 4 `Inkling-2-Mini` arms
  - Closed-loop paired MuJoCo 4.0.1 yield & scrap vs. Scripted and Hand-Tuned Adaptive baselines
  - Zero-shot unseen-robot transfer (`Franka Panda`, `Stanford TidyBot`, `Unitree Z1`)
  - Exact System-II language preservation (`max_abs_diff = 0.0` across 5 technical/general probes)
  - System-II natural language → System-I physical-slot causal steering (`Δ P(damage)` under operator fragility vs. rigid instructions)
