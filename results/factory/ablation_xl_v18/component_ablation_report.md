# 28.1M Down-to-Vanilla Component Ablation Report (`PhysMemV2-XL`)

- **Dataset:** `results/factory/data/fullstack_v18` (`35` families, `37` skills, `13` typed physical slots)
- **Protocol:** Identical `24` held-out TEST cells × `16` seeds = **`384` paired closed-loop MuJoCo 4.0.1 jobs per rung** (`proxsuite 0.8.2`).

| Ablation Rung | Params | 35-Fam VAL AUC | 35-Fam VAL Brier | 24-Cell TEST Score | Δ vs Full XL | 24-Cell Scrap | Δ Scrap vs Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full PhysMemV2-XL (28.1M, Typed + K=4 Refiner + Phys + S1)** | `28,128,051` | `0.8998` | `0.1044` | **0.672** | `+0.000` | `14.3%` | `+0.0%` |
| **− S1 Tactile Regulator (28.1M Typed + K=4 + Phys, no S1)** | `28,128,051` | `0.8998` | `0.1044` | **0.677** | `+0.005` | `14.1%` | `-0.3%` |
| **− Recurrent BeliefRefiner (Typed + Phys, K=0 single-pass)** | `24,176,433` | `0.8789` | `0.1160` | **0.661** | `-0.010` | `14.3%` | `+0.0%` |
| **− Analytical Physics Margins (Typed + K=4, NoPhys)** | `28,093,289` | `0.8906` | `0.0919` | **0.675** | `+0.003` | `14.8%` | `+0.5%` |
| **− Typed Physical Slots (Opaque Generic Memory, 23.8M)** | `23,780,605` | `0.8926` | `0.1077` | **0.661** | `-0.010` | `14.6%` | `+0.3%` |
| **True Vanilla Transformer (NoMem + NoPhys, Stateless)** | `11,700,505` | `0.8833` | `0.0956` | **0.652** | `-0.020` | `15.6%` | `+1.3%` |
| **Nominal Scripted Baseline (No Neural Model)** | `0` | `—` | `—` | **0.059** | `-0.613` | `84.6%` | `+70.3%` |
