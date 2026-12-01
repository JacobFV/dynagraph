# Belief-Conditioned Visuomotor System-1 Report (`PhysMem-ACT` vs `Blind-ACT`)

- **Cell:** `fixture_place` / `ur5e_2f85` (MuJoCo 4.0.1 EGL, `64×64` wrist RGB + 6-axis wrench + fingertip tactile + proprio, 10 Hz continuous control)
- **Data:** `170` train demos + `18` val demos (`100%` identical for both models)
- **Strict Actor-Legality:** Beliefs are 26-dim `[z_mu, z_sd]` inferred by `PhysMemV2` (`results/factory/models_v17`) from 1 lot-calibration interaction (zero ground-truth labels).

## Held-Out Closed-Loop TEST Results (`24` Paired Seeds `8,100,000+`)

| Policy | Val Grip-Force MAE (N) | Closed-Loop TEST Success | Damage Rate | Mass↔GripForce `r` | Counterfactual `ΔF_grip` (`mass` `-2σ→+2σ`) | Counterfactual `ΔF_grip` (`crush` `-2σ→+2σ`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Blind-ACT** (RGB+Tactile, no belief) | `11.29 N` | `0.000` | `0.333` | `+0.391` | `+0.00 N` | `+0.00 N` |
| **PhysMem-ACT** (RGB+Tactile+Typed Belief) | **`4.85 N`** | **`0.042`** | **`0.167`** | **`+0.524`** | **`+38.94 N`** | **`+16.24 N`** |
