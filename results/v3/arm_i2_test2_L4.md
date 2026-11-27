# V3 §0 report, split `test2_L4`, cond `full`, K=4

## Final-position error (mm, rows with history k ≥ 1; per-episode mean, seeds averaged)

| model | mean | Δ vs I2 [95% CI] | n |
|---|---|---|---|
| I2 | 19.1 | – | 300 |

## Causal acceptance (per seed) and closed loop

| run | sign_own_final | corr_own_final | ratio_own_final | sign_other_final | sign_own_t06 | sign_own_t03 | sign_imp_in | sign_action | real_cf_edit_minus_noedit_mm | real_cf_ci_mm | closed_loop_err_mm | closed_loop_succ15 | p_err_ontime | p_err_late | p_err_never | edge_block_frac_B2_suppressed | edge_block_B1_sign |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm_i2_s0 | 0.900 | 0.839 | 0.521 | 0.876 | 0.899 | 0.975 | 0.776 | 0.473 | -0.530 | [-1.7, +0.6] | 19.280 | 0.510 | 0.619 | 0.622 | 0.627 | 0.024 | 0.385 |
| arm_i2_s1 | 0.863 | 0.758 | 0.436 | 0.824 | 0.848 | 0.938 | 0.769 | 0.394 | 0.200 | [-0.7, +1.2] | 19.528 | 0.495 | 0.628 | 0.631 | 0.635 | 0.009 | 0.436 |
| arm_i2_s2 | 0.762 | 0.637 | 0.191 | 0.790 | 0.797 | 0.800 | 0.706 | 0.261 | 0.795 | [-0.4, +2.0] | 19.954 | 0.515 | 0.628 | 0.628 | 0.633 | 0.008 | 0.374 |
| classical | 0.938 | 0.829 | 0.809 | 0.931 | 0.937 | 0.975 | – | 0.745 | -1.017 | [-2.2, +0.3] | 12.325 | 0.745 | – | – | – | – | – |
| oracle | 0.988 | 0.969 | 1.001 | 0.979 | 0.987 | 1.000 | – | 0.848 | -2.043 | [-3.4, -0.8] | 9.854 | 0.790 | – | – | – | – | – |

## Paired differences vs I2 (episodes; seeds averaged)

| model | own-box sign agreement Δ | action sign agreement Δ | closed-loop error Δ (mm) |
|---|---|---|---|
| classical | +0.096 [+0.033, +0.158] (n=80) | +0.370 [+0.289, +0.448] (n=165) | -7.263 [-9.819, -4.636] (n=200) |
| oracle | +0.146 [+0.083, +0.208] (n=80) | +0.473 [+0.404, +0.541] (n=165) | -9.734 [-12.002, -7.465] (n=200) |

## Conditions / depth (per run; rows k >= 1)

| run | cond | K | final err mm | final sd mm | cov80 final | mass abs err | friction abs err | k abs err | mass corr | friction corr |
|---|---|---|---|---|---|---|---|---|---|---|
| arm_i2_s0 | full | 4 | 17.7 | 23.7 | 0.838 | 0.574 | 0.673 | 0.706 | 0.464 | 0.367 |
| arm_i2_s1 | full | 4 | 19.1 | 24.5 | 0.812 | 0.574 | 0.686 | 0.668 | 0.456 | 0.344 |
| arm_i2_s2 | full | 4 | 20.3 | 32.6 | 0.884 | 0.561 | 0.689 | 0.671 | 0.481 | 0.340 |
