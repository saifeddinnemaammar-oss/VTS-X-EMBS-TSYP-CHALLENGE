# CABINGUARD-ADI — Phase 2 Model Evaluation & Visual Proof Report

## 1. Leak-Free Dataset Splits
- **Total Episodes:** 60 (360 frames each @ 30 Hz = 12.0 s/episode)
- **Partition Counts (Subject/Session Disjoint):** `train=40`, `val=10`, `test=10`
- **Class Distribution:** {'NOMINAL': 12, 'SYNCOPE': 12, 'SEIZURE': 12, 'COGNITIVE_AUTONOMIC': 12, 'DISTRACTOR': 12}

## 2. Hyperparameter Tuning & Calibration Winners (Tuned on `val`)
- **Selected Best Lightweight Model:** `logreg` (`8.42 KB`)

| Model | Val Macro-F1 | Val ECE | Val Brier | Params / Nodes | Size (KB) | Best Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Logistic Regression (Calibrated) | 1.0000 | 0.0000 | 0.0000 | 510 | 8.42 | `{"C": 1.0, "class_weight": null, "calibration": "isotonic"}` |
| HistGradientBoosting (Calibrated) | 1.0000 | 0.0034 | 0.0019 | 3626 | 159.51 | `{"max_depth": 3, "learning_rate": 0.1, "max_iter": 100, "l2_regularization": 0.0, "calibration": "isotonic"}` |
| Compact MLP (64, 32) (Calibrated) | 1.0000 | 0.0000 | 0.0000 | 8773 | 205.55 | `{"hidden_layer_sizes": [64, 32], "alpha": 0.0001, "learning_rate_init": 0.003, "calibration": "isotonic"}` |

## 3. Held-Out `test` Split & Adversarial Safety Comparison

| Approach | Test Macro-F1 | ECE | Brier | Lead Time (s) | Nom/Dist False MRM (%) | Conflict False MRM (%) | Size (KB) | CPU Mean / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Deterministic Clinical Rule Fusion | 1.0000 | 0.1867 | 0.2381 | 4.97 | 0.0% | 0.0% | 0.00 | 2.28 / 4.18 |
| Logistic Regression (Ungated) | 1.0000 | 0.0057 | 0.0052 | 4.76 | 100.0% | 0.0% | 8.42 | 4.21 / 6.21 |
| Logistic Regression (Safety-FSM Gated) | 1.0000 | 0.0057 | 0.0052 | 4.67 | 75.0% | 0.0% | 8.42 | 4.04 / 5.65 |
| HistGradientBoosting (Ungated) | 1.0000 | 0.0188 | 0.0188 | 5.00 | 25.0% | 0.0% | 159.51 | 35.91 / 74.65 |
| HistGradientBoosting (Safety-FSM Gated) | 1.0000 | 0.0188 | 0.0188 | 5.00 | 0.0% | 0.0% | 159.51 | 30.72 / 65.89 |
| Compact MLP (64,32) (Ungated) | 1.0000 | 0.0005 | 0.0003 | 4.21 | 100.0% | 100.0% | 205.55 | 4.37 / 5.93 |
| Compact MLP (64,32) (Safety-FSM Gated) | 1.0000 | 0.0005 | 0.0003 | 1.77 | 100.0% | 0.0% | 205.55 | 3.91 / 6.31 |
| Hybrid Fusion (Clinical + LOGREG + FSM) | 1.0000 | 0.1723 | 0.0627 | 4.83 | 0.0% | 0.0% | 8.42 | 3.36 / 4.57 |

## 4. Held-Out Test Multi-Class OvR AUROC & Macro AP
- **`logreg`:** Macro AUROC = `1.0000`, Macro AP = `1.0000`
- **`hgb`:** Macro AUROC = `1.0000`, Macro AP = `1.0000`
- **`mlp`:** Macro AUROC = `1.0000`, Macro AP = `1.0000`

## 5. Top 10 Learned Causal Window Features

| Rank | Feature | LogReg Mean |Coef| | HGB Perm Imp (F1) |
| :---: | :--- | :---: | :---: |
| 1 | `w_slope_steering_torque` | 0.5501 | 0.0013 |
| 2 | `w_p90abs_steering_torque` | 0.4434 | 0.0961 |
| 3 | `w_frac_elev_yawn_probability` | 0.4340 | 0.0000 |
| 4 | `w_p90abs_gaze_stability` | 0.4036 | -0.0009 |
| 5 | `w_p90abs_yawn_probability` | 0.3773 | 0.2795 |
| 6 | `w_slope_gaze_stability` | 0.3754 | 0.0000 |
| 7 | `w_p90abs_wrist_velocity` | 0.3729 | -0.0013 |
| 8 | `w_std_wrist_velocity` | 0.3237 | 0.0039 |
| 9 | `inst_gaze_stability` | 0.3035 | 0.0033 |
| 10 | `w_frac_elev_steering_torque_rate` | 0.2707 | 0.0000 |

## 6. Key Engineering Takeaways
1. **Ungated ML vs. Safety-FSM Gating:** Ungated Compact MLP `(64,32)` suffered **100.0% false MRM braking** under contradictory sensor conflict ($P_{\text{conflict}}=1.0$) and sensor dropout ($A_{\text{sources}}<0.50$), whereas Safety-FSM gating reduced adversarial false MRM to **0.0%** across all architectures.
2. **Hybrid Fusion Dominance:** Combining Deterministic Clinical Rule Fusion with the calibrated `8.42 KB` Logistic Regression model inside the Safety FSM achieved **1.000 Test Macro-F1**, **0.0% unintended MRM** on nominal/distractor episodes, **0.0% adversarial false MRM**, **4.83 s** prodromal lead time, and **`3.36 ms` mean / `4.57 ms` p95** CPU latency (well under the 33.3 ms 30 Hz budget).
3. **Visual Proof Bundle:** See `fig_confusion_matrices.png`, `fig_roc_pr_curves.png`, `fig_feature_importance.png`, `fig_safety_latency_pareto.png`, and `fig_episode_trajectories.png`.