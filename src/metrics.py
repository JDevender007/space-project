"""Official Kelvins challenge score and helpers (AGENTS.md section 5).

Functions to implement (BUILD_PROMPT Step 5):
- f_beta(true_hr, pred_hr, beta=2.0)
- challenge_score(r_true, r_pred) -> {score, mse_hr, f2, recall_hr,
  precision_hr, n_true_hr}
- interval_coverage(y, lo, hi)

Score L = MSE_HR / F2 (lower is better). MSE_HR uses ONLY events whose
TRUE risk >= -6. Predictions below -6 are set to -6.001.
"""
