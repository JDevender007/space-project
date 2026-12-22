"""Every figure for the paper (AGENTS.md section 3).

All plots are functions here; notebooks and train.py only call them.
Rules: 300 dpi PNG, axis labels with units, readable in black and white,
saved into outputs/figures/ (FIG_DIR).

Functions to implement:
- Step 3 (EDA): eda_risk_hist, eda_cdms_per_event, eda_time_to_tca,
  eda_missing, eda_risk_paths, eda_latest_vs_final
- Step 9 (results): fig_results_bar, fig_pred_vs_true,
  fig_interval_examples, fig_coverage, fig_cost_curve,
  fig_feature_importance
- Step 10: fig_ablation
"""
