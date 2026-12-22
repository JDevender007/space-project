"""Collision-risk prediction package.

Modules 1-7 of the project (see AGENTS.md section 3):

- src.data          Module 1: load CDMs and build events
- src.features      Module 2: feature engineering
- src.baselines     Module 3: latest-risk and other baselines
- src.model         Module 4: hybrid risk model
- src.uncertainty   Module 5: conformal / quantile intervals
- src.decision      Module 6: action thresholds and cost curve
- src.screening     Module 7a: live TLE conjunction screening
- src.metrics       official Kelvins score and helpers
- src.plots         every figure for the paper
- src.sequence_model  optional LSTM (PyTorch)
"""
