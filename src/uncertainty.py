"""Module 5: uncertainty quantification (AGENTS.md section 3).

Classes to implement (BUILD_PROMPT Step 7):
- SplitConformal        -- fitted on out-of-fold residuals (honest)
- NormalizedConformal   -- residual scaled by a difficulty estimate
- QuantileBand          -- two quantile regressors, low/high
"""
