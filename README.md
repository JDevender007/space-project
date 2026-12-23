# Uncertainty-Aware Hybrid Learning for Final Collision-Risk Prediction from Conjunction Data Messages

A final-year B.E. CSE capstone on forecasting the final collision risk of a
conjunction from early Conjunction Data Messages (CDMs), with calibrated
uncertainty and an action recommendation, built on the ESA Kelvins Collision
Avoidance Challenge dataset.

## Summary

Spacecraft operators receive a stream of CDMs for each close approach, each
carrying a collision probability (`risk`) that changes as the time to closest
approach (TCA) shrinks. This project predicts the FINAL risk of an event (the
risk at TCA) from the CDMs that arrive at least two days before TCA, using a
hybrid model: a latest-risk baseline (LRP) plus a LightGBM correction shrunk by
a tuned weight `w`, a high-risk classifier, and split / normalized conformal
intervals that turn the point forecast into a 90% risk band and an action
(PLAN MANOEUVRE / MONITOR / IGNORE) via a cost curve. A live-screening module
(sgp4 + Foster collision probability) and a Streamlit dashboard demonstrate the
same pipeline on real TLEs.

## Mission motivation

Space debris increasingly threatens operational satellites. ISRO's **Debris
Free Space Missions (DFSM)** initiative targets debris-free space operations by
2030, and **IS4OM** (ISRO System for Safe and Sustainable Space Operations
Management) performs close-approach analysis for Indian space assets. Predicting
the final risk early -- with an honest uncertainty band -- is what lets an
operator decide to manoeuvre, monitor, or ignore a conjunction, instead of
reacting to the last CDM.

## Dataset

ESA Kelvins Collision Avoidance Challenge (Zenodo record **4463683**,
<https://zenodo.org/record/4463683>): 162,634 CDMs over 13,154 labelled training
events (103 columns), plus an unlabelled public test file and its private answer
key.

Download the archive and unzip it into:

```text
data/Collision Avoidance Challenge - Dataset/kelvins_competition_data/
    train_data.csv
    test_data.csv
    test_data_private.csv
```

Event rules (from the challenge): inputs are CDMs with `time_to_tca >= 2` days;
the target is the `risk` of the CDM closest to TCA; an event is labelled when
that CDM is closer than 1 day. `risk` is log10 collision probability and
high risk means final risk >= -6.

## Installation

Python 3.11+ (tested on 3.13).

```bash
python -m pip install -r requirements.txt
```

## How to run

```bash
# full pipeline: results.csv, predictions, cost curve, model.joblib, 6 figures
python train.py --train "data/Collision Avoidance Challenge - Dataset/kelvins_competition_data/train_data.csv"

# optional: evaluate on the official test set (private labels), separate output dir
python train.py --train ".../train_data.csv" --test ".../test_data.csv" --out outputs/official_test

# ablation study + error analysis (by_group.csv, worst_events.csv)
python ablation.py

# interactive dashboard (3 tabs: forecasts, alert trade-off, live screening)
streamlit run app.py

# live screening from CelesTrak TLEs for one primary object
python -m src.screening --norad 44804 --group active --hours 24

# helper scripts used during development
python scripts/inspect_data.py     # data report
python scripts/build_features.py   # feature table
python scripts/baseline_scores.py  # baseline scores
python scripts/tune_hybrid.py      # w / mode / threshold tuning
python scripts/coverage.py         # conformal coverage

# tests
python -m pytest tests/ -q
```

## Results

Copied from `outputs/results.csv` (own event split of the training file:
6,634 train / 1,659 test events, 13 high-risk in test; seed 42). Lower score is
better; `L = MSE_HR / F2`.

| model | score | MSE_HR | F2 | recall_HR | precision_HR |
|---|---|---|---|---|---|
| LRP (latest risk) | 1.2284 | 0.4018 | 0.3271 | 0.5385 | 0.1273 |
| constant | inf | 0.3737 | 0.0000 | 0.0000 | 0.0000 |
| mean history | **0.5087** | 0.2212 | 0.4348 | 0.7692 | 0.1587 |
| HybridRiskModel | 1.2284 | 0.4018 | 0.3271 | 0.5385 | 0.1273 |
| LightGBMRiskModel | 1.2284 | 0.4018 | 0.3271 | 0.5385 | 0.1273 |

Calibration on the same split (90% intervals):

| predictor | coverage | mean width |
|---|---|---|
| HybridRiskModel + SplitConformal | 0.8855 | 2.4950 |
| HybridRiskModel + NormalizedConformal | 0.8951 | 8.7392 |
| QuantileBand | 0.9681 | 0.4162 |

Published reference numbers (official test set, a DIFFERENT evaluation -- not
comparable row by row): LRP baseline score 0.694 (MSE_HR 0.513, F2 0.739);
challenge winner 0.556 (MSE_HR 0.407, F2 0.733).

Honest reading: the tuned hybrid selected `w = 0` (see `outputs/run_info.json`),
so it collapses exactly to the LRP baseline on this split, and the mean-history
baseline beats both. The 13 high-risk test events make these scores noisy.

### Official test set (private labels)

From `outputs/official_test/results.csv` (2,167 test events, 150 high-risk;
trained on all 8,293 training events; labels from `test_data_private.csv`,
never used for tuning):

| model | score | MSE_HR | F2 | recall_HR | precision_HR |
|---|---|---|---|---|---|
| LRP (latest risk) | 0.6940 | 0.5129 | 0.7391 | 0.7667 | 0.6461 |
| constant | inf | 1.7515 | 0.0000 | 0.0000 | 0.0000 |
| mean history | 0.8827 | 0.5904 | 0.6688 | 0.7000 | 0.5676 |
| HybridRiskModel | 0.6940 | 0.5129 | 0.7391 | 0.7667 | 0.6461 |
| LightGBMRiskModel | 0.6940 | 0.5129 | 0.7391 | 0.7667 | 0.6461 |

Interval coverage on the official test set: SplitConformal 0.8759 (width
2.6657), NormalizedConformal 0.8713 (width 8.9309), QuantileBand 0.9077 (width
0.5926).

Our LRP reproduction (0.6940, MSE_HR 0.5129, F2 0.7391) matches the published
LRP baseline (0.694, 0.513, 0.739) to four decimal places, which validates the
metric and event construction against the challenge's own numbers.

## Figures

Generated at 300 dpi in `outputs/figures/`:

- `eda_*.png` -- six EDA figures (risk distribution, risk paths, CDMs per event, missing values, time to TCA, latest vs final risk).
- `fig_results_bar.png` -- model scores with the published reference rows.
- `fig_pred_vs_true.png` -- predicted vs true final risk.
- `fig_interval_examples.png` -- risk paths with the forecast and 90% band at TCA.
- `fig_coverage.png` -- empirical coverage vs nominal level.
- `fig_cost_curve.png` -- false alarms vs missed high-risk events by threshold.
- `fig_feature_importance.png` -- LightGBM feature importances.
- `fig_ablation.png` -- ablation study across seeds.

## Limitations

- **Assumed covariance in live screening.** TLEs carry no covariance, so the
  collision probability uses an assumed per-object sigma (default 0.5 km);
  real CDMs carry position covariances and would give a defensible Pc.
- **Our split differs from the official test set.** All model scores above come
  from our own event-stratified split of the training file (no leakage across
  events), not the official leaderboard test set; the published rows are a
  different evaluation and are never compared directly. The official test set
  also over-represents high-risk events (150 of 2,167), so its distribution
  differs from ours.
- **Small high-risk sample.** Only 13 high-risk events in the test split, so
  MSE_HR and F2 have wide sampling error.
- **Approximate conformal coverage.** Residuals are out-of-fold, but the
  shrinkage weight `w` was selected on the same OOF predictions, so coverage is
  only approximately honest.

## References

- ESA Kelvins Collision Avoidance Challenge dataset, Zenodo record 4463683,
  <https://zenodo.org/record/4463683>.
- T. Uriot et al., "Spacecraft collision avoidance challenge: design and
  results of a machine learning competition", 2022.
- V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random
  World*, Springer, 2005 (conformal prediction).
