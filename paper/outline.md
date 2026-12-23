# Paper outline (IEEE structure)

Status: outline written in Step 14. Every number below is copied from a file in
`outputs/` and the source file is named next to it. Where a number does not
exist yet it is `TBD` -- nothing is estimated or recalled from memory.

## Title

Uncertainty-Aware Hybrid Learning for Final Collision-Risk Prediction from
Conjunction Data Messages

## Abstract (150-200 words; numbers from `outputs/results.csv` only)

Conjunction Data Messages (CDMs) report a collision probability that changes as
the closest approach nears, and operators must decide early whether to
manoeuvre, monitor or ignore an event. We study the ESA Kelvins Collision
Avoidance Challenge dataset and forecast each event's final risk from the CDMs
received at least two days before closest approach. Our pipeline pairs a
latest-risk baseline with a LightGBM correction shrunk by a tuned weight, a
high-risk classifier, and split and normalized conformal intervals that convert
the forecast into a 90% risk band and an action recommendation through a cost
curve. On our event-stratified split of the training data (6,634 train and 1,659
test events, 13 of them high risk), the latest-risk baseline scores 1.2284 and
mean history 0.5087 under the official metric. Split conformal intervals reach
0.8855 empirical coverage at a nominal 90%, and the alert trade-off lets an
operator price missed events against false alarms. A live-screening module and
dashboard apply the same ideas to real TLEs.

## I. Introduction

- The conjunction problem: a CDM stream per event, risk updated towards TCA.
- Mission need: early, calibrated risk for manoeuvre decisions (ISRO DFSM
  goal by 2030, IS4OM close-approach analysis).
- Contributions (3):
  1. An LRP-anchored hybrid model whose correction weight is tuned on
     out-of-fold predictions, with a high-risk classifier on top.
  2. Conformal uncertainty bands feeding an explicit alert cost curve and
     action recommendation (PLAN MANOEUVRE / MONITOR / IGNORE).
  3. A live-screening module (sgp4 propagation + Foster collision probability)
     and a dashboard demonstrating the pipeline on real TLEs and uploaded CDMs.
- Note the honest negative result: on our split mean history beats the tuned
  hybrid (see Section VI).

## II. Related Work

- Kelvins Collision Avoidance Challenge and its published baselines
  (LRP 0.694, winner 0.556 on the official test set).
- Bayesian LSTM approach for collision risk (Pinto et al.) -- citation TBD.
- Conformal prediction (Vovk et al. 2005) and its split/normalized variants.
- Collision-probability methods: Foster's 2-D encounter-plane formulation used
  in the live-screening module.

## III. Dataset and Problem Formulation

- Kelvins dataset: 162,634 CDMs, 13,154 train events, 103 columns
  (`AGENTS.md` section 5; verified by `scripts/inspect_data.py`).
- Event rules: inputs `time_to_tca >= 2` days, target = risk of the CDM with
  the smallest `time_to_tca`, labelled when that CDM is `< 1` day.
- Target: final risk in log10, high risk = final risk >= -6.
- Metric: `L = MSE_HR / F2`, MSE over TRUE high-risk events only, F2 over all
  events, predictions below -6 scored as -6.001.
- Support: `outputs/figures/eda_risk_hist.png`, `eda_risk_paths.png`,
  `eda_cdms_per_event.png`, `eda_time_to_tca.png`, `eda_latest_vs_final.png`,
  `eda_missing.png`.

## IV. Method

- Module 1 -- event construction (`src/data.py`): grouping, input filtering,
  event-level split (no event_id in both sides).
- Module 2 -- features (`src/features.py`): 50 features (32 `last_*`, 5 type
  one-hots, 13 history aggregates), all computed from input CDMs only.
- Module 3 -- baselines (`src/baselines.py`): LRP, constant, mean history.
- Module 4 -- hybrid model (`src/model.py`): `forecast = latest + w * delta`,
  delta from LightGBM, w on a grid chosen by OOF score; high-risk classifier.
- Module 5 -- uncertainty (`src/uncertainty.py`): split and normalized
  conformal intervals at alpha = 0.1, quantile band.
- Module 6 -- decision (`src/decision.py`): cost curve and action thresholds.
- Module 7a -- live screening (`src/screening.py`): TLE fetch/cache, sgp4,
  altitude pre-filter, two-pass TCA refinement, Foster Pc.
- Module 7b -- dashboard (`app.py`).

## V. Experiments

- Split: own event-stratified split of `train_data.csv`, 6,634 train / 1,659
  test, 13 high-risk in test, seed 42 (`outputs/run_info.json`).
- Baselines: LRP, constant, mean history.
- Tuning: w grid, mode point/classifier, threshold (`scripts/tune_hybrid.py`).
- Ablation: 5 seeds, feature groups dropped, `w` forced to 1 for feature
  ablations (`outputs/ablation.csv`).
- Uncertainty: split vs normalized conformal vs quantile band.
- Decisions: false alarms vs missed events per threshold
  (`outputs/cost_curve.csv`).
- Hardware/software: Python 3.13, LightGBM, scikit-learn, sgp4.

## VI. Results

Results table: `outputs/results.csv` (reproduced in the README).

- LRP 1.2284, constant inf, mean history 0.5087, HybridRiskModel 1.2284,
  LightGBMRiskModel 1.2284 -- the tuned hybrid selected w = 0 and therefore
  equals LRP on this split (`outputs/run_info.json`).
- Intervals: SplitConformal coverage 0.8855 (width 2.4950), NormalizedConformal
  0.8951 (width 8.7392), QuantileBand 0.9681 (width 0.4162).
- Ablation (mean over seeds 0-4): full 0.651 +/- 0.421, raw target w=1
  2.871 +/- 0.886, no history w=1 2.741, no covariance w=1 2.908, no space
  weather w=1 3.069 (`outputs/ablation.csv`).
- Error analysis: `outputs/by_group.csv`, `outputs/worst_events.csv`.
- Official test set (`outputs/official_test/results.csv`, 2,167 events, 150
  high-risk, labels from `test_data_private.csv`, never used for tuning):
  LRP 0.6940 (MSE_HR 0.5129, F2 0.7391) reproduces the published LRP 0.694
  (0.513, 0.739); mean history 0.8827; HybridRiskModel 0.6940; coverage:
  SplitConformal 0.8759, NormalizedConformal 0.8713, QuantileBand 0.9077.
  19 of the 2,167 official test events are duplicated train events with
  target/chaser swapped (detected by CDM fingerprint), a known dataset quirk.

- Interval coverage on the official test set: SplitConformal 0.8759 (width
  2.6657), NormalizedConformal 0.8713 (width 8.9309), QuantileBand 0.9077
  (width 0.5926) -- all from `outputs/official_test/results.csv`.

## VII. Live Screening Demonstration

- Primary object CARTOSAT-3 (NORAD 44804), CelesTrak `active` group, 24 h window
  (`outputs/screening_demo.txt`, 2026-12-23).
- Pipeline: 15,739 TLEs downloaded, 11,076 after the +/-50 km altitude
  pre-filter, coarse scan at 60 s with a 5 km gate, two-pass TCA refinement,
  Foster Pc with an assumed sigma (TLEs carry no covariance:
  sigma_km = 0.5 -> sigma_x = sigma_y = 0.7071 km, hard-body radius 0.01 km).
- One conjunction found: CURIUM ONE (NORAD 60242), TCA 2026-12-23 20:24:36 UTC,
  miss 3.9595 km, relative speed 14.830 km/s, Pc 1.554e-11 (log10 Pc -10.81).
- Reproducible with
  `python -m src.screening --norad 44804 --group active --hours 24`; the
  miss distance moves slightly between runs because CelesTrak refreshes the
  TLEs.
- Dashboard: three tabs (forecasts, alert trade-off, live screening).

## VIII. Limitations and Future Work

- Assumed sigma in live screening (no covariance in TLEs); real CDMs would
  allow a covariance-based Pc.
- Own split, not the official test set; published rows are a different
  evaluation. Official test evaluation is in `outputs/official_test/` (LRP
  0.6940 there reproduces the published 0.694).
- Only 13 high-risk test events in our split (150 on the official test set)
  -> wide sampling error on the small split.
- Approximate conformal coverage (w chosen on the same OOF predictions).
- Future work: sequence models over the CDM stream (optional LSTM module),
  per-event cost asymmetry, operational CDM ingestion.

## IX. Conclusion

- The pipeline delivers calibrated forecasts, an explicit decision rule, and a
  working live-screening demo; the honest finding is that the learned
  correction does not beat simple baselines on this split, which is exactly
  what the uncertainty machinery is there to reveal.

## References

- Kelvins Collision Avoidance Challenge dataset, Zenodo 4463683.
- T. Uriot et al. 2022, spacecraft collision avoidance challenge paper.
- Vovk, Gammerman, Shafer, *Algorithmic Learning in a Random World*, 2005.
- Foster & Estes collision-probability formulation (full citation TBD).
- Pinto et al., Bayesian LSTM for collision risk (full citation TBD).

## Figure/table map

| Item | Supports |
|---|---|
| `outputs/results.csv` table | Abstract, VI |
| `fig_results_bar.png` | VI |
| `fig_pred_vs_true.png` | VI |
| `fig_interval_examples.png` | IV (Module 5), VI |
| `fig_coverage.png` | V, VI |
| `fig_cost_curve.png` | IV (Module 6), VI |
| `fig_feature_importance.png` | IV (Module 2) |
| `fig_ablation.png` | V, VI |
| `eda_*.png` | III |
