# AGENTS.md — rules for every agent working on this repository

OpenCode loads this file automatically. Follow it in every session.

## 1. What this project is

**Title:** Uncertainty-Aware Hybrid Learning for Final Collision-Risk
Prediction from Conjunction Data Messages

**Goal:** Given all Conjunction Data Messages (CDMs) of a satellite
close-approach event that were received at least 2 days before the time
of closest approach (TCA), predict the log10 collision risk in the event's
final CDM. Flag events whose final risk is >= -6 (probability >= 1e-6).
Give every forecast a calibrated 90% interval and an action
(IGNORE / MONITOR / PLAN MANOEUVRE). Add a live module that screens a real
Indian satellite against public TLE data.

**Author context:** final-year B.E. CSE project, IFET College of
Engineering, Villupuram, Tamil Nadu. Must run on a laptop CPU or free
Google Colab. Results go into an IEEE-format paper.

## 2. Hard rules (never break these)

1. **Never invent numbers.** Every number in README, results tables, plots
   or the paper must come from a script in this repo that was actually
   run. If a result is not available yet, write `TBD`.
2. **No data leakage.** Split by `event_id`. A CDM from one event must
   never appear in both train and test. Never use CDMs with
   `time_to_tca < 2` as model inputs.
3. **Do not change the metric.** The score is the official Kelvins score
   (section 5). Do not "improve" it.
4. **Always compare with the latest-risk baseline (LRP).** Every results
   table must include it. If our model does not beat it, say so plainly.
5. **Small, testable steps.** After each change run
   `python -m pytest -q` (and `python train.py --synthetic` once the
   pipeline exists). Do not move on while tests fail.
6. **Do not delete the user's files or data.** Never run `rm -rf` on
   `data/` or `outputs/`. Ask before deleting anything.
7. **No secrets in code.** API keys and Space-Track passwords come from
   environment variables or a local `.env` that is in `.gitignore`.
8. **Explain assumptions.** TLEs have no covariance, so any position
   uncertainty used for collision probability is an assumption. Print it,
   log it, and show it in the dashboard.
9. **Stay inside the stack in section 4.** Ask before adding any other
   dependency.

## 3. Folder structure (keep exactly this)

```
collision-risk-ml/
├── AGENTS.md
├── opencode.json
├── README.md
├── requirements.txt
├── .gitignore                # data/, outputs/, .env, __pycache__/, *.joblib
├── data/                     # train_data.csv, test_data.csv (not in git)
├── outputs/                  # results, plots, models (not in git)
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py             # all constants and paths in one place
│   ├── data.py               # Module 1
│   ├── features.py           # Module 2
│   ├── baselines.py          # Module 3
│   ├── model.py              # Module 4
│   ├── uncertainty.py        # Module 5
│   ├── decision.py           # Module 6
│   ├── screening.py          # Module 7a
│   ├── metrics.py            # official score + helpers
│   ├── plots.py              # every figure for the paper
│   └── sequence_model.py     # optional LSTM (PyTorch)
├── train.py                  # runs Modules 1-6, writes outputs/
├── ablation.py               # ablation experiments
├── app.py                    # Module 7b Streamlit dashboard
├── tests/
│   ├── test_metrics.py
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_screening.py
└── paper/
    ├── outline.md
    └── figures/              # copied from outputs/figures
```

## 4. Tech stack

- Python 3.11 or 3.12, virtual environment in `.venv/`
- numpy, pandas, scikit-learn (HistGradientBoosting), scipy, joblib
- matplotlib (all plots; no seaborn)
- lightgbm (comparison model)
- sgp4 (orbit propagation), requests (TLE download)
- streamlit (dashboard)
- pytest (tests)
- optional: torch (LSTM only)

## 5. Domain facts the code must respect

- Dataset: ESA Kelvins Collision Avoidance Challenge, Zenodo record
  4463683. Training file: 162,634 CDMs, 13,154 events, 103 columns.
  Test file: 24,484 CDMs, 2,167 events, hand-picked to over-represent
  high-risk events.
- `risk` is log10 probability. Values at -30 or below are common; -30 is
  the most frequent final value.
- Event rules: inputs = CDMs with `time_to_tca >= 2`; target = `risk` of
  the CDM with the smallest `time_to_tca`; labelled events need that last
  CDM to have `time_to_tca < 1`.
- High risk: final risk >= -6.
- Official score (lower is better): `L = MSE_HR / F2`
  - `MSE_HR` = mean squared error only over events whose TRUE risk >= -6
  - `F2` = F-beta with beta = 2 over all events; positive class = high
    risk; `F2 = 5PR / (4P + R)`
  - predictions below -6 are set to -6.001 (as in the challenge paper)
- Published reference numbers on the official test set:
  LRP baseline 0.694 (MSE_HR 0.513, F2 0.739); winner 0.556
  (MSE_HR 0.407, F2 0.733). Only 12 of 97 teams beat LRP.

## 6. Code style

- Type hints and a docstring on every public function.
- Constants in `src/config.py`, not scattered.
- `random_state=42` everywhere for reproducibility.
- Functions small enough to test; no logic hidden inside notebooks.
- Log what each script does (`logging`, level INFO).
- Plots: 300 dpi PNG, axis labels with units, readable in black and white.

## 7. How to work

1. Read the step in `BUILD_PROMPT.md` you were given.
2. In Plan mode, list the files you will create or change and how you
   will test them. Wait for approval.
3. In Build mode, implement, run the tests, show the output.
4. Commit with a clear message: `git add -A && git commit -m "step N: ..."`.
