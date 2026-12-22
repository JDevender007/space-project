# Build Prompt: Collision-Risk Prediction Project with OpenCode
### Models: Xiaomi MiMo V2.6 Pro + DeepSeek V4 Pro (and V4.1 Flash)

This file has two parts.

- **Part A** sets up OpenCode and both models (do it once).
- **Part B** has 15 build steps. Each step names the agent and model to
  use, gives the exact prompt to paste, and says when the step is done.

Copy one step at a time. Do not paste the whole file at once: agents work
far better on one clear step than on a 15-step wall of text.

---

## PART A — One-time setup

### A1. Which model does what

| Job | Agent in OpenCode | Model | Why |
|---|---|---|---|
| Planning each step, reading the repo, design decisions | `plan` (press Tab) | `mimo/mimo-v2.6-pro` | 1M-token context and strong reasoning; reads the whole repo and AGENTS.md at once |
| Writing and editing code, running tests | `build` (press Tab) | `deepseek/deepseek-v4-pro` | Strong coding and tool use |
| Small fixes, rerunning tests, renaming, formatting | `build` | `deepseek/deepseek-flash` | Cheaper and faster |
| Checking plots and figures (looks at the PNG) | `plan` | `mimo/mimo-v2.6-pro` | Accepts image input |
| Code and results review | `@reviewer` subagent | `mimo/mimo-v2.6-pro` | Read-only; a second model catches the first model's mistakes |

This split is a suggestion. Either model can do any job, so switch with
`/models` if one gets stuck.

### A2. Install the tools

You need Node.js 18 or newer, Python 3.11 or 3.12, and Git.

```bash
# macOS / Linux
curl -fsSL https://opencode.ai/install | bash
# or, on any OS with Node.js
npm install -g opencode-ai

opencode -v          # check it installed
python --version     # 3.11 or 3.12
git --version
```

Windows: if verification fails, run `npm install -g opencode-windows-x64`
and use Git Bash as your terminal.

### A3. Get API keys

1. **MiMo:** sign in to the Xiaomi MiMo API Open Platform with a Xiaomi
   account and create a pay-as-you-go key (`sk-...`). If you use a Token
   Plan instead, its key starts `tp-` and its Base URL is different (see A5).
2. **DeepSeek:** create a key on the DeepSeek platform's API keys page.

Save them as environment variables (never put them in code or Git):

```bash
# macOS / Linux: add to ~/.bashrc or ~/.zshrc, then restart the terminal
export MIMO_API_KEY="sk-your-mimo-key"
export DEEPSEEK_API_KEY="sk-your-deepseek-key"
```
```powershell
# Windows PowerShell (then open a new terminal)
setx MIMO_API_KEY "sk-your-mimo-key"
setx DEEPSEEK_API_KEY "sk-your-deepseek-key"
```

### A4. Create the project folder and add the config files

```bash
mkdir collision-risk-ml && cd collision-risk-ml
git init
# copy opencode.json and AGENTS.md from this kit into this folder
```

`opencode.json` (included in the kit) defines:
- provider `mimo`: OpenAI-compatible, Base URL `https://api.xiaomimimo.com/v1`,
  models `mimo-v2.6-pro` and `mimo-v2.6-flash` (1,048,576 context,
  131,072 output, text + image input)
- provider `deepseek`: OpenAI-compatible, Base URL `https://api.deepseek.com`,
  models `deepseek-v4-pro` and `deepseek-flash`
- default model DeepSeek V4 Pro, `plan` agent on MiMo V2.6 Pro,
  `build` agent on DeepSeek V4 Pro, and a read-only `reviewer` subagent on MiMo

`AGENTS.md` holds the project rules, domain facts and folder layout.
OpenCode reads it at the start of every session, so you don't repeat
them in each prompt.

### A5. Things that commonly go wrong

- **MiMo must use the OpenAI-compatible protocol** (as in the config).
  Using MiMo through the Anthropic protocol in OpenCode can give HTTP 400
  errors on tool calls.
- **MiMo Token Plan users:** change `baseURL` to the exact URL on your
  Token Plan page (for example `https://token-plan-sgp.xiaomimimo.com/...`).
- **Old MiMo IDs:** MiMo V2.5 IDs were retired on 21 Oct 2026. Use V2.6 IDs.
- **DeepSeek IDs:** `deepseek-v4-pro` is V4 Pro. `deepseek-flash` is the
  current Flash name (V4.1 Flash); the old `deepseek-v4-flash` still
  works but routes to the same model.
- **Easier DeepSeek setup:** instead of the config block you can type
  `/connect` inside OpenCode, choose `deepseek` and paste your key. If you
  do, delete the `deepseek` block from `opencode.json` so the two don't clash.
- **"Model not found":** run `/models` and check the exact name, check the
  key variable is set in the same terminal, restart OpenCode after edits.
- **The `agent` block is rejected** by your OpenCode version: delete it
  and pick models manually with `/models`.

### A6. Using OpenCode day to day

```bash
cd collision-risk-ml
opencode
```

- **Tab** switches between the `build` agent (edits files) and the `plan`
  agent (reads and plans, no edits).
- `/models` shows and switches models.
- `@reviewer` followed by a request calls the review subagent.
- `/undo` reverts the agent's last change.
- Start every step in **plan** mode, approve the plan, then press Tab and
  say `Go ahead and implement the plan.`

---

## PART B — The 15 build steps

Each step uses this pattern:
1. **Plan agent (MiMo V2.6 Pro):** paste the prompt and read its plan.
2. Fix anything wrong in the plan, then press **Tab**.
3. **Build agent (DeepSeek V4 Pro):** `Go ahead and implement the plan.
   Run the tests and show me the output.`
4. Check the **Done when** list yourself.
5. Commit: `git add -A && git commit -m "step N: <name>"`

> If you already have `collision-risk-ml.zip` (the starter code), unzip it
> into this folder first. Then begin each step with: *"Some of this already
> exists. Review the existing file against this spec, keep what is
> correct, and fix or add what is missing."*

---

### STEP 0 — Project skeleton and environment

**Agent / model:** plan → MiMo V2.6 Pro, then build → DeepSeek V4 Pro

```text
Read AGENTS.md fully. Then set up the project skeleton exactly as in
AGENTS.md section 3.

1. Create a Python virtual environment in .venv and tell me the exact
   activate command for my OS.
2. Create requirements.txt with these packages and minimum versions:
   numpy>=1.26, pandas>=2.1, scikit-learn>=1.4, scipy>=1.11, joblib>=1.3,
   matplotlib>=3.8, lightgbm>=4.1, sgp4>=2.23, requests>=2.31,
   streamlit>=1.32, pytest>=8.0, jupyter>=1.0
   Put torch in a separate requirements-optional.txt.
3. Create .gitignore with: .venv/, data/, outputs/, .env, __pycache__/,
   *.joblib, .ipynb_checkpoints/, paper/figures/*.png
4. Create every folder and empty module file from AGENTS.md section 3,
   each with a module docstring saying which Module (1-7) it implements.
5. Create src/config.py with:
   - DATA_DIR = "data", OUTPUT_DIR = "outputs", FIG_DIR = "outputs/figures"
   - INPUT_MIN_TCA = 2.0   (days; inputs must be at least this far out)
   - FINAL_MAX_TCA = 1.0   (days; last CDM must be closer than this)
   - HIGH_RISK = -6.0      (log10 threshold)
   - CLIP_LOW = -6.001     (value used for low-risk predictions)
   - FLOOR = -10.0         (risks below this are clipped for training)
   - RANDOM_STATE = 42, TEST_SIZE = 0.2, N_FOLDS = 5, ALPHA = 0.10
   - PLAN_THRESHOLD = -4.0, MONITOR_THRESHOLD = -6.0
6. Add tests/test_smoke.py that imports every src module.
7. Install requirements, run pytest, and show me the output.
```

**Done when:** `pytest -q` passes; every folder from AGENTS.md exists;
`git status` shows no data or .venv files.

---

### STEP 1 — Get the dataset

**You do this part by hand:**
1. Open https://zenodo.org/records/4463683
2. Download `Collision Avoidance Challenge - Dataset.zip` (221 MB).
3. Unzip it into `data/`.

**Agent / model:** plan → MiMo V2.6 Pro (it only reads and reports)

```text
Look inside data/ and report:
1. The exact file names and sizes.
2. For each CSV: number of rows, number of columns, number of unique
   event_id values, and the full column list.
3. Whether the test file contains CDMs with time_to_tca < 1 for its
   events (that would mean it has final-risk labels we can score on).
4. The min, max and most common value of the risk column.
5. How many events have a last CDM with time_to_tca < 1, and how many of
   those have final risk >= -6.
Write a small read-only script scripts/inspect_data.py to compute this,
run it, and show me the output. Do not modify any data file.
Expected (from the challenge documentation): the training file has
162,634 rows, 13,154 events and 103 columns. Tell me if anything differs.
```

**Done when:** you know the file names, whether the test file has labels,
and the training numbers match the documentation.

---

### STEP 2 — Module 1: load data and build events (`src/data.py`)

**Agent / model:** plan → MiMo V2.6 Pro, build → DeepSeek V4 Pro

```text
Implement src/data.py (Module 1) with these functions:

1. load_cdms(path: str) -> pd.DataFrame
   - Read the CSV. Raise ValueError naming any missing required column
     from {"event_id", "time_to_tca", "risk"}.

2. build_events(cdms, input_min_tca=INPUT_MIN_TCA,
                final_max_tca=FINAL_MAX_TCA,
                require_target=True) -> list[dict]
   - Sort by event_id, then time_to_tca DESCENDING (far to near TCA).
   - For each event: last CDM = the row with the smallest time_to_tca.
   - has_target = last CDM time_to_tca < final_max_tca.
   - If require_target and not has_target: skip the event.
   - inputs = rows with time_to_tca >= input_min_tca. Skip the event if
     there are none.
   - Return dicts: {"event_id", "inputs" (DataFrame, index reset),
     "target" (float risk of last CDM, or NaN if no target)}.

3. make_synthetic_cdms(n_events=2000, seed=42) -> pd.DataFrame
   - Kelvins-like fake data for testing, with columns event_id,
     time_to_tca, mission_id, risk, max_risk_estimate, max_risk_scaling,
     miss_distance, relative_speed, relative_position_r/t/n,
     t_sigma_r/t/n, c_sigma_r/t/n, c_object_type (DEBRIS, PAYLOAD,
     ROCKET BODY, UNKNOWN), t_span, c_span, F10, AP.
   - 3 to 20 CDMs per event, time_to_tca spread between 0.05 and 7 days.
   - About 45% of events stuck at risk -30; the rest a random walk that
     starts between -14 and -3 and is clipped to [-30, -1].
   - Docstring must say the numbers are NOT physical.

4. event_split(events, test_size, seed) -> (train_events, test_events)
   - Stratified by high-risk label (target >= HIGH_RISK), split by event.

Tests in tests/test_data.py:
- every input CDM has time_to_tca >= 2
- no event_id appears in both train and test splits
- the target equals the risk of the smallest-time_to_tca row
- events without a CDM under 1 day are dropped when require_target=True
- make_synthetic_cdms is reproducible with the same seed

Run pytest and show the output. Then load data/train_data.csv, build
events and print: number of labelled events, number with target >= -6.
```

**Done when:** tests pass, and the real-data counts are printed (expect
far fewer labelled events than 13,154, because of the 1-day rule).

---

### STEP 3 — Exploratory data analysis (`notebooks/01_eda.ipynb`)

**Agent / model:** build → DeepSeek V4 Pro, then plan → MiMo V2.6 Pro to look at the plots

```text
Create notebooks/01_eda.ipynb and src/plots.py. Every plot is a function
in src/plots.py (the notebook only calls them), saved as 300 dpi PNG in
outputs/figures/, with axis labels and units.

Plots:
1. eda_risk_hist.png: histogram of final risk, with a separate bar or
   note for values <= -30 (they dominate) and a vertical line at -6.
2. eda_cdms_per_event.png: histogram of CDMs per event.
3. eda_time_to_tca.png: histogram of time_to_tca over all CDMs, with
   vertical lines at 1 and 2 days.
4. eda_missing.png: bar chart of the 20 columns with the most missing
   values (percentage).
5. eda_risk_paths.png: risk against time_to_tca for 12 random events,
   6 that end high-risk and 6 that do not (x-axis reversed, so TCA is on
   the right).
6. eda_latest_vs_final.png: scatter of latest input risk against final
   risk (both clipped at -10), with the y = x line. This shows how strong
   the latest-risk baseline is.

Also print a table: events, CDMs, high-risk events, % of final risks at
-30 or below, median CDMs per event.
Run the notebook top to bottom (jupyter nbconvert --execute --inplace).
```

Then switch to **plan** mode with MiMo and attach or point it at the PNGs:

```text
Look at every PNG in outputs/figures/ that starts with eda_. For each one
tell me: (1) what it shows in one sentence, (2) anything misleading or
hard to read (labels, scales, overlapping text), (3) one finding I could
write in my paper. Do not edit files.
```

**Done when:** 6 clean figures exist and you have 3 to 4 written findings.

---

### STEP 4 — Module 2: features (`src/features.py`)

**Agent / model:** plan → MiMo V2.6 Pro, build → DeepSeek V4 Pro

```text
Implement src/features.py (Module 2).

1. LATEST_COLS: copy these from the LAST input CDM when the column exists,
   named last_<col>:
   risk, max_risk_estimate, max_risk_scaling, time_to_tca, miss_distance,
   relative_speed, relative_position_r/t/n, relative_velocity_r/t/n,
   t_sigma_r/t/n, c_sigma_r/t/n, c_position_covariance_det,
   t_position_covariance_det, t_span, c_span, c_cd_area_over_mass,
   c_obs_used, c_weighted_rms, t_h_per, c_h_per, F10, F3M, SSN, AP,
   mission_id.

2. Object type one-hot from the last c_object_type:
   type_DEBRIS, type_PAYLOAD, type_ROCKET_BODY, type_UNKNOWN, type_TBA.

3. History features from all input CDMs:
   n_cdms, risk_mean, risk_std, risk_min, risk_max, risk_first,
   risk_last_jump (last minus second-last, 0 if one CDM),
   risk_slope (least-squares slope of risk against -time_to_tca),
   tca_span (first minus last time_to_tca),
   is_floor_risk (1 if last risk <= -30),
   miss_slope and miss_ratio (last/first miss_distance),
   c_sigma_t_ratio (last/first c_sigma_t: how fast uncertainty shrinks).

4. event_features(event) -> dict, and
   build_feature_table(events) -> (X: DataFrame, y: ndarray, ids: ndarray).
   Missing values stay NaN (HistGradientBoosting handles NaN natively).
   Guard against divide-by-zero.

Tests in tests/test_features.py:
- hand-made 3-CDM event: check risk_mean, risk_last_jump, risk_slope sign
- a one-CDM event gives risk_last_jump = 0 and risk_slope = 0
- no feature uses CDMs with time_to_tca < 2 (build an event where a
  forbidden CDM has an extreme value and check it does not appear)
- the column order is identical for two different event lists

Run pytest and print X.shape on the real training events.
```

**Done when:** tests pass, about 40 to 60 features exist, and none
come from forbidden CDMs.

---

### STEP 5 — Official metric and Module 3 baselines

**Agent / model:** plan → MiMo V2.6 Pro, build → DeepSeek V4 Pro

```text
Implement src/metrics.py and src/baselines.py.

metrics.py
1. f_beta(true_hr, pred_hr, beta=2.0) -> float. Return 0.0 if TP = 0.
2. challenge_score(r_true, r_pred) -> dict with keys:
   score (MSE_HR / F2, inf if F2 = 0), mse_hr, f2, recall_hr,
   precision_hr, n_true_hr.
   - high risk = value >= HIGH_RISK (-6.0), for both true and predicted
   - MSE_HR uses ONLY events whose TRUE risk >= -6
3. interval_coverage(y, lo, hi) -> {"coverage", "mean_width"}.

baselines.py
1. latest_risk_prediction(X): last_risk if >= -6, else CLIP_LOW (-6.001).
2. constant_prediction(X): CLIP_LOW for every event.
3. mean_history_prediction(X): risk_mean, clipped the same way.

tests/test_metrics.py, worked by hand:
  r_true = [-5.0, -4.0, -20.0, -7.0]
  r_pred = [-5.5, -6.001, -6.001, -5.0]
  TP=1 (event 0), FP=1 (event 3), FN=1 (event 1) -> P=R=0.5, F2=0.5
  MSE_HR = ((0.5)^2 + (2.001)^2) / 2
  Assert both to 1e-9. Also test: all-correct predictions give MSE_HR=0;
  no predicted high-risk gives F2=0 and score=inf.

Then on the real data: event split with TEST_SIZE=0.2 and RANDOM_STATE=42,
and print the challenge_score of all three baselines on the test events.
```

**Done when:** tests pass and the baseline scores are printed. Your LRP
number will differ from the published 0.694 because your split differs.
Record it; this is the number to beat.

---

### STEP 6 — Module 4: hybrid model (`src/model.py`)

**Agent / model:** plan → MiMo V2.6 Pro (design is subtle), build → DeepSeek V4 Pro

```text
Implement src/model.py: class HybridRiskModel.

Idea: start from the strong latest-risk baseline and learn only the
correction.

1. Clip both latest risk and target at FLOOR (-10).
   delta = clip(target) - clip(last_risk).
2. Regressor: sklearn HistGradientBoostingRegressor(max_iter=300,
   learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
   l2_regularization=1.0, random_state=42), trained on delta.
3. Classifier: HistGradientBoostingClassifier(max_iter=300,
   learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
   l2_regularization=1.0, class_weight="balanced", random_state=42),
   trained on is_high_risk = target >= -6.
4. Out-of-fold predictions with StratifiedKFold(n_splits=min(5, number of
   positives), shuffle=True, random_state=42) for both models.
5. Tune on the OOF predictions to minimise challenge_score:
   - shrinkage w in {0, 0.25, 0.5, 0.75, 1.0}; point = latest + w * delta
   - mode "point": high risk if point >= -6
   - mode "clf": high risk if P(high) >= threshold, threshold in
     0.01..0.95 step 0.01
   - final = max(point, -6) if high risk, else -6.001
   Note: w=0 with mode "point" is exactly the LRP baseline, so on OOF
   data the tuned model can never be worse than LRP.
6. Store: w, mode, threshold, oof_score, oof_lrp_score, oof_residuals
   (clipped target minus OOF point; used by Module 5), feature_names.
7. Refit both models on all training data.
8. predict_details(X) -> DataFrame(latest_risk, point, p_high_risk, final)
   and predict(X) -> final.
9. save(path) / load(path) with joblib.

Also add class LightGBMRiskModel with the same interface, using
lightgbm.LGBMRegressor / LGBMClassifier (n_estimators=300,
learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1).

tests/test_model.py (on make_synthetic_cdms data):
- fit/predict runs, output length matches, no NaN in final
- every final value is either -6.001 or >= -6
- oof_score <= oof_lrp_score + 1e-9
- save then load gives identical predictions
```

**Done when:** tests pass. Write down the chosen `w`, `mode` and
`threshold` on real data. If `w = 0`, the learned correction did not help,
which is an honest result to report.

---

### STEP 7 — Module 5: uncertainty (`src/uncertainty.py`)

**Agent / model:** plan → MiMo V2.6 Pro, build → DeepSeek V4 Pro

```text
Implement src/uncertainty.py.

1. class SplitConformal(alpha=0.10)
   - fit(residuals): q = quantile of |residuals| at level
     ceil((n+1)(1-alpha))/n, numpy method="higher"
   - interval(point) -> (point - q, point + q)
   - Fit it on HybridRiskModel.oof_residuals (out-of-fold, so it is honest).

2. class NormalizedConformal(alpha=0.10)
   - Scale each residual by a difficulty estimate s_i, where
     s_i = 0.1 + |risk_last_jump| + risk_std (computed from features).
   - q = conformal quantile of |residual| / s; interval = point +/- q * s.

3. class QuantileBand(low=0.05, high=0.95)
   - Two HistGradientBoostingRegressor(loss="quantile") models on the
     clipped target; interval sorted so lo <= hi.

All intervals live on the clipped scale (FLOOR = -10). Evaluate against
the clipped true value.

Tests: on 10,000 synthetic Gaussian residuals with alpha=0.1, coverage
of SplitConformal on fresh data is between 0.88 and 0.92; intervals
always satisfy lo <= hi.

Print coverage and mean width for all three methods on the real test split.
```

**Done when:** coverage is printed for all three; SplitConformal is
close to 90%.

---

### STEP 8 — Module 6: decision support (`src/decision.py`)

**Agent / model:** build → DeepSeek V4 Pro (Flash is enough)

```text
Implement src/decision.py.

1. recommend(upper, plan_thr=PLAN_THRESHOLD, monitor_thr=MONITOR_THRESHOLD)
   -> array of "PLAN MANOEUVRE" (upper >= -4), "MONITOR" (upper >= -6),
   or "IGNORE". Act on the upper bound, because missing a real threat is
   worse than a false alarm.

2. cost_curve(y_true, upper, thresholds=np.arange(-9, -2.5, 0.5))
   -> DataFrame: alert_threshold, missed_high_risk, false_alarms,
   alerts_per_100_events.

3. expected_cost(curve, cost_miss=100, cost_false_alarm=1)
   -> adds total_cost; and best_threshold(curve) returns the row with the
   lowest total_cost.

Tests with a hand-made 6-event example where you can count misses and
false alarms by hand.
```

**Done when:** tests pass.

---

### STEP 9 — Training script and paper figures (`train.py`)

**Agent / model:** plan → MiMo V2.6 Pro, build → DeepSeek V4 Pro

```text
Write train.py that runs Modules 1-6 end to end.

CLI (argparse):
  --train PATH | --synthetic       (one is required)
  --test PATH                      (optional labelled test file)
  --out outputs
  --seed 42

Steps:
1. Build events and features. If --test is given and has labels, use it
   as the test set; otherwise event_split with TEST_SIZE=0.2, stratified.
2. Fit on train only: baselines, HybridRiskModel, LightGBMRiskModel,
   SplitConformal, NormalizedConformal, QuantileBand.
3. Write outputs/results.csv with one row per model:
   model, score, mse_hr, f2, recall_hr, precision_hr, n_true_hr,
   coverage, mean_width. Include these reference rows, clearly labelled
   "published, official test set": LRP 0.694 / 0.513 / 0.739 and winner
   0.556 / 0.407 / 0.733.
4. outputs/predictions.csv: event_id, true_final_risk, latest_risk,
   point, p_high_risk, final, lower_90, upper_90, action.
5. outputs/cost_curve.csv and outputs/run_info.json (w, mode, threshold,
   conformal q, n_train, n_test, seed, timestamp, git commit hash).
6. outputs/model.joblib bundle: model, conformal, feature names.
7. Figures in src/plots.py, saved to outputs/figures/:
   - fig_results_bar.png: score per model (lower is better), LRP marked
   - fig_pred_vs_true.png: final prediction against true final risk,
     clipped at -10, high-risk quadrant shaded
   - fig_interval_examples.png: 8 test events, input CDM risk paths plus
     the forecast and 90% band at TCA
   - fig_coverage.png: target coverage (0.5-0.95) against achieved
     coverage for the conformal methods, with the y = x line
   - fig_cost_curve.png: false alarms (x) against missed high-risk
     events (y), each point labelled with its threshold
   - fig_feature_importance.png: permutation importance (top 15) of
     the classifier on the test set
8. Print the results table to the console.

Run python train.py --synthetic, then python train.py --train
data/train_data.csv (plus --test if Step 1 found labels). Show both tables.
```

Then, in **plan** mode with MiMo:

```text
Look at each fig_*.png in outputs/figures. Check readability, labels,
units and whether each figure supports one clear finding. List fixes.
Then read outputs/results.csv and write 5 factual sentences for the
Results section of my paper, using only the numbers in that file.
```

**Done when:** both runs finish, 6 figures look clean, and `results.csv`
has real numbers.

---

### STEP 10 — Ablation and error analysis (`ablation.py`)

**Agent / model:** plan → MiMo V2.6 Pro, build → DeepSeek V4 Pro

```text
Write ablation.py. Same data split as train.py (same seed). For each
variant, fit HybridRiskModel and record challenge_score on the test set:

1. full model
2. without history features (drop n_cdms, risk_mean ... c_sigma_t_ratio)
3. without covariance features (drop all *_sigma_* and *_covariance_det)
4. without space-weather features (F10, F3M, SSN, AP)
5. raw target instead of delta (force w=1 and predict the clipped target
   directly)
6. without the classifier (force mode="point")
7. latest-risk baseline

Repeat each variant over seeds 0-4 and report mean +/- std of the score.
Save outputs/ablation.csv and outputs/figures/fig_ablation.png
(horizontal bars with error bars, LRP as a dashed line).

Error analysis:
- Results split by mission_id and by c_object_type
  (outputs/by_group.csv): events, high-risk events, score, recall.
- The 20 test events with the largest absolute error on high-risk events:
  save outputs/worst_events.csv with latest_risk, final prediction, true
  risk, n_cdms, risk_last_jump, c_sigma_t_ratio. Note whether they show
  large risk jumps and high uncertainty, as the challenge paper reported.
```

**Done when:** `ablation.csv`, `by_group.csv`, `worst_events.csv` and the
ablation figure exist.

---

### STEP 11 — Module 7a: live screening (`src/screening.py`)

**Agent / model:** plan → MiMo V2.6 Pro, build → DeepSeek V4 Pro

```text
Implement src/screening.py for live conjunction screening.

1. TLE input:
   - read_tle_file(path): parse 2-line and 3-line TLE files into
     (name, line1, line2).
   - fetch_celestrak(query) using requests: download TLEs from CelesTrak's
     GP endpoint (https://celestrak.org/NORAD/elements/gp.php) with
     FORMAT=TLE, by CATNR (NORAD ID), NAME or GROUP. Cache downloads in
     data/tle/ with the date and hour in the file name, and reuse a cached
     file younger than 2 hours instead of downloading again (be polite to
     CelesTrak's free service).
   - Optional: Space-Track login via SPACETRACK_USER / SPACETRACK_PASS
     environment variables only.
2. perigee_apogee_km(line2): from mean motion and eccentricity
   (mu = 398600.4418 km^3/s^2, Earth radius 6378.137 km).
3. propagate_many(tles, times): sgp4.api.SatrecArray, positions and
   velocities in TEME (km, km/s), NaN where sgp4 returns an error code.
4. screen(tles, primary_norad, start, hours=24, step_s=60, screen_km=5,
   sigma_km=0.5, hard_body_radius_km=0.01, alt_margin_km=50,
   propagate=propagate_many):
   - altitude-band pre-filter (perigee/apogee overlap +/- 50 km)
   - coarse scan; candidate minima where sampled distance <
     screen_km + 0.5 * 16 km/s * step_s
   - refine each minimum in two passes (+/- step at 241 points, then a
     much finer window) to locate TCA to under 0.1 km
   - keep approaches with miss distance < screen_km
   - project the miss vector onto the encounter plane (perpendicular to
     relative velocity)
   - Foster 2-D collision probability: integrate a 2-D Gaussian
     (sigma_x = sigma_y = sqrt(2) * sigma_km) over a disc of radius
     hard_body_radius_km centred at the origin, with the mean at the
     projected miss; numerical grid of 401 x 401
   - return a list of Conjunction(secondary, secondary_norad, tca_utc,
     miss_km, rel_speed_kms, pc, log10_pc), sorted by pc descending
   The `propagate` argument exists so tests can inject fake orbits.
5. A CLI: python -m src.screening --norad <ID> --group active --hours 24
   that prints the table AND prints the sigma assumption.

Use an Indian satellite as the demo primary. Find its NORAD ID by
querying CelesTrak by NAME (for example "CARTOSAT"), and show me the
matches before choosing.

tests/test_screening.py:
- foster_pc(0, 0.001, 0.001, 0.01) > 0.99
- foster_pc(50, 0.5, 0.5, 0.01) < 1e-30
- foster_pc(0, 0.5, 0.5, 0.01) within 1% of R^2 / (2 sigma^2)
- encounter-plane projection on a hand-made example
- screen() with a fake propagator (an equatorial and a polar circular
  orbit at 6878 km that meet at the node) finds the meeting with
  miss < 1 km and pc > 0
```

**Done when:** tests pass, and the CLI prints a real (possibly empty)
conjunction table for an Indian satellite with the sigma assumption shown.

---

### STEP 12 — Module 7b: Streamlit dashboard (`app.py`)

**Agent / model:** build → DeepSeek V4 Pro

```text
Write app.py (Streamlit), with page title "Collision-risk forecaster for
LEO satellites" and three tabs.

Tab 1 "Risk forecasts"
- Load outputs/model.joblib; if missing, show how to run train.py.
- File uploader for a CDM CSV in Kelvins format. Build events with
  require_target=False, compute features (reindex to the saved feature
  names), predict, and compute the conformal interval and action.
- Metrics row: number of events, PLAN MANOEUVRE count, MONITOR count.
- Table sorted by upper_90 descending: event_id, latest_risk,
  point_forecast, forecast_final_risk, p_high_risk, lower_90, upper_90,
  action, true_final_risk (if available).
- Select box for one event: matplotlib plot of input risk against
  time_to_tca (x reversed), the forecast at TCA with its 90% error bar,
  and a dashed line at -6.

Tab 2 "Alert trade-off"
- Read outputs/cost_curve.csv; plot false alarms against missed events
  with threshold labels; show the table; highlight best_threshold().

Tab 3 "Live screening"
- Inputs: primary NORAD ID, CelesTrak group (default "active") or an
  uploaded TLE file, window hours (1-72), sigma per object in km
  (0.05-2.0, default 0.5).
- Button "Run screening": show a spinner, then the conjunction table.
- Always show the text: "TLEs carry no covariance; collision probability
  uses the assumed sigma above."

Use st.cache_resource for the model and st.cache_data for TLE downloads.
Run it with `streamlit run app.py`, and tell me the steps to test each tab.
```

**Done when:** all three tabs work on your laptop. Record a 2 to 3
minute screen video for sponsors.

---

### STEP 13 — Independent review

**Agent / model:** `@reviewer` subagent (MiMo V2.6 Pro, read-only)

```text
@reviewer Review the whole repository against AGENTS.md. Check in
particular:
1. Any path by which test events or CDMs with time_to_tca < 2 can reach
   training or features.
2. The metric code against the formula in AGENTS.md section 5.
3. Whether the conformal residuals are out-of-fold (honest) or in-sample.
4. Any number in README.md, paper/ or plots that is not produced by code.
5. Hard-coded paths, secrets, missing seeds, silent exception handling.
6. Tests that would pass even if the code were wrong.
Give a numbered list: severity (high/medium/low), file:line, problem, fix.
```

Then switch to **build** with DeepSeek V4 Pro:

```text
Fix every high and medium item from the reviewer's list, one at a time.
After each fix, run pytest. At the end, rerun train.py on the real data
and show me whether any number in outputs/results.csv changed.
```

**Done when:** no high or medium issues remain and the tests pass.

---

### STEP 14 — README, paper outline and release

**Agent / model:** plan → MiMo V2.6 Pro (writing), build → DeepSeek Flash (file edits)

```text
1. Rewrite README.md: one-paragraph summary; mission motivation (ISRO's
   Debris Free Space Missions goal by 2030, IS4OM close-approach
   analysis); dataset and how to download it; install; how to run each
   script; the results table copied from outputs/results.csv (real
   numbers only); figures; the limitations section (TLE sigma assumption,
   our split differs from the official test set); citation of the
   Kelvins dataset and Uriot et al. 2022.

2. Write paper/outline.md in IEEE structure:
   Abstract (150-200 words, numbers from results.csv only) -
   I. Introduction (problem, mission need, 3 contributions) -
   II. Related Work (Kelvins challenge, Bayesian LSTM by Pinto et al.,
   conformal prediction, collision probability methods) -
   III. Dataset and Problem Formulation (event rules, target, metric
   formula) - IV. Method (Modules 1-6, with the w-shrinkage design) -
   V. Experiments (split, baselines, ablation, uncertainty, decisions) -
   VI. Results (table + figures from outputs/figures) -
   VII. Live Screening Demonstration - VIII. Limitations and Future Work -
   IX. Conclusion - References.
   For each section list which figure or table supports it.

3. Copy the final figures into paper/figures/.
4. Tag the release: git tag v1.0 and show me git log --oneline.
Do not invent any result: write TBD where a number is missing.
```

**Done when:** README and outline are complete, every number traces to
`outputs/`, and `v1.0` is tagged. Push to GitHub and add the link and
demo video to your sponsor proposal.

---

## Quick reference

| Step | Output | Main model |
|---|---|---|
| 0 | Skeleton, venv, config | DeepSeek V4 Pro |
| 1 | Data report | MiMo V2.6 Pro |
| 2 | `src/data.py` | DeepSeek V4 Pro |
| 3 | EDA notebook + 6 figures | DeepSeek V4 Pro, MiMo for figure review |
| 4 | `src/features.py` | DeepSeek V4 Pro |
| 5 | Metric + baselines | DeepSeek V4 Pro |
| 6 | Hybrid + LightGBM models | MiMo plans, DeepSeek V4 Pro builds |
| 7 | Conformal + quantile intervals | DeepSeek V4 Pro |
| 8 | Decision layer | DeepSeek Flash |
| 9 | `train.py`, results, 6 figures | DeepSeek V4 Pro, MiMo for review |
| 10 | Ablation + error analysis | DeepSeek V4 Pro |
| 11 | Live SGP4 screening | DeepSeek V4 Pro |
| 12 | Streamlit dashboard | DeepSeek V4 Pro |
| 13 | Review and fixes | MiMo reviewer, DeepSeek fixes |
| 14 | README, paper outline, release | MiMo writes, Flash edits |

## Tips for getting good results from the agents

- One step per session. Start a new session (or `/new`) for each step so
  the context stays clean; AGENTS.md is reloaded automatically.
- Always ask for the test output. "Run pytest and show me the output"
  catches most mistakes.
- If an agent loops on the same error twice, stop it, switch model with
  `/models`, and paste the error with: "Explain the root cause before
  changing any code."
- Never let an agent write results into the README or paper from memory.
  Point it at `outputs/results.csv`.
- Commit after every step so `git checkout` can undo a bad session.
