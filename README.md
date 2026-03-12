# Crash-Rate Incident Prediction

A warning system that predicts application crash-rate anomalies.


## Problem formulation

Given the last **W** hours of an application's crash-rate metric, predict whether an app's crash will occur in the next **H** hours.

This is a **binary classification** problem on a sliding window of a univariate time series. For each window ending at the last observed timestep `t`:

```
features: crash_rate values at [t-W, t-W+1, ..., t] for W hours of history
label:  y[t] = 1   if any anomaly label occurs in (t, t+H]
        y[t] = 0   otherwise
```

The labeling uses a **direct multi-step strategy**. The label covers the entire horizon H in a single binary output rather than predicting one step at a time and chaining predictions forward. The recursive alternative is to predict `t+1`, feed that prediction back as a feature to predict `t+2`, and so on, which compounds errors at every step and produces unreliable probabilities by the time you reach `t+H`.

### Why W = 24h and H = 6h is default

**W = 24h** covers one full day cycle. A 24-hour lookback window ensures the model always has a full day of context: the quiet overnight baseline, the morning activity spike and the peak hours. Without this, a spike at 9am looks alarming in isolation but unremarkable once you know that 9am is always busy. The 24-hour window is also what makes the z-score and rolling statistics meaningful as they measure 'how unusual is right now' relative to a stable daily baseline.

**H = 6h** is grounded in two constraints: it provides an SRE with enough time to investigate before an incident fully develops, and it keeps the positive window rate at 20.7 %. This rate is high enough for stable cross-validation estimation and low enough to leave room for lift over a random classifier.


## Dataset

The data comes from the [Microsoft Cloud Monitoring Dataset](https://github.com/microsoft/cloud-monitoring-dataset), specifically the `application-crash-rate-1` domain. It contains 9 independent hourly crash-rate series from 9 separate applications running on cloud infrastructure, each with per-timestep anomaly labels assigned by domain experts.

| Property | Value |
|---|---|
| Series | 9 (independent applications) |
| Granularity | 1 hour |
| Date range | Jun 19 – Jul 17, 2018 (28 days)|
| Total windows (W=24, H=6) | 5,234 |
| Positive window rate | 20.7% |
| Random baseline PR-AUC | ≈ 0.207 |

Each application reports a crash rate every hour. It is the number of crashes normalized by the number of times the app was launched in that hour. A value of 1,432 means 1,432 crashes per launch, not 1,432 raw crashes. The anomaly labels in the dataset mark hours where this rate was judged anomalous by domain experts.

The 9 series are kept separate throughout: they are never merged into a single multi-column DataFrame. Merging would create false temporal dependencies across independent apps (one app's crash rate at hour *t* is not caused by another's). Each series is windowed independently, then pooled and sorted chronologically for walk-forward Cross-Validation.

The series vary significantly in crash-rate scale and incident rate:

| App | Size | Incident rate | Max crash rate |
|---|---|---|---|
| app1_01 | 358h | 11.2% | 492 |
| app1_04 | 710h | 25.5% | 5,518 |
| app1_09 | 176h | 4.0% | 1,287 |


## Feature engineering

Each sliding window of width W produces 23 features. 

#### Raw lags

The values at positions 1, 2, 3, 6, 12 and 24 hours before `t`. These give the model direct access to what the crash rate was at specific points in the recent past. Lag 24 in particular connects the current hour to the same hour yesterday.

#### Rolling statistics

Mean, standard deviation, min and max computed over 2 sub-windows: the last 6 hours and 24 hours. Together they give the model two time scales to reason from, what is happening right now for the default horizon and what has been happening all day.

#### Rate of change

First difference (`diff_1=value[t]-value[t-1]`) and percent change at lag 1. A crash rate that has been climbing steadily for three hours looks different from one that jumped in a single step, even if the current value is the same. These features capture that onset speed, which the level-based features above cannot distinguish on their own.

#### Cross-series features
 Four features computed across all apps at each timestamp because the applications share infrastructure. A single app spiking is likely an app-specific issue. Seven apps spiking at the same time points to something platform-wide, e.g. a bad deployment, a shared dependency failing, a network event.

*Rest of the features*

| Group | Features | Reasoning |
|---|---|---|
| Z-score | `zscore` | How far the current value sits from the 24h mean, in std |
| Spike count | `spike_count_24h` | Number of values in the last 24h exceeding the window's 90th percentile |
| Trend | `trend_6h` | Linear slope of the last 6h (positive = rising crash rate) |


## Model selection

### Why Random Forest

A Random Forest prediction is the fraction of trees that voted positive. If 140 out of 200 trees vote "incident," the output is 0.70. This is a frequency estimate, so it directly approximates in how many similar training situations did incidents occur. With ~5k windows and 23 hand-crafted features that already encode most non-linear interactions, the trees capture the signal without overfitting.

### Models tested

| Model                | PR-AUC         |
|----------------------|---------------|
| Logistic Regression  | 0.498 ± 0.103 |
| HistGradientBoosting | 0.533 ± 0.091 |
| Random Forest        | 0.571 ± 0.100 |

Random baseline PR-AUC: 0.207, because of 20.7% of incidents in raw data.

**HistGradientBoosting**: training with `class_weight="balanced"` rescales the loss function but not the output probabilities. The model learns to predict high values more often than the true incident rates. For an alerting system where a threshold of 0.35 must mean "35% chance of incident", this makes threshold selection arbitrary.

### Platt scaling

Even with good base calibration, RF probabilities are slightly compressed toward 0.5, as averaging 200 trees smooths out extreme predictions. So the threshold for alert loses its operational meaning. To improve the issue, `CalibratedClassifierCV(method="sigmoid", cv=3)` fits a logistic regression layer on top of the RF's raw scores using 3 inner CV folds. This is Platt scaling, that stretches or compresses the probability distribution so that a predicted arbitrary threshold of 0.4 corresponds more closely to an empirical 40% incident rate. Although the improvement in PR-AUC from calibration is marginal, the improvement in threshold interpretability is high.

### Why SHAP

The model predicts an incident probability for every window, but an on-call engineer receiving an alert needs to know why the alert fired. SHAP (SHapley Additive exPlanations) decomposes each prediction into per-feature contributions with the correct sign. `TreeExplainer` computes exact SHAP values by walking the tree structure, which is efficient and does not require sampling.

`TreeExplainer` requires a raw tree model and cannot peek into a `CalibratedClassifierCV` wrapper. A separate **plain RF** is therefore trained on the full dataset exclusively for SHAP. All evaluation metrics come from the calibrated RF via walk-forward CV. The feature attributions are still valid because the RF component inside the calibrated wrapper is identical — only the output probabilities differ.

### Hyperparameters
`n_estimators=200` are enough trees for stable probability estimates without excessive compute. `max_features="sqrt"` is standard for classification, ensures each tree sees a different random subset of features and keeps the ensemble diverse. `class_weight="balanced"` — automatically sets per-class weights inversely proportional to class frequency, which handles the 20.7% positive rate without requiring manual resampling.

## Training

### Walk-forward (expanding-window) cross-validation

With only 28 days of data, a single temporal split is too noisy: whether the split boundary falls inside or outside an incident cluster is random. Walk-forward CV with 5 folds instead trains on all data up to fold *k* and validates on the next chronological block:

```
Fold 1:  [████████░░░░░░░░░░░]  train → val
Fold 2:  [████████████░░░░░░░]  train → val
Fold 3:  [████████████████░░░]  train → val
Fold 4:  [████████████████████░░]  ...
Fold 5:  [██████████████████████████░░]  ...
```

A fresh model is instantiated per fold so no information leaks across fold boundaries. Each validation window contains ~872 windows with 132–244 positive labels.

### Threshold selection

The alert threshold is computed as the mean of the F1-optimal thresholds across all 5 folds. For W=24, H=6, this yields a threshold of 0.24. The threshold sweep plot (described below) shows how precision, recall and F1 trade off across the full threshold range so an operator can choose based on their own false-alarm tolerance.


## Evaluation

### Primary metric: PR-AUC

With 20.7% positive windows, a classifier that always predicts negative achieves 79.3% accuracy. ROC-AUC is similarly misleading on imbalanced data, as the large pool of true negatives inflates the TNR regardless of how many real incidents the model misses.

PR-AUC measures the model's ability to rank true incidents above false alarms at every possible threshold, which seems an appropriate question for an alerting system. There are no true negatives in the PR curve; every missed incident and every false alarm counts.

The random baseline for PR-AUC is not 0.5 (as it would be for ROC-AUC) but equals the positive rate: **0.207**. The model's PR-AUC of **0.578** represents a **2.79× lift** over this baseline.

**F1** is reported as a secondary metric; it is less-reliable than PR-AUC on imbalanced data.

### Results (W=24, H=6)

| Metric | Value |
|---|---|
| PR-AUC | 0.578 ± 0.100 |
| F1 | 0.375 ± 0.100 |
| Random baseline PR-AUC | 0.207 |
| Lift | 2.79× |
| Optimal threshold | 0.24 (mean across folds) |

The ±0.1 std across folds reflects different incident densities in each 4-day validation window, not model instability.

## Output plots

Six plots are saved to `results/` on every run.

### `pr_curve_H{H}.png` — CV Precision-Recall curves

![PR Curve](results/pr_curve_H6.png)

Each of the 5 folds is plotted in a distinct color, with a bold mean curve and ±1 std band. The red dashed line is the random baseline.

Most fold curves stay well above the random baseline across the full recall range. Fold 3 being the outlier honestly communicates that the model struggles in quieter periods, consistent with SHAP showing the signal is almost entirely level-based.

### `threshold_sweep_H{H}.png` — Operational threshold tuning

![Threshold Sweep](results/threshold_sweep_H6.png)

Precision, recall and F1 plotted against every possible alert threshold, evaluated on the last CV fold. The vertical dashed line marks the F1-optimal threshold for that fold.

This is the plot an operator uses to set their threshold. At threshold 0.24 (deployed value), precision is ~0.50 and recall is ~0.55. Raising the threshold to 0.40 would improve precision to ~0.65 at the cost of recall dropping to ~0.35 — the right trade-off for a low-noise alerting environment.

### `alert_timeline_H{H}.png` — Per-app alert timeline

![Alert Timeline](results/alert_timeline_H6.png)

Shows a single application's alert probability over the last CV fold (the app with the most incident labels in that fold is selected automatically). Top panel: predicted probability with threshold line and fired-alert shading. Bottom panel: true incident windows.

At threshold 0.24, the model correctly fires alerts before all three major incident blocks in the shown period (Jul 14, Jul 15, Jul 17), with one false alarm on Jul 16 where no incident occurs. The purple background shading appears before each red incident block in the bottom panel, reflecting the H=6h prediction horizon.

### `shap_bar_H{H}.png` — Global feature importance

![SHAP Bar](results/shap_bar_H6.png)

Mean absolute SHAP value per feature, ranked. 24h rolling stats dominate, followed by the 6h stats and lag_1, with cross-series features at the margin. The bars confirm that crash-rate level and volatility over the past 24 hours are the main predictors of future incidents.

### `shap_summary_H{H}.png` — Feature effect directions

![SHAP Summary](results/shap_summary_H6.png)

Each dot is one prediction window, coloured by feature value (red = high, blue = low), positioned by its SHAP contribution. For `max_24h`, `std_24h`, and `mean_24h`: high values (red) consistently push probability right (positive SHAP). The wide horizontal spread of `max_24h` shows it is the single feature with the highest individual impact.

### `shap_waterfall_H{H}.png` — Most confident alert explanation

![SHAP Waterfall](results/shap_waterfall_H6.png)

A breakdown of the single highest-probability prediction. Each bar shows how much one feature shifts the probability away from the dataset mean (`E[f(x)] = 0.499`), and the bars stack left-to-right to reach the final prediction.

Take `crash_rate__lag_1 = 754` as the first bar (+0.12). Across the 5,234 training windows, the model learned that when the crash rate one hour ago was 754 (far above any typical value for this app) incidents followed in the next 6 hours in a large fraction of similar cases. SHAP translates this into: "compared to the average window, knowing lag_1 = 754 shifts the incident probability up by 12 percentage points." This is the largest single contribution because a high crash rate right now is the strongest available signal that the rate will remain elevated.

The bars compound: `max_6h = 765` (+0.10) confirms the spike was not a one-step outlier but the peak of a sustained 6-hour period. `max_24h = 765` (+0.08) confirms it has been the worst value across the entire day. `std_24h = 206` (+0.04) and `std_6h = 310` (+0.04) add that the series has been highly volatile. By the time all features have been summed the cumulative probability has risen from 0.499 to 1.0 — every available time scale agrees that this app is in a crash-rate episode.


## Limitations

- 28 days of hourly data yields 5,234 windows, which is workable but insufficient to estimate generalisation reliably — the ±0.10 fold variance is direct evidence. With several months of data the fold variance would shrink and threshold would be more stable.

- One model for 9 applications with different crash rates aims to generalize well for the infrastructure hosting them, but not apps dependencies. The pooled design works because the features are scale-agnostic, but in production each service would benefit from a separately trained or fine-tuned model.

- The threshold shoud be a starting point. At 0.24, the model trades recall for a non-trivial false alarm rate in quieter periods. A production system might add a rule: fire only after N consecutive steps above threshold and tune N per service based on observed pager noise.

- There are no seasonal and only few weekly patterns. 28 days is enough to observe a daily cycle but not sufficient to reliably estimate a weekly and monthly one.


## Usage

```bash
# Set up environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Default run: W=24h, H=6h
python main.py

# Custom parameters
python main.py --W 10 --H 2

# Sweep H over {3, 6, 12, 24} and plot PR-AUC vs horizon
python main.py --horizon_sweep
```

Results are written to `results/`. The full run takes approximately 4-5 minutes depending on hardware (SHAP evaluation takes most of the time).


## Pipeline overview

```
X, y (from features.build_windows)
       │
       ├─► walk_forward_cv  ──► RF + Platt, 5 folds ──► PR-AUC, F1, fold curves
       │
       └─► train_final_model ─► plain RF, full data ──► SHAP values ──► 3 plots
```

## Repository structure

```
cloudAlerting/
├── main.py                          # Pipeline entry point (CLI flags: --W, --H, --horizon_sweep)
├── requirements.txt
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── train.py                     # cross-validation, model training, calibration
│   ├── evaluate.py                  # PR curves, threshold sweep, alert timeline plots
│   └── explain.py                   # SHAP bar, beeswarm, waterfall plots
├── results/                         # output artifacts
└── cloud-monitoring-dataset/
    └── data/application-crash-rate-1/   # 9 CSVs
```
