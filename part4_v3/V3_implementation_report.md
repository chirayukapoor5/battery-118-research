# Battery 118 | Can we predict a temperature rise 30 minutes ahead?

## What the forecast tells an operator

For a forecast issued at 10:01, the model looks at the rack temperature and other readings available by 10:01. At 10:31, we compare the same rack's recorded average temperature with its 10:01 average. A rise strictly above **0.038194444444442865 source units** counts as a positive example. A forecast could help prioritize racks for inspection. The threshold describes a relative rise in this recording. Safety limits would require independent engineering validation.

```mermaid
flowchart LR
    A["Before 10:01<br/>System-current history over 5 to 120 minutes"] --> B["10:01<br/>Rack temperature, recent changes, sensor spread, SOC and current"]
    B --> C["Issue a 30-minute rise forecast"]
    C --> D["10:31<br/>Check the measured temperature change on the same rack"]
    C -.-> E["Optional trajectory trial<br/>Changes at +5, +10, +15, +20, +25 and +30 minutes"]
    E --> D
```

V1's five- and ten-minute estimates used a different January C16 dataset. In V3, a past 10-minute observation window is information already available when the forecast is issued. A +10-minute trajectory prediction is an auxiliary output. The primary outcome always comes from +30 minutes.

## What the experiments achieved

Lagged boosting led development and was frozen for the historical comparison. On the **same 119,592 historical rack-minutes**, it caught **4,192 more rises** than V2 and generated **12,015 more false alerts**. Historical F1 increased by **0.0081**, while precision fell by **3.48 percentage points**. This is a recall–precision trade-off. Its value depends on the cost of checking a false alert versus missing a rise.

| Dataset and procedure | Precision | Recall | F1 | AP | False alerts |
|---|---:|---:|---:|---:|---:|
| Official validation · V2 Extra Trees | 0.495 | 0.771 | 0.603 | 0.650 | 15,944 |
| Official validation · V3 lagged boosting | 0.571 | 0.818 | 0.673 | 0.780 | 12,432 |
| Historical · archived V2 Extra Trees | 0.381 | 0.635 | 0.476 | Unavailable from saved hard labels | 25,341 |
| Historical · frozen V3 lagged boosting | 0.347 | 0.805 | 0.484 | 0.514 | 37,356 |

The frozen confusion matrix is **19,808 true positives**, **37,356 false positives**, **4,796 false negatives** and **57,632 true negatives**. This amounts to **312 false alerts per 1,000 historical rack-minutes**, compared with **212** for V2. Low-load recall improved from **29.3% to 38.4%** and remained much lower than V3's **90.6%** non-low recall. Historical rack recall ranged from **78.4% to 82.6%**. These are rack-minute counts, so the same operating episode may contribute many alerts.

A paired bootstrap resampled the 11 historical dates, keeping all racks and minutes from each selected date together. Its central 95% sensitivity range for the V3 minus V2 F1 change was **−0.035 to +0.052**. The date-block analysis is limited by the small number of days and by uncertainty about events that span dates. The observed gain is insufficient to claim reliable superiority. V3's Brier score also rose from **0.0985** on official validation to **0.2098** on historical dates, indicating that probability performance deteriorated.

![Historical recall and precision by rack](report_figures_v3/historical_by_rack.png)

## Which models and histories generalized?

| Candidate | Forward F1 mean ± fold SD | Mean fit F1 | Official validation F1 |
|---|---:|---:|---:|
| Slope reference | 0.633 ± 0.021 | 0.706 | 0.609 |
| V2 Extra Trees | 0.635 ± 0.056 | 0.808 | 0.603 |
| A · logistic raw | 0.595 ± 0.024 | 0.665 | 0.407 |
| A · logistic with PCA | 0.572 ± 0.049 | 0.629 | 0.459 |
| A · compact thermal features | 0.613 ± 0.028 | 0.673 | 0.414 |
| A · shallow Extra Trees | 0.646 ± 0.085 | 0.806 | 0.571 |
| B · change regression | 0.440 ± 0.038 | 0.578 | 0.406 |
| C · six-output forest | 0.543 ± 0.145 | 0.787 | 0.510 |
| D · lagged boosting | **0.700 ± 0.057** | 0.837 | **0.673** |
| F · hybrid | 0.509 ± 0.118 | 0.633 | 0.425 |

Boosting's mean fit-to-held F1 gap was **0.137**, compared with **0.173** for V2 Extra Trees. That gap still includes changing dates and conditions. It cannot isolate memorization. The six-output forest had a **0.244** gap and high fold-to-fold variation. Its additional outputs did not translate to better rise classification. The shallow trees had higher mean forward F1 than full V2 but lower mean AP (0.664 vs 0.673). PCA improved official validation F1 for the logistic recipe while reducing its forward mean and increasing variability.

| Trailing system window in matched logistic comparisons | 5 min | 10 min | 15 min | 30 min | 45 min | 60 min | 120 min | 5 + 30 + 120 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean forward F1 | 0.582 | 0.576 | 0.560 | 0.554 | 0.568 | 0.568 | 0.546 | 0.551 |

Five minutes ranked highest among the logistic load-window variants. Every load-window variant scored below the compact thermal logistic model on average. The 120-minute history covered **287,352 / 320,896** training origins. All seven windows remained eligible for the same scoring rows. Boosting combines multiple histories and can use them differently from logistic regression.

With the same final forward fold held fixed, boosting's F1 was **0.797, 0.780 and 0.772** with 12, 18 and 25 development dates available, respectively. AP increased over those same fits from **0.878 to 0.888 to 0.893**. Adding older dates helped ranking on this cohort while the chosen cutoffs reduced F1. The smaller training sets used the most recent dates available before the held block, so this check also varies date coverage.

Development-only diagnostics run after the freeze found two simpler configurations worth testing independently. With the same boosting settings, removing all added system windows gave **0.686** official F1 and keeping only the five-minute system window gave **0.696**, versus **0.673** with all windows. The all-window model had higher official AP (**0.780** versus **0.758** and **0.754**). Applying a native 0.5 cutoff to the all-window model also raised official F1 to **0.710** and reduced Brier error from **0.0985 to 0.0823** compared with calibration. These controls weaken the case for longer histories or the calibration procedure as the source of the gain. They were assessed on development data after the original recipe was frozen, and their historical performance remains unknown.

![Forward fold results for all candidates](report_figures_v3/forward_comparison.png)

![Training and held learning curves](report_figures_v3/learning_curves.png)

## What happened during the 30 minutes?

On official validation, **104,341 of 108,661** rows had all minute-by-minute temperature outcomes available from the exports. Within that subset, **21.2%** crossed the original boundary at least once, **18.8%** finished above it, and **15.2%** stayed above it for all final ten minutes. Among fully low-load windows, **17.0%** finished above the cutoff. Crossings that had receded by +30 were more common in windows with some active load (**9.5%**) than in fully low-load windows (**0.7%**). With complete load data, **29.3%** of crossings had a non-low minute from issue time through the minute before the first crossing, with a rack range of **25.5%–32.8%**. This restricted window excludes active load before issue time, and the timing does not establish causation.

The six-output model estimated mean change at +5, +10, +15, +20, +25 and +30 minutes. On official validation its RMSE rose from **0.057** at +5 to **0.125** at +10 and **0.370** at +30. It overpredicted the mean +30-minute change by **0.103 source units**. Ridge and the slope reference produced endpoint RMSEs of **0.396** and **0.362**. The selected boost forecasts the probability of an endpoint rise. The plotted paths come from the separately scored six-output model.

![Measured versus predicted trajectory and forecast error by horizon](report_figures_v3/trajectory_validation.png)

The alternative target results include a maximum-rise model with **AP 0.618** and a sustained-warming model with **AP 0.296** on official validation. They had 22,154 and 15,820 positives respectively, on the same 104,341 complete trajectories. These are different outcomes with different base rates. They cannot establish a gain on the original endpoint task.

## Data and leakage checks

Person 5 supplied 320,896 training origins (80,212 rises), 108,661 official validation origins (20,245 rises), and 119,592 historical benchmark origins (24,604 rises), covering eight racks on battery 118. Person 4 supplied the independent system-minute aggregates used for longer observation windows. All dates are from 2025. The final chronological boundaries were April 3 and April 14. Every model was evaluated on the same primary origins within a split. The fit, calibration, threshold selection and validation boundaries use a strict 30-minute purge. All racks from an origin stay together.

- **Current and recent thermal patterns.** Existing readings describe the rack mean, minimum, maximum, spatial spread and standard deviation across probes, the preceding rack-temperature summaries, SOC and rack current. The added rack features contrast the latest change with earlier movement in the previous five minutes. They proxy acceleration and recent deviations from the mean.
- **Longer electrical histories.** Each 5, 10, 15, 30, 45, 60 and 120-minute window ends at the issue minute. Features include mean magnitude, signed mean, positive and negative active shares, low-load share and change in magnitude. Windows reset at missing minutes and source-day boundaries. Direction shares can reveal bidirectional activity but cannot identify individual reversals or assign physical charging polarity from these exports.
- **Future thermal patterns.** Exact rack, minute and source-day equality reconstructs intermediate outcomes from the available rack records. The archived endpoint label remains the authority at +30 minutes and was checked against matched endpoints. The complete observed path supports timing, persistence, peak and fluctuation analysis. It is used exclusively for labels and retrospective scoring. Train-only median imputation applies to missing system-window features, with native missing-value handling for boosting.
- **Limits of archived rack histories.** Person 5's accepted origins were filtered using the existence of valid future endpoints. Using these rows to determine whether unsupplied past rack measurements exist could expose that future-dependent selection. Longer rack-temperature and SOC sequences, individual probe trajectories and models that need complete causal rack sequences require the full minute-level signal. The supplied exports support the existing five-minute rack history and the independently exported longer system history.

## Experimental controls

| Approach | What was compared |
|---|---|
| Reference | Majority class, extrapolation of the latest five-minute rack-temperature slope, and the original V2 full Extra Trees configuration. |
| A | Regularized logistic models with raw inputs and training-fitted PCA on the same original features, compact thermal features, a window-by-window load ablation and a shallow Extra Trees control. |
| B | Ridge predicts +30-minute change and applies the original rise cutoff to that numerical prediction. |
| C | A joint six-output, regularized forest predicts the thermal trajectory. Training uses rows with all six target endpoints available. The +30-minute evaluation retains the full primary cohort. Results reflect both the modeling change and the auxiliary-label training restriction. |
| D | Shallow histogram boosting compares patterns across the lagged and rolling histories and uses early stopping on a chronological inner tail. LSTM, GRU, temporal CNN and Transformer runs were deferred because the existing environment lacked the neural runtimes and complete causal rack sequences were unavailable. |
| E | Separate tasks using complete future paths compare persistent warming, mean cumulative deviation, maximum increase, a variability proxy and endpoint severity levels. The variability proxy is the 95th percentile of absolute one-minute changes observed at low load on fit rows. It combines physical variation and measurement noise. |
| F | Logistic stacking combines the multiscale A score and predicted 30-minute endpoints from B and C. The blend is trained on a separate chronological tail. |

Four expanding forward folds select the recipe using positive F1, average precision and a worst-fold guard relative to V2. Candidates within one standard error of the leader are compared for complexity. A disjoint chronological block calibrates scores and a later inner block sets the cutoff for classifiers. The regression and trajectory decision rules retain the exact original cutoff in source units. The official validation block must corroborate the F1 gain and meet the V2 average-precision baseline before changing the V2 procedure. The historical benchmark is then scored once for the frozen recipe. It was previously examined in V2, so an independent later recording remains necessary for external confirmation.

**How to read the scores.** Precision is the share of alerts that were correct. Recall is the share of rises caught. F1 balances precision and recall. Average precision (AP) summarizes how well the model ranks rises across cutoffs, and the exported PR-AUC uses trapezoidal integration. Brier score measures squared probability error. MAE and RMSE measure numerical temperature-change error. A change in F1 can reflect better ranking, a change in decision threshold, or both.

## What remains uncertain

The size of the historical gain, the false-alert burden and deterioration in probability accuracy limit a reliability claim. Retain the frozen model as an experimental result. The post-freeze controls make shallower input requirements and the native decision rule candidates for a new, independently recorded validation period. The archives represent one battery and eight racks, with no independent later recording or verified event register. A separate engineering review would be necessary to assign safety significance to an alert.

The CLI, exact commands and output index are in [README.md](README.md). [The original investigation](V3_investigation_and_plan.md) retains the V2 data-quality and distribution-shift audit. The stage outputs retain unsuccessful runs, positive-class precision and recall, AP, PR-AUC, calibration metrics, model fit and scoring times, the frozen setting and input hashes, and prediction keys.
