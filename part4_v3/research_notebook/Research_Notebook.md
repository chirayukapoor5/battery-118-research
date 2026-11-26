# Battery 118

**Illustrated research notebook · V2 to completed V3**

Can we look at a battery rack now and tell whether its average temperature will rise 30 minutes later?

![Forecast workflow](figures/forecast_workflow.png)

**What we see.** At 10:01, past and current measurements enter a model. At 10:31, the actual reading tells us how the forecast did.

**What we observed.** V2 detected 63.5% of historical rises. V3 detected 80.5%, but about two out of every three V3 alerts were false.

**Why it matters.** A forecast could direct attention to a rack. Whether that helps depends on the cost of missed rises and false alerts.

**What it led to.** We compared simpler rules, longer input windows, trajectory forecasts and probability cutoffs on earlier data, then evaluated a frozen model once on the historical dates.

| Project at a glance | Actual data |
|---|---|
| Battery 118 | One battery system with 8 monitored racks, IDs 0–7. |
| Dataset | 549,149 rack-minute examples on 51 included dates, February 27–April 24, 2025. |
| Features | 15 original numeric signals, plus 6 archived principal components. V2 used 13 original predictors in its final model. |
| Signals | Temperature describes rack warmth. Current is electrical flow. Load describes electrical activity. SOC is the recorded fraction of charge remaining. |
| Why 30 minutes? | The Person 5 handoff defined the original 30-minute outcome and a continuous 31-minute record. The supplied documents do not establish that 30 minutes is operationally optimal. Time to inspect a rack is a possible use, rather than a documented design reason. |

---

# How to use this notebook

| Page | Topic |
|---|---|
| 1 | What we wanted to predict and what we achieved |
| 3–5 | Actual rows, field dictionary, data quality and distributions |
| 6–8 | Differences by rack, typical patterns and four real outcomes |
| 9–10 | Original V2 experiments, model selection and distribution shift |
| 11–14 | Chronological folds, overfitting, PCA, longer histories and tree models |
| 15–17 | Regression, trajectories, hybrid models, alternative outcomes and calibration |
| 18–19 | Feature ablation, low load and four real prediction examples |
| 20–22 | Final model comparison, results by day and rack, and conclusions |

### Keep three different times in mind

- **The observation window** is how far back the model looks. V3 tested 5 to 120 minutes of system-current history.
- **The issue time** is when a rack forecast could have been made.
- **The prediction horizon** is +30 minutes. Some trial models also estimated intermediate temperatures, while the primary target always used +30.

Read each page’s chart in this order. Identify the rows and measures, find the pattern, ask what competing explanations remain, and connect it to the next experiment.

**Evidence guide.** The companion [source index](INDEX.md) pairs each figure with the CSV behind it and the original archive or saved output. This notebook describes completed V2 and V3 work. No completed V3.1 run was found in the supplied workspace.

---

# Ten rows from the training data

These are the first ten actual Person 5 rows in export order. Multiple racks share a minute. Values here are rounded for reading. The companion CSV preserves all 30 exported fields at input precision.

| Issue time (Feb 27) | Rack | Mean temp. | Rack current | SOC | Actual Δ30 | Positive |
| --- | --- | --- | --- | --- | --- | --- |
| 08:44 | 0 | 1.779 | 0.000 | 0.300 | 0.879 | 1 |
| 08:44 | 1 | 1.621 | 0.000 | 0.300 | 0.917 | 1 |
| 08:44 | 2 | 1.619 | 0.000 | 0.300 | 0.920 | 1 |
| 08:44 | 3 | 1.634 | 0.000 | 0.300 | 0.928 | 1 |
| 08:44 | 4 | 1.643 | 0.000 | 0.300 | 0.912 | 1 |
| 08:44 | 5 | 1.643 | 0.000 | 0.300 | 0.909 | 1 |
| 08:44 | 6 | 1.665 | 0.000 | 0.300 | 0.918 | 1 |
| 08:44 | 7 | 1.849 | 0.000 | 0.300 | 0.842 | 1 |
| 08:45 | 0 | 1.789 | 0.000 | 0.300 | 0.909 | 1 |
| 08:45 | 1 | 1.634 | 0.000 | 0.300 | 0.945 | 1 |

**How to read one row.** Find the rack and issue time, then read its current temperature and SOC. The measured change represents the same rack 30 minutes later. A positive flag means that change exceeded the cutoff. That change and flag are available only after the forecast.

**Why ten rows can mislead.** This excerpt shows two neighboring minute ends. Neither the proportion of rises nor the temperature range of ten early rows represents the full recording. Use the split distributions on page 5 for comparisons.

---

# Which columns mean what?

| Field family | What it measures and how we used it |
|---|---|
| battery_id, rack_id, available_at | Battery, rack and minute-end key. Used to join records, identify examples and order time. At 10:01 the preceding minute has ended. |
| T_mean, T_min, T_max, T_std, T_spread | Mean, minimum, maximum, standard deviation and range across 96 rack temperature probes. T_std measures spatial variation, not instrument accuracy. |
| T_mean_lag1, T_mean_lag5, T_mean_past5_mean, T_mean_past5_std, T_mean_rate | Recent temperature level, variability and direction. The notebook slope chart uses (T_mean − T_mean_lag5) divided by 5. |
| current_A, current_rms_5min, abs_current_past5, voltage_V | Signed rack current, recent magnitude, recent absolute-current summary and voltage. A and V appear in column names. Independent scaling or calibration was unavailable. Units on charts are source units. |
| soc, PC1–PC6 | Recorded SOC is a fraction. The six PCs are weighted combinations of standardized predictors. |
| delta_T_30min, high_rise | Measured future change and binary outcome. Both are labels, never predictors. |
| split, source_day, sample_count, scenario | Partition and traceability fields. Scenario can use future observations, so keep it out of the model. |
| Person 4 system-minute table | Load state, mean absolute system current and sample direction counts. These describe the whole battery and are shared by racks at a timestamp. Non-low includes a valid sample with absolute system current ≥20 source units. |

There were no duplicate rack-minute keys, and the explicit V2 predictors, archived PCs and target changes were finite. The export requires at least five readings per rack-minute and checks other upstream validity rules. The full raw rack data and signed-current convention were unavailable. Some dates were skipped or excluded, and one validation minute has five racks. A missing feature-row match for a future endpoint is different from a missing archived label. There were **22,832** such unmatched endpoints across the three splits.

The companion null audit found zero blank cells across the 30 exported fields in all splits. This is a check of the already filtered exports. It cannot tell us how many original measurements were missing or rejected.

---

# Three splits, three distributions

![Split distributions](figures/split_distributions.png)

| Split and date range (2025) | Included dates | Rows | Positive rises |
|---|---:|---:|---:|
| Train · Feb 27–Apr 2 | 30 | 320,896 | 80,212 (25.0%) |
| Validation · Apr 3–13 | 10 | 108,661 | 20,245 (18.6%) |
| Historical · Apr 14–24 | 11 | 119,592 | 24,604 (20.6%) |

**What we see.** Each line is the percentage of one split in each bin. Current's near-zero bin is shown separately. Temperatures and rack current use their source scales. SOC is fractional.

**What we observed.** The historical period had higher median rack temperature and probe spread, lower median SOC and more nonzero rack load. Median probe SD rose from 0.415 to 0.807.

**Why it matters.** Conditions used to fit the model differ from those it later encounters. Equal row definitions can still yield different distributions.

**What it led to.** We compared scores by load group and calendar date and selected models with whole chronological blocks.

---

# Differences between racks

![Rack distributions and correlation heatmap](figures/racks_correlations.png)

**What we see.** Left, the median and central 80% of temperatures for each rack and split. Right, linear correlations between selected training features and the future temperature change. Blue and red mark opposite signs.

**What we observed.** All eight racks have later distributions that differ from their early ones. Sensor spread, rack average, slope, SOC and load summarize different aspects of the same minute.

**Why it matters.** A battery-wide average can hide differences between racks. Correlation tells us which variables move together. It does not establish an electrical or thermal cause.

**What it led to.** We kept spatial variation among the input candidates and evaluated the final model separately by rack. We did not use the future-change column as a predictor.

---

# Temperature, load, charge and recent gradients

![Temperature, system load and temperature gradient](figures/temperature_load_timeline.png)

**What we see.** Rack 0 on its validation date with highest daily average rack-current RMS. The top panel overlays system-current magnitude. The lower panel gives the rack's five-minute temperature slope.

**What we observed.** Peaks in electrical activity and changes in temperature do not line up neatly. The slope makes when warming and cooling begin easier to see.

**Why it matters.** The load signal describes the system and temperature describes one rack. A common timestamp alone cannot establish a thermal mechanism.

**What it led to.** We tested recent gradients and trailing current windows that could represent delayed responses.

![Temperature versus state of charge](figures/temperature_soc_sample.png)

**What we see.** A fixed training sample of 350 actual rows per rack. **What we observed.** Similar SOC values can correspond to a broad range of temperatures. **Why it matters.** SOC alone cannot pin down rack warmth. **What it led to.** We kept SOC as one input and checked simpler multivariable controls.

---

# Four observed thermal paths

![Four exact same-rack cases](figures/four_thermal_cases.png)

| Case | Rack | 2025 issue | Actual Δ30 | Label |
| --- | --- | --- | --- | --- |
| Continuous warming | 7 | 04-13 18:22 | 0.240 | 1 |
| Warming then cooling | 3 | 04-11 05:57 | -0.010 | 0 |
| Rise during low load | 7 | 04-08 16:50 | 0.100 | 1 |
| Declining | 3 | 04-13 02:27 | -0.120 | 0 |

**What we see.** The vertical line is issue time. Blue is retrospective pre-issue temperature. Green and the +30 dot are measured outcomes. Brown shading marks system-current magnitude and the dashed line is the cutoff in source temperature units.

**What we observed.** A gradual rise and a low-load rise can both count as positive. A brief rise can cross the line and cool below it before +30.

**Why it matters.** For a forecast at 10:01 the label is 1 only if T(10:31) − T(10:01) exceeds **0.038194444444442865**. That original threshold was the training 75th percentile. The archived readings alone cannot establish its physical significance.

**What it led to.** We preserved that label for fair comparisons and separately tested persistence, peaks and larger rises. These examples were chosen to illustrate distinct patterns.

---

# V2 · the original supervised comparison

**Problem.** Detect positives even though most rows are negative.

**Hypothesis.** Recorded design compared an early thermal baseline with added electrical signals, dimensionality reduction and a tree ensemble.

**Approach.** The pilot used three chronological source dates together across racks. B used 11 thermal and SOC inputs. C added signed rack current and five-minute RMS. D applied train-fitted PCA to C before SVC. A predicted the majority class. Extra Trees was tested on the pilot and the full training data.

| V2 experiment · official validation | Positive F1 |
|---|---:|
| A · majority | 0.000 |
| B · SVC on thermal + SOC | 0.426 |
| C · SVC with current features | 0.420 |
| D · PCA + SVC | 0.416 |
| Pilot Extra Trees | 0.414 |
| Full Extra Trees | 0.603 |

**Observation.** The majority rule classified 81.4% of rows correctly by issuing zero alerts. Full Extra Trees had the highest positive F1 and became V2's frozen selection.

**Conclusion.** Positive F1 captured the detection goal better than accuracy alone. Full versus pilot training varied both training size and date coverage, so the difference cannot identify a single cause.

**Next step.** We reconstructed the confusion matrices and analyzed when later data differed.

---

# V2 · the drop on later dates

![Operating conditions and feature shift](figures/operating_shift.png)

**Problem.** V2's validation F1 was 0.603, and historical F1 was 0.476.

**Hypothesis.** A change in recorded operating conditions could contribute to the drop.

**Approach.** Rebuilt scores from saved keyed predictions. Compared feature ranges and distributions, daily means and results by load state. The KS distance compares how far two cumulative distributions separate.

**What we see.** Actual date-level temperature means and the six largest measured feature shifts from training to historical data.

**Observation.** At least one V2 input lay outside its training range on 23,979 historical rows. V2 low-load recall fell from 75.9% to 29.3%, and non-low recall fell from 82.5% to 71.7%.

**Conclusion.** Distribution shift is established. A changed low-load mix alone cannot explain the fall because performance also fell within the load groups.

**Next step.** Test methods inside expanding date blocks and retain load-stratified diagnostics. Page 20 shows the original and new confusion matrices on the same splits.

---

# Chronological folds and overfitting

![Forward folds and learning curves](figures/forward_learning.png)

**Problem.** Nearby observations reuse information. For example, forecasts issued at 10:01 and 10:02 have almost the same future observation window. Neighboring racks can also share the same load.

**Hypothesis.** A simpler or regularized model might transfer better to later dates.

**Approach.** Four folds expand the training prefix (10, 15, 20 and 25 dates) and hold the following five dates. All racks at a timestamp stay together. Purging means dropping fit origins whose +30 minute endpoint reaches a held boundary. Imputation, scaling and PCA are fitted within the training partition. Cutoff selection uses a separate inner chronological tail.

**What we see.** Left, dates change across folds. Right, the held dates stay fixed while the model receives different amounts of recent training data.

**Observation.** Mean F1 gaps from fit to held were 0.173 for V2 Extra Trees, 0.137 for lagged boosting and 0.244 for the six-output forest. Boosting's fixed-held F1 moved 0.797 → 0.780 → 0.772, while ranking improved by average precision.

**Conclusion.** The gaps and unstable scores show a generalization problem. Operating changes also affect the gap. A random split could hide both issues by sharing almost identical examples across its boundary.

**Next step.** Use fold means, worst-fold results and official validation to choose candidates. Keep model fit and historical evaluation distinct.

---

# Logistic regression and PCA

![Linear methods](figures/linear_pca.png)

**Problem.** Correlated predictors and small feature sets can change how a model transfers over time.

**Hypothesis.** A simple regularized linear classifier or compressed inputs might be more stable.

**Approach.** Logistic regression adds weighted inputs and turns the result into a probability. Regularization limits the influence of individual coefficients. PCA compresses inputs into combinations with high variance. The comparison fits scaling and PCA on each fit block and uses the same starting inputs.

**What we see.** Fit, forward-held and official F1 for raw logistic, fold-fitted PCA and added compact thermal gradients.

**Observation.** Forward means were 0.595, 0.572 and 0.613. Official F1 was 0.407, 0.459 and 0.414. The previously archived six PCs retained 95.45% of variance across the 15 inputs. V2 pilot D's matched 13-input six-component PCA retained 97.88%.

**Conclusion.** Retaining most variance did not guarantee better classification. PCA improved official logistic F1 but reduced its forward mean. The change of ranking across date blocks matters.

**Next step.** Test historical inputs with an unchanged logistic recipe, and compare with nonlinear models.

---

# How far back should we look?

![Input windows and available history](figures/history_windows.png)

**Problem.** Temperature can lag behind electrical activity. Longer summaries might add useful context or blur the relevant minutes.

**Hypothesis.** Some system-current history windows might help the same model forecast +30.

**Approach.** Test 5, 10, 15, 30, 45, 60 and 120 trailing minutes. Use magnitude, signed current, fractions of positive and negative active samples, low-load share and changes in magnitude. Reset at gaps and recording boundaries. Rack summaries in the handoff provide recent five-minute history. Longer tests use the separate system-minute stream.

**What we see.** Left, held F1 with fold variability versus the compact thermal logistic reference. Right, source coverage.

**Observation.** The five-minute window was highest among load-window logistic variants (0.582 forward F1). None beat the thermal logistic reference (0.613). A 120-minute window was available for 287,352 of 320,896 training origins.

**Conclusion.** Longer history did not help this logistic recipe on average. The result does not settle whether shorter versus longer history helps boosting.

**Next step.** Compare nonlinear models and use matched feature ablations to check where a gain could come from.

---

# Extra Trees and lagged boosting

![Tree methods against the slope reference](figures/trees_boost.png)

**Problem.** A linear model may miss combinations of recent warming and changing load.

**Hypothesis.** Modest nonlinear models could learn these combinations while controlling complexity.

**Approach.** Extra Trees averages trees built with randomized splits. Re-created V2 used 64 trees, depth 14 and at least 20 rows per leaf. The shallow trial used depth 8 and at least 80 rows per leaf and included added history features. Boosting adds small trees that correct prior errors. The lagged trial used depth 3, regularization and early stopping on an inner chronological period. A five-minute slope extrapolation served as a low-cost reference.

**What we see.** Fit, held and official F1 for the tree versions and slope rule.

**Observation.** Shallow Extra Trees had 0.646 forward F1 versus 0.635 for V2, but lower average precision. Boosting led with 0.700 and had 0.673 official F1 versus V2's 0.603 and the slope's 0.609.

**Conclusion.** Boosting passed development selection and confirmation. The shallow-tree trial also changed features, so its result cannot isolate the effect of depth.

**Next step.** Freeze the boosting procedure for a historical comparison and use development-only controls to check its feature and cutoff choices.

---

# Regression and multi-output trajectories

![Observed and predicted trajectory, plus error by horizon](figures/trajectory_regression.png)

**Problem.** A binary answer gives no estimate of the amount or timing of a rise.

**Hypothesis.** Predicting numerical change or learning a path might improve the final classification.

**Approach.** Ridge regression predicts change at +30. A multi-output forest jointly estimates +5, +10, +15, +20, +25 and +30. Both classify the +30 point with the original cutoff. The forest fit required six available endpoints. All primary scoring rows kept their archived +30 label.

**What we see.** Matched validation means and RMSE, an error score that gives larger misses more weight. Auxiliary horizons use exact observed endpoints where available.

**Observation.** The forest's RMSE rose from 0.057 at +5 to 0.125 at +10 and 0.370 at +30. The slope baseline's endpoint RMSE was 0.362. Ridge gave 0.396. Official F1 was 0.406 for ridge and 0.510 for the forest.

**Conclusion.** The trajectory model provides interpretable intermediate outputs but lagged the classifier on the fixed endpoint. Fewer eligible forest training rows could also affect the comparison.

**Next step.** Keep trajectory possibilities separate from the selected model's probability and test whether combining signals helps.

---

# Hybrid model and other warming targets

![Alternative target results](figures/alternative_outcomes.png)

**Problem.** The same endpoint can hide a short spike, sustained warming or a decline after an earlier peak.

**Hypothesis.** Combining complementary scores might improve endpoint predictions. Alternative tasks might describe a different aspect of heating.

**Approach.** The hybrid used a chronological inner block to blend classifier, ridge and trajectory scores. Separate target trials included staying above the cutoff in the final ten minutes, mean cumulative deviation, maximum rise, severity cutoffs and a low-load variability proxy.

**What we see.** Average precision (AP) and positive rates across alternative tasks on 104,341 complete official validation trajectories. AP summarizes ranking across cutoffs and should be read alongside prevalence.

**Observation.** The hybrid reached 0.425 official F1 on the original target. The separate maximum-rise outcome had AP 0.618 with 22,154 positives. Persistent warming had AP 0.296 with 15,820 positives.

**Conclusion.** Blending did not improve the endpoint task. Alternative targets describe different outcomes, so their scores cannot establish an improvement over V2. The low-load variability proxy combines possible real changes and measurement effects.

**Next step.** Keep original and alternative results separate. Obtain verified sensor and operating evidence before attaching physical meaning to a different cutoff.

---

# Probability calibration and alert cutoff

![Calibration behavior and cutoff trials](figures/calibration_cutoff.png)

**Problem.** A model can rank warming cases well and still issue alerts at an unsuitable rate.

**Hypothesis.** Training-only probability calibration and a chronological decision cutoff might improve alerts.

**Approach.** Calibration adjusts model scores into probabilities on an inner fit period. A later inner block selected the alert cutoff. In the frozen model a probability above roughly 0.3375 issues an alert. The original temperature label cutoff stays fixed.

**What we see.** Left, grouped mean predictions against actual event frequency. The diagonal is a perfect probability match. Right, development-only tests of cutoff and calibration changes for the same all-window boosting recipe.

**Observation.** Brier error was 0.0985 on official validation versus 0.2098 historically. On official validation the frozen rule gave 0.673 F1. A 0.5 cutoff on calibrated probabilities gave 0.690 and native probabilities with 0.5 gave 0.710.

**Conclusion.** The selected calibration procedure did not improve this official development comparison. The controls were run after freezing, so their historical scores remain unknown.

**Next step.** Compare a native cutoff and calibrated rules on independent later data, with alert costs agreed in advance.

---

# What did load actually add?

![Matched feature ablations and low-load outcomes](figures/ablation_low_load.png)

**Problem.** Boosting changed both the model and the information used. We also observed rises when system current stayed low.

**Hypothesis.** Longer load windows might explain the gain, and low load might reduce the chance of a rise without eliminating it.

**Approach.** An ablation removes input groups while holding the recipe fixed. After freezing, development-only boosting controls compared thermal inputs, added five-minute load and all seven windows. Complete measured paths compared origins with non-low activity to paths that stayed low throughout.

**What we see.** Left, the boosting controls on forward folds plus official validation. Right, the proportion crossing the cutoff at any time, at +30, or for the whole final ten minutes.

**Observation.** On official validation, thermal-only and five-minute controls reached F1 0.686 and 0.696 versus 0.673 for all windows. All windows had the highest AP (0.780). Even with fully low load, 17.0% of complete paths finished positive. Temporary crossings were more common with some active load (9.5% vs 0.7%).

**Conclusion.** Longer windows cannot explain the improvement on their own. Warmth during low load has multiple possible explanations, including delayed cooling and unmeasured conditions.

**Next step.** Test the shorter model on a later recording with complete causal rack and system histories.

---

# Four real V3 decisions

![Four saved prediction examples](figures/four_prediction_cases.png)

| Case | Rack | 2025 issue | Actual Δ30 | V3 prob. | V2 alert | V3 alert / label |
| --- | --- | --- | --- | --- | --- | --- |
| Correct rise | 4 | 04-17 22:38 | 0.058 | 0.750 | 0 | 1/1 |
| Correct no-rise | 7 | 04-19 16:18 | -0.522 | 0.150 | 1 | 0/0 |
| False alert | 2 | 04-24 03:59 | -0.031 | 0.650 | 1 | 1/0 |
| Missed rise | 5 | 04-21 02:00 | 0.112 | 0.180 | 0 | 0/1 |

**What we see.** Four actual historical rows, one from each outcome group. Blue ends at issue time. Green is measured afterwards. The +30 dot determines the archived ground truth. The original V2 decision and V3's saved probability are shown below each case in the table.

**What we observed.** V3 caught rack 4's +0.058 rise, which V2 missed. V2 issued a false alert on rack 7 as it cooled by 0.522, while V3 withheld the alert. Both models alerted incorrectly on rack 2 and missed rack 5's +0.112 rise.

**Why it matters.** True positive, true negative, false positive and false negative are specific decisions at the chosen probability cutoff. A no-rise decision includes stable and cooling racks.

**What it led to.** Use pooled counts and date-level checks to judge the alert rule. These four examples illustrate behavior and do not estimate its frequency.

---

# Official validation and the historical benchmark

![Actual confusion matrices for both versions](figures/confusion_matrices.png)

| Version | Precision | Recall | F1 | AP | FP / FN | Low-load recall |
| --- | --- | --- | --- | --- | --- | --- |
| V2 Valid. | 0.495 | 0.771 | 0.603 | 0.650 | 15,944 / 4,638 | 0.759 |
| V2 Hist. | 0.381 | 0.635 | 0.476 | — | 25,341 / 8,988 | 0.293 |
| V3 Valid. | 0.571 | 0.818 | 0.673 | 0.780 | 12,432 / 3,677 | 0.795 |
| V3 Hist. | 0.347 | 0.805 | 0.484 | 0.514 | 37,356 / 4,796 | 0.384 |

**What we see.** Each row of a matrix is a measured outcome. Columns are model decisions. Precision is the share of alerts that were correct. Recall is the share of rises caught. F1 balances precision and recall.

**What we observed.** Validation favored V3 on precision and recall. Historically, V3 caught 4,192 extra rises and added 12,015 false alerts compared with V2.

**Why it matters.** The headline historical F1 gain is only 0.008. Its paired date-block 95% sensitivity interval was −0.035 to +0.052. The sign of the difference is uncertain.

**What it led to.** Freeze one evaluation per recipe and seek later data for confirmation. Historical V2 AP is unavailable because only hard decisions were saved. The validation V2 AP shown comes from an exact-configuration recreation.

---

# What changes with the alert cutoff?

![V2 and V3 scores compared by split](figures/version_scores.png)

**What we see.** Bars compare the two fixed alert rules separately for official validation and historical data. **What we observed.** V3 gained historical recall but lost historical precision. **Why it matters.** Missing a rise and sending a false alert have different costs. **What it led to.** Evaluate both metrics and track low-load recall before considering any operational use.

![Precision–recall curves from saved probabilities](figures/precision_recall_curves.png)

**What we see.** V3's precision–recall curves trace all probability cutoffs. **What we observed.** AP fell from 0.780 to 0.514 on the historical dates. **Why it matters.** A cutoff change alone cannot account for the loss in ranking. **What it led to.** Check a simpler model and cutoff on independent data before using the probabilities operationally.

---

# What we can conclude

![Historical results by date and rack](figures/historical_stability.png)

**What we see.** Historical F1 across 11 dates and recall across all eight racks. **What we observed.** Scores vary by day as well as rack. **Why it matters.** A pooled score averages over these differences. **What it led to.** Keep complete dates and racks together for evaluation and request a verified event register.

![Observed 30-minute temperature paths by rack](figures/observed_paths_by_rack.png)

**What we see.** The median and upper tenth percentile boundary of observed temperature change at each validation minute for every rack. **What we observed.** The medians and warmer paths differ across racks and evolve across the forecast window. **Why it matters.** One mean curve can obscure the paths the model needs to distinguish. **What it led to.** Track errors by both rack and horizon in further trajectory work.

We observed a clear shift in operating conditions, identified examples of warming at low load and showed that the endpoint definition can hide temporary rises. Lagged boosting performed best under the predeclared selection. The evidence does not establish reliable superiority over V2 or dangerous overheating detection. Longer rack sequences, raw electrical order and sensor calibration were unavailable, so neural sequence experiments were deferred. Independent later recordings and an agreed alert cost are needed to test reliable use.
