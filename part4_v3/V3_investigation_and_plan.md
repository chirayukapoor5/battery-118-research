# Battery 118 | Three trends behind the forecast errors

**Investigation and V3 implementation plan • 26 November 2026 • For approval**

The V2 classifier caught 63.5% of recorded temperature rises on the historical benchmark. Only 38.1% of its alerts were correct. Three checks explain why predicting a rise is harder on later dates. They do not establish that overfitting is the cause.

| Verified trend | What the data showed | Why it matters |
|---|---|---|
| Operating conditions changed | Median within-rack temperature dispersion rose from 0.415 in training to 0.807 on the historical test. One in five benchmark rows exceeded a training feature range. | A model trained on earlier operating patterns must extrapolate. |
| Small changes drive part of the task | The positive boundary is only 0.03819 source units. Even with low system load throughout the next 30 minutes, 18.35% of training rows were positive. | Labels are internally consistent. Their physical significance needs measurement evidence. |
| Detection deteriorated within load groups | Low-load recall fell from 75.9% on validation to 29.3% later. Non-low recall fell from 82.5% to 71.7%. | The changed proportion of low-load rows alone cannot explain the decline. |

## What we verified

We read all 549,149 supervised rows, aligned both saved prediction files to their source keys, rebuilt the scores, reconstructed PCA projections, examined target endpoints, and measured drift and error concentration. No new classifier was trained, tuned or benchmarked.

| V2 Extra Trees | Validation | Historical benchmark |
|---|---|---|
| TP / FP / FN / TN | 15,607 / 15,944 / 4,638 / 72,472 | 15,616 / 25,341 / 8,988 / 69,647 |
| Precision / recall / F1 | 0.495 / 0.771 / 0.603 | 0.381 / 0.635 / 0.476 |
| Accuracy | 81.06% | 71.29% |

Precision is the share of alerts that were correct. Recall is the share of actual rises detected. F1 balances the two. The validation majority-class rule achieved higher accuracy than V2 (81.37%) while detecting zero rises. Accuracy alone would reward the wrong behavior here.

## Decision

Approve a bounded development study before considering monitoring use. Preserve the 30-minute target, every eligible scoring row and all prior artifacts. Seek later battery-118 data for independent confirmation. The present project contains no such recording.

---

# How to read a rack forecast

A rack is a group of battery modules with temperature probes. Imagine walking past eight racks every minute with a clipboard. For each rack you write down the average temperature, how far apart its probe readings are, and how much electrical current has recently flowed. A forecast uses the clipboard as it looked at that minute. The answer can be checked only after time passes.

| What happens | Example for a forecast issued at 10:01 |
|---|---|
| 1. Observe | The minute ending at 10:01 and earlier readings provide the inputs. Each rack has its own record. |
| 2. Predict | V1 estimates the same rack’s average temperature at 10:06 and 10:11, giving five and ten minutes of lead time. V2 asks a different question on battery 118: will the rack warm by more than the project threshold by 10:31? |
| 3. Check | When the outcome arrives, compare the forecast with the recorded value for the same rack and exact minute. A temperature forecast has an error in degrees. A rise alert is counted as a hit, false alert, miss or correctly quiet minute. |
| 4. Decide what it is good for | A temperature estimate could help someone plan when to look again. A rise alert could help prioritize which rack to examine. A rise above this dataset’s threshold is not a verified overheating incident. |

**How to read the results aloud.** On the historical battery-118 dates, V2 caught about 63 of every 100 actual rises. Of every 100 alerts it raised, about 38 were correct. These are different groups of 100. One measures how often a rise gets missed, the other how often checking an alert would find the predicted rise. Adjacent rack-minutes can describe the same warming episode.

**Why check all three trends?** A pooled score tells us how often the forecast worked. Measuring operating conditions asks when the model encountered unfamiliar readings. Measuring the size of the rise asks what the label means. Checking performance inside each load group asks whether changing operating conditions alone explain the errors. Together they guide the next experiment. No safety benefit or improvement from V3 has yet been measured.

---

# Data dictionary and timing

One observation is one rack at one minute end, identified by battery_id, rack_id and available_at. For an origin at 10:01, the outcome is the mean of the minute ending at 10:31 minus the mean of the minute ending at 10:01. Strictly above the training 75th percentile is class 1; equality is class 0. Rows are correlated across neighboring minutes and the eight racks.

| Partition | Source dates in 2025 | Rows | Positives | Prevalence |
|---|---|---|---|---|
| Train | Feb 27–Apr 2; 30 included dates | 320,896 | 80,212 | 25.00% |
| Validation | Apr 3–13; 10 dates | 108,661 | 20,245 | 18.63% |
| Historical test | Apr 14–24; 11 dates | 119,592 | 24,604 | 20.57% |

| Field family | Meaning and use |
|---|---|
| T_mean, T_min, T_max, T_std, T_spread | Thermal summaries of 96 rack probes (Tmp0–95). Within-rack dispersion reflects spatial variation and cannot measure sensor precision. |
| T_mean_lag1, T_mean_lag5, T_mean_past5_mean, T_mean_past5_std, T_mean_rate | Recent temperature history and change. Together with the five thermal summaries and rack state of charge (soc), these are the 11 inputs in V2 B. |
| current_A, current_rms_5min | C adds signed minute current and recent load magnitude. RMS squares raw readings, averages within each minute, equally averages five minute means and takes the square root. |
| voltage_V, abs_current_past5, PC1–PC6 | Two more inputs make the archived 15-feature PCA. Its six scores are valid for that representation only. |
| delta_T_30min, high_rise | Measured future change and its binary label. Outcomes only. |
| source_day, split, sample_count, scenario | Provenance, partition, sample count and retrospective scenario. Scenario uses information up to three hours in either direction. No identifiers, future-derived fields or split metadata in model inputs. |
| System load_state | Person 4 rule: any valid system reading of absolute current ≥20 makes a minute non-low. Link by battery and exact minute end. Future load can be used only to characterize outcomes retrospectively. |

The handoff requires five or more readings per minute, valid current and SOC, Connect=1, Error=0 and 31 consecutive valid minutes from origin through target. Daily resets omit cross-midnight histories. March 1, 6, 8 and April 1 were skipped for import/quality issues; March 13 and April 9 were explicitly excluded. The exports contain accepted forecast origins. They cannot independently prove raw signal continuity, probe calibration or reasons for every exclusion.

---

# Tests before interpreting scores

| Check performed | Outcome and limit |
|---|---|
| Keys, schema, ordering | All keys unique and nonmissing, all 15 original numeric inputs and six PCs finite. Same battery, eight rack IDs, correct split and chronological origin order. Apr 12 at 01:17 has racks 0–4 only. Kept those five rows. |
| Recompute the target | Q75 = 0.038194444444442865. All labels match strict greater-than. The future endpoint could be matched in the same-rack export for 526,317 rows; all their deltas reproduced. For 22,832 rows the endpoint is absent as a feature row. Their stored label rule, but not their original raw measurement, could be checked. |
| Boundary leakage | Last train label ends Apr 3 00:00; first validation origin is 00:11. Same 11-minute separation at Apr 14. No overlap of these timestamp boundaries. Operating events spanning midnight are still unverified. |
| PCA lineage | Applying the 6 × 15 archived loading matrix to training-standardized inputs reproduced every split to within 1.3 × 10⁻¹⁴. Retained variance 95.45%. On the 28,832 pilot C rows, six components of the 13-input correlation matrix independently give 97.88%. |
| Score and prediction parity | Validation/test source keys and labels matched the saved prediction exports. Confusion counts, precision, recall and F1 matched the reference CSVs. V2 training predictions, fitted winner and probability vectors were not saved. AP, calibration, a train–validation performance gap or a learning curve cannot be recovered from hard labels alone. |
| Distribution and subgroup tests | Compared medians, quantiles, min/max support, KS statistics, Wasserstein distances and pairwise correlations. Tabulated prevalence, confusion and error magnitudes by date, rack, scenario and contemporaneous load. KS is an effect size here; treating rack-minutes as independent for a p-value would be misleading. |
| Stability | Recounted scores after removing one complete date at a time, including all racks. Validation F1 range 0.585–0.631; benchmark range 0.451–0.490. The fall persists. These sensitivity ranges are not confidence intervals. |

## What the old experiment established

Recomputed validation F1: majority 0.000; SVC B 0.426; C 0.420; D 0.416; pilot Extra Trees 0.414; full Extra Trees 0.603. Adding the two load inputs to this pilot SVC or compressing C with PCA did not improve its F1. The full/pilot Extra Trees comparison changes both training size and date coverage. It does not isolate either cause.

V2 used 64 trees, depth 14, 20 rows per leaf, square-root feature sampling, balanced weights and seed 42. It used predict(), i.e. binary argmax (a positive probability above 0.5; ties go to class 0). Weighting may shift the decision trade-off, but probability quality is unmeasured. Reproducing scores on development data is a proposed step.

---

# Trend 1 | The model encountered different conditions

![Daily conditions](figures/daily_conditions.png)

Each dot averages eligible rack-minute rows on one source date. Missing dates break the lines. The panels show temperature, electrical load magnitude and the proportion of positive outcomes. The change is not a uniform rise in all three quantities.

| Median or coverage | Train | Validation | Historical test |
|---|---|---|---|
| Rack mean temperature | 25.166 | 25.034 | 26.966 |
| Within-rack temperature SD | 0.415 | 0.484 | 0.807 |
| State of charge | 0.455 | 0.416 | 0.354 |
| Five-minute RMS current | 0.000 | 0.000 | 3.860 |
| Any of 13 C inputs outside the training range | 0 | 555 (0.51%) | 23,979 (20.05%) |

Temperature dispersion alone exceeded its training range on 23,671 historical rows. Its KS statistic was 0.519; its Wasserstein distance (distribution displacement) was 0.477 source units, or 2.42 training standard deviations. The RMS-current/signed-current correlation changed from +0.039 in training to −0.695 on validation. Extreme values alone do not describe this shift.

The retrospective work scenario appeared on zero training rows, 41,109 validation rows and 112,552 benchmark rows. Use it only to describe exposure. Covariate and class-prevalence shifts are verified. A change in the physical relationship between the same inputs and the outcome (concept drift) remains a hypothesis. Being inside all marginal ranges would not guarantee a familiar input combination either.

---

# Trend 2 | The label is small relative to observed changes

![Observed temperature-change distributions](figures/rise_distribution.png)

Thin lines show the 5th–95th percentiles. Thick bars show the middle half; vertical ticks show medians. The dashed line is the original positive boundary.

| Target-quality check | Train | Validation | Historical test |
|---|---|---|---|
| Within ±0.01 source units of boundary | 19,569 (6.10%) | 3,886 (3.58%) | 4,313 (3.61%) |
| Within ±0.05 | 83,890 (26.14%) | 28,033 (25.80%) | 23,625 (19.76%) |
| Exactly at cutoff, class 0 | 30 | 8 | 9 |
| Median 30-minute change | −0.0441 | −0.0446 | −0.0509 |
| 95th percentile change | +0.8439 | +0.1753 | +0.3714 |

In training, 267,472 rows had low system load continuously from the forecast through its target. Of those, 49,086 (18.35%) crossed the threshold. Their median change was −0.0554 and their 75th percentile was +0.0214. Low electrical load need not mean thermal equilibrium. Residual heat, ambient conditions and measurement variability are possible explanations; these data cannot distinguish them.

Of 8,988 historical missed rises, 1,115 were within ±0.01 of the boundary and 449 had a rise ≥1 source unit. Rack 0 at Apr 21 04:03 was a false negative with a +5.241 rise; rack 7 at Apr 19 15:45 was a false positive followed by −2.201 cooling. These extremes illustrate opposite failure modes. They do not estimate typical severity.

The bands are sensitivity checks, not a sensor error specification. Keep every observation and the unchanged target. Verify probe resolution, refresh rate, aggregation and calibration against raw data before assigning physical meaning. Any alternative label must be separately named and justified independently of performance.

---

# Trend 3 | Detection fell even within load groups

![Recall by load and F1 by date](figures/performance_by_condition.png)

Left: percentage of actual rises caught within each origin load state. Right: F1 across all racks on each source date. Each dot is a date, not an independent thermal event.

Low-load recall fell from 75.9% to 29.3%; non-low recall fell from 82.5% to 71.7%. Applying the validation within-load recalls to the historical benchmark mix of positives gives 81.2% recall. Actual recall was 63.5%. Changing the mix of these two groups alone does not explain the fall. Unknown confounding remains.

| V2 historical error check | Observation |
|---|---|
| Load and rack | 3,374 low-load and 5,614 non-low rises missed. Rack recall ranged from 54.9% to 76.1%. |
| Transient periods | Recall was 75.2% just after a load transition versus 63.1% under steady states. A transition means an observed low/non-low change in the last five minute-to-minute steps. It does not measure rapid current reversals. |
| Operating regime | The work group accounted for 25,070 false positives and 8,818 misses. It also accounts for 94% of historical test exposure. Counts alone overstate how much this reveals about regime-specific risk. |
| Typical error | False positives had a median future change of −0.058 and median RMS current of 17.17. Misses had medians +0.103 and 7.88. The model sometimes forecast warming during subsequent cooling. |
| Concentration over time | 3,038 same-rack consecutive false-positive runs; 1,651 missed-positive runs. The ten longest accounted for only 6.38% and 4.62% of the error rows, respectively. Apr 18 had 1,757 misses across 3,063 rises. |

These results justify analyzing temporal context and error costs. They do not license dropping difficult dates, choosing rack-specific cutoffs from the benchmark or labeling error runs as verified physical events.

---

# Root causes and five priorities for V3

| Rank | Plausible explanation | Evidence, limitation and discriminating test |
|---|---|---|
| 1 | Changed operating coverage | Later thermal dispersion and load patterns differ. Extrapolation is plausible. Retest the same frozen reference across expanding development periods; quantify marginal and joint support. |
| 2 | Ambiguous physical significance of small rises | Many quiet-period positives and observations near the threshold. Large misses also occur. Compare error by magnitude and obtain independent sensor resolution data. |
| 3 | Insufficient causal thermal/load context | A five-minute history can miss slower warming or cooling. Test trend baselines and one longer-history family on the same rows. Predictive associations do not establish heating mechanisms. |
| 4 | Inappropriate operating point or probability calibration | Balanced class weights and the default decision can favor recall. V2 hard predictions cannot distinguish poor ranking from poor calibration. Save out-of-fold probabilities before changing cutoffs. |
| 5 | Excess model capacity or lack of independent events | ET improved with more dates; neighboring minutes share measurements. No saved train scores demonstrate memorization. Compare capacity and learning curves on paired folds. |

## Five highest-impact changes

1. Lock the published task and official partitions, reproduce the V2 comparator on development, and seek genuinely later data.

2. Replace single-period selection with purged expanding windows; save training and out-of-fold decisions, probabilities and gaps for every configuration.

3. Introduce stronger thermal and linear baselines before attempting a more complex classifier.

4. Ablate delayed thermal/load context on identical forecast origins. Require causal source availability and documented fallbacks.

5. Select complexity, calibration and cutoffs on development only; accept a simpler model or retain V2 when gains do not generalize.

## Inventory and experiment ownership

V1: data.7z, person3_results.7z and part4_regression/run.py, notebook, tests, reports and results concern January C16 absolute temperature at +5/+10 minutes. Reuse key-alignment and purging principles; do not transfer its labels or 14-input PCA. Person 4’s labels_118_20a_seconds/ contains system minutes and four-PC, single-day rack snapshots. No fitted system clusters or verified event table were supplied.

Person 5’s data_118_multiday/ holds the three 30-column supervised CSVs, summary.json, pca_components.csv and train_pca_pipeline.joblib. Its guide requires A–D and Extra Trees comparisons, positive-class metrics, runtime, keyed predictions, confusion and missed-case analysis. V2 implements these in part4_regression/v2/run_v2.py, results/selection.json, *_scores.csv, *_predictions.csv.gz and V2_battery_118_results.pdf. V3 baselines, ablation, calibration and episode metrics are research extensions. Preserve the mandatory V2 evidence.

---

# Validation, selection and benchmark firewall

| Outer fold | Expanding fit prefix (included 2025 training dates) | Held-forward dates |
|---|---|---|
| 1 | First 10 dates through March 10 | Dates 11–15, March 11–17 |
| 2 | First 15 through March 17 | Dates 16–20, March 18–22 |
| 3 | First 20 through March 22 | Dates 21–25, March 23–27 |
| 4 | First 25 through March 27 | Dates 26–30, March 28–April 2 |

All racks at a timestamp stay together. Fit only where label_end = available_at + 30 minutes is strictly before the first held origin. Score only labels whose complete target falls within the held measurement block. Include a midnight bin end only if its readings belong to that source day. Keep the original unavailable dates. Group whole events when verified; otherwise document date blocks as proxies.

Use forward inner blocks in each training prefix for tuning, feature selection, calibration and decision cutoffs; purge every inner boundary too. Fit imputation, scaling, PCA and feature selection inside each fit. Use a terminal chronological inner tail for early stopping. Never use random early-stopping splits or shuffle time-dependent observations. If a held block lacks a class, retain its rows, flag undefined metrics and apply only predeclared fallback rules.

Compare every candidate on the same outer origins. Primary selection uses mean held-forward positive F1; also require mean AP at least as high as the re-created V2 reference and worst-fold F1 within 0.02 of reference or better. Predeclare before fitting: among eligible contenders within one standard error of the highest mean F1, prefer a simpler model with comparable worst-fold performance. Order: naive/thermal rules, linear, then trees ordered by fitted complexity. One SE is a parsimony heuristic, not a confidence bound for dependent folds.

The published train Q75 defines the same target for all folds. Recomputing it per fold would change the question. Refit the selected recipe on eligible official training dates. For calibrated recipes, retain separate time-ordered calibration/decision tails or use nested chronological cross-fitting; never silently invalidate calibration by refitting the base on the calibration tail. Record actual fit sizes and compare with matched controls.

Use the official April 3–13 validation block once for development confirmation against V2. It has already appeared in V2. If it fails to corroborate a gain, retain V2 or report inconclusive. Freeze code, feature list, fitted preprocessing, training keys, model, decision cutoff, environment and hashes before a single historical benchmark evaluation. No subsequent repair based on that result. Request data after April 24 with matching provenance or another independently held event set. No independent benchmark is available here.

---

# Candidate models, features and ablations

| Experiment | Fixed starting configurations and fair controls |
|---|---|
| Simple references | Majority class, constant training-prevalence probability, 30 × trailing five-minute temperature slope, and persistence of the most recent completed 30-minute change. Repeat the last change only when t−30 and t are known at t. Fixed zero-change fallback on missing history; log coverage. |
| Linear | Standardized logistic, unpenalized and L2 with C = 0.1 or 1. Pair the same 13 inputs with and without fold-fitted 95%-variance PCA. Compare coefficient stability and lost predictive signal by paired AP/F1. |
| Bagged trees | Exact V2 ET and a shallower ET (64 trees, depth 8, minimum leaf 80; other settings unchanged). One Random Forest control matched for training rows and depth/leaf budget. No best-seed search; seed 42. Test tree PCA only as a matched 13-input control. |
| Gradient boosting | Histogram classifier, depth 2 or 3, learning rate 0.05, minimum leaf 100, L2 = 5, ≤100 iterations. Early-stop on a purged inner temporal tail with patience 10. If the API lacks a temporal hook, choose iterations from staged scores there. |
| Continuous change | Ridge and one shallow histogram regressor predict delta_T_30min; classify strictly at the original rise cutoff. Report RMSE, MAE, R² and positive metrics; continuous predicted change is an AP ranking score. Keep this distinct from V1. |
| Optional later | LightGBM or XGBoost only if available/approved and a specific controlled comparison remains. CatBoost, quantile models, SHAP or deep sequences require a demonstrated need. No new package needed for the first pass. |

Start with C. Test 15/30-minute temperature slopes and slope change as one family. Separately test historical load exposure; squared current is a resistive-heating proxy, not measured heat. Then consider SOC change and same-origin rack-minus-peer mean with coverage information. Test 60-minute history, EWMA, extrema or interactions only if the shorter histories replicate. Add/drop each family with fixed model settings on identical folds; keep failures. Preserve a feature availability ledger.

Use exact rack and battery keys, trailing timestamps, resets on gaps and source-day boundaries. Current direction cannot be interpreted as physical charge/discharge until verified. Longer raw-sample RMS cannot in general be reconstructed from signed minute means. The supplied CSVs support complete 30-minute prior-origin history for 307,304/320,896 training rows and 104,261/108,661 validation rows. These are coverage checks, not permission to remove observations.

Crucially, exported forecast origins were filtered for valid future targets. Do not use the presence of a supervised row, including another rack’s row, as a real-time availability signal. Request a complete causal minute table and status flags for deployable peer/long-history features. Defer families whose availability cannot be verified; use documented causal fallback or fold-fitted imputation without changing scoring keys.

---

# Overfitting, probability and alert diagnostics

**Every candidate, including unsuccessful ones.** Record training and held-forward precision, recall, F1 and average precision on every fold. Save the signed train-minus-validation gap for each metric, fold means and sample SDs, worst fold, class counts, feature list, fitted complexity, regularization, seed, stopping iteration, fit time and inference time. Training scores are resubstitution diagnostics. Use probabilities or continuous ranking scores for AP; constant scores have AP equal to prevalence.

**Chronological learning curves.** Fit at increasing contiguous prefixes (40%, 70%, 100% of each eligible fit interval). Score on the same next held block, with purge, preprocessing and calibration refitted correctly at each size. Show train and held curves and dates for each candidate. Compare simpler and more complex settings at equal data budgets. Widening gaps with flat or worse future AP/F1 count against complexity. Changing date coverage remains a competing explanation.

**Cutoff versus ranking.** Save precision–recall curves, AP, secondary ROC-AUC, equal-count calibration bins and Brier score. For score-only regression or trend rules mark probability metrics inapplicable unless a valid probability mapping is fitted. Compare default decisions against inner-development F1-maximizing cutoffs, deterministic ties favoring the higher cutoff. Show F2, achievable recall at precision ≥0.60 and precision at recall ≥0.75, including infeasibility. Never select threshold from the benchmark.

**Calibration and costs.** If needed, fit sigmoid calibration first; allow isotonic only with sufficient chronological support. Separate data for fitting calibration and selecting a decision cutoff using purged inner tails or cross-fitting. Use load-specific thresholds only if they replicate on development and the load state is known at origin. Obtain a declared false-positive/false-negative cost ratio before making cost-optimal claims. Target-label threshold and alert-probability cutoff are distinct.

**Complete evaluation.** Report accuracy, balanced accuracy, specificity, MCC, precision, recall, F1/F2, AP, ROC-AUC, Brier where applicable, confusion counts and runtime. Compare by rack, date, load, magnitude, confidence and prior operating exposure. Use paired date-block resampling, all racks together, with block-length sensitivity. Few independent dates limit precision. Never bootstrap individual rack-minutes as independent.

**Events and interpretation.** Without an independent event register, call contiguous signals alert or outcome episodes. Freeze gap/reset, minimum duration, cooldown and one-to-one matching on development. Report false episodes per observed rack-day, duplicate alerts, and lead/delay only when onset is defined. Use blocked feature-family permutation on held-forward data, linear coefficients and representative time traces. Partial dependence or SHAP is optional and must respect feature support. Association is not causation.

---

# Prioritized implementation roadmap

All proposed paths are inside part4_v3/. Work is sequential unless explicitly independent. Estimates are budgets for planning, not measured V3 runtimes.

| Stage / prerequisite | Inputs → deliverable and acceptance | Cost, risk and skip condition |
|---|---|---|
| 1. Integrity / start | Archives and V2 hard predictions → config/inputs.json, key manifests and paired reference replay. Validate hashes and match historical decisions. | Minutes. Required; explain any mismatch before comparisons. |
| 2. Drift and quality / 1 | Accepted rows and system minutes → extend audit/ tables for raw quality, stable load and boundary mass. | Minutes; raw coverage and physical claims deferred without raw data. |
| 3. Errors / 1–2 | V2 scores and keyed outputs → development probability replay, out-of-fold score ledger and reviewed error cases. | Minutes. Skip retrospective probability metrics if scores unavailable. |
| 4. Baselines / 1–3 | Fixed folds and thermal inputs → src/baselines, fold manifest, leakage fixtures. Require matched rows for simple rules, logistic and V2 reference. | Minutes/fold. Required. Apply causal fallback on gaps. |
| 5. Features / 4 | Complete minute histories if available → src/features, availability ledger and perturbation tests. | Minutes to ~1 h. Skip families that rely on unverifiable inputs. |
| 6. Ablations / 4–5 | Same rows, fixed models → results/metrics/ with one-family addition/removal, capacity comparisons and curves. | Tens of minutes to hours; log failures and deferred runs. |
| 7. Candidates / 6 | Approved small grid → complete paired fold diagnostics, ranks and resource log. | Sequential expensive fits. Stop at budget; optional packages need approval. |
| 8. Decisions / 4,7 | Inner out-of-fold scores → PR points, calibration and operating-cost tables. Evaluate on held outer blocks. | Minutes after scores exist. Skip optional calibration where support is poor. |
| 9. Change regression / 4–6 | Same rows and delta → continuous and thresholded metrics. | Minutes to ~1 h. Include simple control; quantile model optional. |
| 10. Robustness / 6–9 | Fold predictions → blocked uncertainty, strata, learning curves, episode examples. | Minutes. No physical-event claims without event boundaries. |
| 11. Freeze / 8–10 | Selected recipe or retained V2 → models/, hash manifest, decision memo. | Minutes. Mandatory before benchmark access. |
| 12. Benchmark / 11 | Frozen model → one historical result, paired V2 comparison and separate independent-data score if available. | Minutes plus external data lead time. No return to tuning. |
| 13. Handoff / 12 | Run log, hashes and predictions → clean replay, notebook, technical report and presentation. | Minutes to hours. Never skip artifact parity or final integrity checks. |

Estimate: a 320,896 × 13 float64 matrix alone is ~32 MiB. Allow 2–4 GiB peak for data frames, models and buffers; measure the first fold. Start with ≤12 primary configurations × four outer folds × three prefix sizes (up to 144 fits before inner selection/ablations). First-pass cap: 300 fits or four CPU-hours. Run expensive candidates sequentially. Report unfinished configurations rather than silently changing scope.

---

# Preservation and definition of done

Architecture after approval: README.md, config/, src/, notebooks/, tests/, results/metrics/, results/predictions/, results/figures/, models/ and reports/. Use fresh run IDs with exclusive-create outputs. The current audit/ and figures/ contain planning evidence only. V3 must not import modules in ways that write caches into V1/V2. Use existing Python 3.11, NumPy 2.0.2, pandas 2.2.3 and scikit-learn 1.9.1; log full environment and machine details.

| Release gate | Required evidence |
|---|---|
| Legacy integrity | All prior project files and archives receive per-file SHA-256s. Same paths and hashes before/after planning. Repeat pre-/post-implementation snapshots with new names. Never overwrite, delete, move or rename existing files, commits or branches. All V3 temporaries, caches and outputs stay under V3. |
| Reproducibility | Replay V1 and V2 in disposable directory-layout mirrors under V3 with read-only inputs. V2 has a fixed output directory; do not run it against historical artifacts in place. Compare deterministic predictions, settings and scores; runtimes may differ. V3 gets its own CLI, environment, fitted-model artifacts and clean-kernel notebook. No V3 reproducibility claim until its implementation exists. |
| Fixed task | Original target and official partitions, full scoring populations, identical keys across comparisons. No difficult-row removal, random temporal splits, benchmark balancing, cherry-picked dates/racks/seeds or recalculated labels to improve scores. |
| Leakage and overfitting | Folds pass strict label-end purges, gap/midnight fixtures and future-input perturbation tests. Training-only transforms, feature selection, early stopping, calibration and decision selection. Every candidate has the specified training/validation metrics, gaps, folds, variability, learning curves and complexity settings. |
| Fair selection | Original/PCA comparisons use equal information; algorithms use matched training budgets. Keep all runs and unsuccessful experiments. Prefer simpler stable models within prespecified tolerance. Record AP/F1 trade-offs and operating costs. |
| Historical benchmark | Freeze and hash the entire procedure before one evaluation. Never revise it in response to this result. Report if V3 fails to outperform V2, and retain V2 or a simpler reference if warranted. An independent chronological cohort is required to confirm generalization. |
| Honest scope | Precision ≥0.60, recall ≥0.75 and F1 ≥0.67 are aspirations. An informative negative result meets scientific acceptance. Operational monitoring requires unit/threshold review and field evidence. |

## Evidence index

audit/checks.json, structural_checks.csv and scores.csv support target, PCA, key and metric checks. quantiles.csv, shift.csv, correlations.csv, mix.csv and daily.csv give distribution results. error_groups.csv, profiles.csv, runs.csv and leave_one_date_out.csv cover conditional errors and concentration. coverage.csv quantifies history availability. preservation_before.json and preservation_after_planning.json are the legacy manifests. The three PNG charts are under figures/.

**Status: investigation complete; proposed V3 experiments await approval.** Training diagnostics for new candidates, model selection, implementation integrity/replay checks and external confirmation are future gates.
