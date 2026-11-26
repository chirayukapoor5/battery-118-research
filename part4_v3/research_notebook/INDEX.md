# Battery 118 source index

Open [the illustrated PDF](Battery_118_Research_Notebook.pdf) or [the editable Markdown](Research_Notebook.md). Figure source tables use the same split names and units as their original exports. Each case CSV has one row per displayed minute. View offset 0 for model decisions and offset 30 for the observed endpoint.

## Original records

| Source | Use |
|---|---|
| [Person 5 archive](../../person5.7z) | Battery 118 supervised train, validation and test minute-end exports, summary, PCA and guide. Raw upstream probe samples are not included. |
| [Person 4 archive](../../person4.7z) | System-minutes and load labels for battery 118. The notebook reads the separate system-level minute summary, with one row per system-minute. |
| [V2 results](../../part4_regression/v2/results/) | Original V2 results, keyed validation and historical hard predictions and setting record. |
| [V3 investigation](../V3_investigation_and_plan.md) and [V3 implementation](../V3_implementation_report.md) | Recorded research reasoning, original diagnostics and frozen-model interpretation. |
| [V3 training and evaluation results](../results_v3/) and [V3 development-only diagnostics](../diagnostics_v3/) | Fit and held scores, predictions, model freeze and later controls. |

The original archives are referenced in place. The package includes small examples and aggregates. The exact [10-row sample](source_data/sample_10_actual_rows.csv) keeps all source columns. See the [field dictionary](dataset_dictionary.csv), [missing-field and key audit](source_data/field_audit.csv) and [date inclusion log](source_data/recording_dates.csv). All project paths are relative to this package.

## Figures, calculations and traceability

| Page / subject | PNG | Source tables in this package | Original input or result |
|---|---|---|---|
| 1 · Workflow | [PNG](figures/forecast_workflow.png) | [Steps](source_data/forecast_workflow.csv) | Person 5 guide and original outcome definition. The timestamp is an explanatory example. |
| 5 · Distributions | [PNG](figures/split_distributions.png) | [Bin edges, counts and shares](source_data/split_distributions.csv) | All three Person 5 exports. A shared set of bins is used per field. The near-zero RMS bin is narrow and displayed as its own category. |
| 6 · Racks and heatmap | [PNG](figures/racks_correlations.png) | [Rack quantiles](source_data/rack_temperature.csv), [training correlations](source_data/training_correlations.csv) | Person 5 exports. Pearson correlations use train only. |
| 7 · Temperature, current and slope | [PNG](figures/temperature_load_timeline.png) | [Minute data](source_data/temperature_load_timeline.csv) | Person 5 rack 0 validation day with highest average rack RMS. Person 4 whole-system magnitude joined by exact minute. |
| 7 · Temperature and SOC | [PNG](figures/temperature_soc_sample.png) | [Sample by rack](source_data/temperature_soc_sample.csv) | Person 5 training export. The display samples 350 rows per rack with fixed seed 42. |
| 8 · Four thermal patterns | [PNG](figures/four_thermal_cases.png) | [Temperatures and loads](source_data/four_thermal_cases.csv) | Person 5 validation and Person 4 load. Exact same-rack, same-source-day matches. Display choices are deterministic and illustrative. |
| 9 · V2 pilot and full models | Table in PDF | [V2 results](source_data/v2_experiments.csv) | [Keyed V2 metric audit](../audit/scores.csv) based on saved predictions. |
| 10 · Distribution shift | [PNG](figures/operating_shift.png) | [Day means](source_data/daily_shift.csv), [shift statistics](source_data/shift_statistics.csv) | [V3 investigation audit](../audit/). |
| 11 · Forward folds and learning | [PNG](figures/forward_learning.png) | [Fold metrics](source_data/v3_fold_metrics.csv), [fixed-held curves](source_data/learning_curves.csv) | [Runner fold results](../results_v3/fold_metrics.csv) and [diagnostic fit-size checks](../diagnostics_v3/learning_curves.csv). |
| 12 · Logistic and PCA | [PNG](figures/linear_pca.png) | [Plotted metrics](source_data/linear_pca.csv) | [Fold summaries](../results_v3/fold_summary.csv) and official validation metrics. |
| 13 · History windows | [PNG](figures/history_windows.png) | [Window scores](source_data/history_window_f1.csv), [coverage](source_data/history_coverage.csv) | [Coverage audit](../results_v3/history_coverage.csv) and fold summaries. |
| 14 · Extra Trees, boosting and slope | [PNG](figures/trees_boost.png) | [Plotted metrics](source_data/trees_boost.csv) | [Fold metrics](../results_v3/fold_metrics.csv) and [summary](../results_v3/fold_summary.csv). |
| 15 · Change regression and trajectories | [PNG](figures/trajectory_regression.png) | [Horizon errors](source_data/change_metrics.csv), [path means](source_data/predicted_trajectory_means.csv) | [Regression outputs](../results_v3/change_metrics.csv) and [validation trajectory diagnostics](../diagnostics_v3/validation_predicted_trajectory_means.csv). |
| 16 · Hybrid and alternative targets | [Alternative targets PNG](figures/alternative_outcomes.png), [family comparison PNG](figures/model_families.png) | [Alternative outcomes](source_data/alternative_targets.csv), [family scores](source_data/model_families.csv) | [Alternative results](../results_v3/alternative_targets.csv) and primary fold scores. |
| 17 · Calibration and decision cutoff | [PNG](figures/calibration_cutoff.png) | [Reliability bins](source_data/calibration_bins.csv), [cutoff comparisons](source_data/calibration_and_threshold.csv) | Frozen V3 keyed probabilities and [development-only controls](../diagnostics_v3/calibration_comparison.csv). |
| 18 · Ablation and low-load warming | [PNG](figures/ablation_low_load.png) | [Controls](source_data/boost_ablation.csv), [main window results](source_data/v3_fold_metrics.csv), [low-load rates](source_data/low_load_warming_rates.csv), [trajectory summaries](source_data/observed_trajectory_summary.csv) | [Ablation](../diagnostics_v3/boost_feature_ablation.csv) and [observed-path diagnostics](../results_v3/observed_trajectories.csv). The retrospective low-load group requires all measured minutes through the target. |
| 19 · Actual predictions | [PNG](figures/four_prediction_cases.png) | [Cases with saved probabilities and actual outcomes](source_data/four_prediction_cases.csv) | Saved [V3](../results_v3/historical_predictions.csv.gz) and [V2](../../part4_regression/v2/results/test_predictions.csv.gz) historical predictions, Person 4 load and Person 5 rack minutes. Full paths were required for display only. |
| 20 · Confusion matrices | [PNG](figures/confusion_matrices.png) | [Version comparison](source_data/version_comparison.csv) | V2/V3 saved metrics and one-to-one keyed joins. |
| 21 · Comparison by split | [PNG](figures/version_scores.png) | [Version comparison](source_data/version_comparison.csv) | Same source as confusion matrices. |
| 21 · Precision–recall curves | [PNG](figures/precision_recall_curves.png) | [Curve points](source_data/precision_recall_points.csv) | V3 probabilities from [official validation](../results_v3/validation_predictions.csv.gz) and [historical evaluation](../results_v3/historical_predictions.csv.gz). V2 archived probabilities were unavailable. |
| 22 · Date and rack stability | [PNG](figures/historical_stability.png) | [V2 breakdown](source_data/v2_historical_breakdown.csv), [V3 breakdown](source_data/v3_historical_breakdown.csv) | Publication outputs grouped by rack and date. |
| 22 · Measured trajectories by rack | [PNG](figures/observed_paths_by_rack.png) | [Minute-by-minute quantiles](source_data/observed_trajectory_quantiles.csv) | [Observed trajectories quantiles](../results_v3/observed_quantiles.csv), official validation, all complete paths. |

Additional tables include [all V3 model summaries](source_data/v3_fold_summary.csv), [observed trajectory quantiles by rack](source_data/observed_trajectory_quantiles.csv) and [load timing before an observed threshold crossing](source_data/load_before_crossing.csv).

## Reproduction

Run from the project root using the existing project Python environment. These commands read saved data and model outputs. They fit no estimator and perform no new historical inference.

```powershell
& 'E:/spiritops-runtime/venv/Scripts/python.exe' -B part4_v3/research_notebook/build_figures.py
```

Run `render_notebook.py` with a Python environment that has ReportLab and Pillow. The renderer uses the editable Markdown and PNG figures. It prefers Segoe UI on Windows and can use DejaVu Sans when available.
