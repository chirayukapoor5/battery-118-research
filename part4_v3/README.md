# Battery 118 thermal forecasting V3

Given the rack measurements available at issue time, predict whether its mean temperature will have risen by more than **0.038194444444442865 source units** exactly **30 minutes later**. This is the original V2 target. The 5–120 minute observation windows describe past system current, and the +5 to +25 minute trajectory outputs describe auxiliary forecast endpoints.

## Reproduce on Windows

Run from the project root with Python 3.11. The original execution used the existing project environment at `E:\spiritops-runtime\venv\Scripts\python.exe`. Windows `tar` must support 7z archives. The runner reads the Person 4 and Person 5 archives from the project root relative to its own file. It verifies the saved V1/V2 checksum manifest before training and again at the end.

```powershell
$python = 'E:/spiritops-runtime/venv/Scripts/python.exe'
& $python -B -m unittest discover -s part4_v3 -p test_v3.py -v
& $python -B part4_v3/run_v3.py --output replay_results
& $python -B part4_v3/development_diagnostics.py --reference replay_results --output replay_diagnostics
& $python -B part4_v3/summarize_v3.py --results replay_results --diagnostics replay_diagnostics --output replay_figures
```

Use a compatible local virtual environment if that executable is unavailable. Create it inside V3 if needed. Package installs for this project belong in a virtual environment.

```powershell
py -3.11 -m venv part4_v3/.venv
& 'part4_v3/.venv/Scripts/python.exe' -m pip install -r part4_v3/requirements.txt
```

Use fresh output directory names. Each reproduction performs one historical evaluation after the development decision is recorded. Comparing frozen replays is for reproducibility only. The development diagnostics script uses training and official validation data. The summary script reads saved predictions and verifies the artifacts without running historical inference again.

## Results and reproduction files

| File | Purpose |
|---|---|
| `results_v3/fold_metrics.csv`, `fold_summary.csv`, `performance_gaps.csv` | Exact counts and training/held metrics, runtime and cross-fold ranks. Training rows for the calibrated candidates are the model fit rows, separate from their calibration and cutoff tails. |
| `results_v3/change_metrics.csv` | Per-horizon regression errors. Intermediate metrics use exact observed labels where available. The 30-minute endpoint uses every held primary row. |
| `results_v3/alternative_targets.csv` | Supplementary target-specific precision, recall, F1 and calibration on complete trajectories, with variable denominators and prevalence. |
| `results_v3/freeze.json`, `frozen_model.joblib`, `frozen_fit_keys.csv.gz` | Frozen choice, hashes, fitted estimator and model-fit keys. Load the joblib only from a trusted recreation of this project and use the pinned environment. |
| `results_v3/historical_metrics.json`, `historical_predictions.csv.gz`, `historical_breakdown.csv` | One historical evaluation for the frozen procedure and subgroup analysis. Benchmark keys and labels are verified against V2. |
| `results_v3/history_coverage.csv`, `observed_trajectories.csv`, `observed_quantiles.csv` | Available system-history windows and retrospective thermal trajectories from train and validation. Use `diagnostics_v3/observed_load_before_crossing.csv` for active-load timing among observed rises. The similarly named proportion in the main exploratory CSV counts active windows that never crossed and has a different denominator. |
| `diagnostics_v3/learning_curves.csv`, `calibration_comparison.csv`, `validation_trajectory_predictions.csv.gz` | Fixed-fold learning curves, native/calibrated/cutoff comparisons and matched trajectory predictions. |
| `report_figures_v3/verification.json` and PNGs | Input and output verification, paired day-block F1 sensitivity interval and report figures. |

Sources and scope are described in the implementation report and the earlier investigation. Original battery-118 rack minute data prior to future-label filtering, ordered raw electrical samples, verified event boundaries and an independent later recording were absent from the supplied archives.
