# Part 4 · Rack temperature forecasting

Predict the mean temperature five and ten minutes ahead for eight racks in container C16. The notebook and CLI run the same code and generate the same split audit, scores, predictions, and figures.

## Quick start

Run these commands in PowerShell from the project root, where both `data.7z` and `person3_results.7z` are available. This package was evaluated with Python 3.11. Use a `tar` executable with 7z support on PATH, such as the one bundled with Windows or `bsdtar` on other systems.

```powershell
py -3.11 -m venv .\part4_regression\.venv
.\part4_regression\.venv\Scripts\python.exe -m pip install -r .\part4_regression\requirements.txt
.\part4_regression\.venv\Scripts\python.exe -m unittest part4_regression.test_run -v
.\part4_regression\.venv\Scripts\python.exe .\part4_regression\run.py
.\part4_regression\.venv\Scripts\python.exe .\part4_regression\run.py --horizon-minutes 10
.\part4_regression\.venv\Scripts\python.exe -m jupyterlab .\part4_regression\part4_supervised_regression.ipynb
```

If `py` is unavailable, invoke Python 3.11 by its full path on the first line. In JupyterLab, use **Restart Kernel and Run All Cells**. The notebook defaults to the kernel’s Python interpreter. If JupyterLab and the model dependencies are in separate environments, set `PART4_PYTHON` to the executable with the model dependencies before launching JupyterLab. The shared runner extracts only the required inputs into a temporary directory and reads the fixed exports without refitting upstream transformations.

To execute the notebook from a fresh kernel and save the outputs without opening JupyterLab, use the same environment from the project root.

```powershell
.\part4_regression\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=30 .\part4_regression\part4_supervised_regression.ipynb
```

The CLI defaults to five minutes and writes to `part4_regression/results/`. Select `--horizon-minutes 10` to write the same seven files under `part4_regression/results/10min/`. The notebook runs both horizons with the additional temperature-change experiment enabled. Use `--project` to locate the two archives elsewhere and `--output` for a separate results directory. Set `PART4_RESULTS` when launching the notebook to direct its run to a separate folder for comparison. For an exploratory boosting run justified by validation residuals, pass `--boosting --output .\part4_regression\results_boosting`. The primary results cover persistence, OLS, and Ridge.

## Forecast and split contract

- A forecast issued at 10:01 predicts the bin `[10:05, 10:06)` for the same rack. Source labels require at least eight readings with `time_status == "ok"` and 96 valid temperature channels per retained reading.
- Exact label lookup by rack and `available_at + 5 minutes` preserves 32 valid training labels whose future minute had no complete engineered feature row. At ten minutes, the same origin targets the bin `[10:10, 10:11)` by joining on `available_at + 10 minutes`. This recovers 80 training labels without a future feature row.
- The original chronological embargo is retained. Labels at or beyond the train and validation cutoffs are purged. The resulting train / validation / test counts are 15,312 / 5,096 / 5,096 at five minutes and 15,272 / 5,056 / 5,056 at ten minutes.
- Persistence uses the current raw temperature. OLS and Ridge use either the 14 standardized predictors or the six shared PCs. Ridge alphas are chosen by validation RMSE before test scoring.

## Results

| Output | Contents |
|---|---|
| `results/split_audit.json` | Split counts, exclusion reasons, PCA variance, and the validation-selected model displayed in the figures |
| `results/metrics.csv` | RMSE in °C, R², and absolute and percentage RMSE gain over persistence |
| `results/predictions.csv` | Validation and test observations and forecasts, with rack, origin time, and target time |
| `results/ridge_validation.csv` | Candidate alphas, validation RMSE, and selections |
| `results/test_by_rack.csv` | Test metrics by rack and model |
| `results/test_trace.png`, `results/test_residuals.png` | Test trace, residual plot, and RMSE comparison by rack |
| `report_notes.md` | Project report draft with results and limitations |

The verification run used an existing Python 3.11 modeling environment and a fresh Python 3.12 Jupyter kernel with `PART4_PYTHON` pointing to that modeling environment. The focused test suite includes fold embargo, change-target alignment and model-selection checks.


## Improving forecast accuracy

Run the additional comparison for both horizons from the project root.

```powershell
.\part4_regression\.venv\Scripts\python.exe .\part4_regression\run.py --check-improvement
.\part4_regression\.venv\Scripts\python.exe .\part4_regression\run.py --check-improvement --horizon-minutes 10
```

Each horizon has an `improvement/` folder. Its `blocks.csv` records training-fold and validation-block RMSE, row counts and timestamps. In `metrics.csv`, the `selected` column identifies the forecast chosen before test scoring. Use that model’s column in `predictions.csv` to retrieve its forecasts. The file `test_by_rack.csv` gives the historical test scores by rack.

The candidate predicts temperature change from the 14 original predictors with depth-two histogram gradient boosting. The decision requires lower pooled training walk-forward RMSE against persistence, lower pooled validation RMSE against the earlier model, and improvement in at least two of three consecutive validation blocks. Each horizon uses one fixed configuration.
