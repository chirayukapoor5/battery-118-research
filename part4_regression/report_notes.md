# Part 4 · Supervised rack temperature forecasting

## How Part 4 uses supervised learning

For every rack and forecast time, we pair the readings already available with the temperature actually observed five or ten minutes later. During training, that later measurement provides the answer the model learns to predict.

```mermaid
flowchart TD
    A["Current and recent readings from one rack"] --> B["Pair with the observed temperature 5 or 10 minutes later"]
    B --> P["Persistence baseline<br/>Carry the current temperature forward"]
    B --> L["Linear regression<br/>Fit 14 scaled predictors or six principal components"]
    B --> R["Ridge regression<br/>Fit with a penalty selected on validation"]
    B --> G["Gradient boosting<br/>Predict the change from the current temperature"]
    L --> V["Select on chronological validation data for each horizon"]
    R --> V
    G --> V
    P --> V
    V --> F["5 minutes: boosted change"]
    V --> T["10 minutes: six-component linear regression"]
    F --> E["Score against observed temperatures on identical rows per horizon"]
    T --> E
    P --> E
    E --> M["Report RMSE in °C, R² and percentage RMSE reduction over persistence"]
```

The worked examples and selected models’ scores appear alongside this workflow on pages 1–4 of the [illustrated guide](rack_forecasting_illustrated_notes.pdf).

## Objective and evaluation design

The experiment predicts mean battery rack temperature in °C at two horizons, exactly five and ten minutes after the forecast origin. Source readings flagged for review were excluded. Each rack-minute target averages the means of all 96 temperature channels across at least eight retained readings. Each reading in an accepted bin must have all 96 channels valid. Feature origins and labels were joined by exact rack and minute-end timestamp. For example, a forecast made at 10:01 uses observations through the bin ending at 10:01 and targets the bin ending at 10:06 or 10:11, respectively.

The shared chronological train, validation, and test partitions and their five-minute embargoes were preserved. Labels reaching either the next split boundary or a minute without a valid observation were excluded. At five minutes, this yielded 15,312 training, 5,096 validation, and 5,096 test examples. Constructing labels from the source readings preserved 32 training examples whose future minutes had valid temperatures but lacked complete engineered features. Persistence used the unscaled rack temperature at the forecast origin. OLS and Ridge used either 14 standardized predictors or six principal components, both inherited from the training-fitted preparation. Ridge selected alpha 0.01 on validation for both representations. Each model was scored on the same holdout rows.

## Five-minute results

The table is ordered by unrounded test RMSE. Each gain is the percentage reduction in pooled RMSE relative to persistence in that split.

| Forecast | Validation RMSE (°C) | Validation R² | Validation gain | Test RMSE (°C) | Test R² | Test gain |
|---|---:|---:|---:|---:|---:|---:|
| OLS, 14 features | 0.164041 | 0.972010 | 13.32% | 0.186169475 | 0.990992 | 19.66% |
| Ridge, 14 features | 0.164043 | 0.972010 | 13.32% | 0.186171088 | 0.990992 | 19.65% |
| Ridge, six PCs | 0.170506 | 0.969761 | 9.91% | 0.192415058 | 0.990378 | 16.96% |
| OLS, six PCs | 0.170506 | 0.969761 | 9.91% | 0.192415066 | 0.990378 | 16.96% |
| Persistence | 0.189260 | 0.962743 | 0.00% | 0.231714146 | 0.986046 | 0.00% |

OLS with 14 standardized features had the lowest validation and test RMSE. It reduced test RMSE by 0.045545 °C relative to persistence and had lower RMSE on every rack. Ridge produced nearly identical results within each representation. The six PCs retained 97.23% of training feature variance and reduced the feature count from 14 to six. The reduction increased OLS test RMSE by 0.006246 °C. Six-PC OLS still improved on persistence by 16.96%.

## Five-minute residuals

The validation-selected full-feature OLS model overpredicted by 0.061167 °C on average in test. The standard deviation of observed minus predicted temperature was 0.024 °C in the lowest quartile of predicted temperatures and 0.348 °C in the highest. The rack 0 trace shows why a small pooled error can hide larger misses. Both forecasts stayed near the peak for several minutes after the rack began cooling. Full-feature OLS test RMSE ranged from 0.169490 °C on rack 7 to 0.193098 °C on rack 2.

## Ten-minute results

From the same feature origins, the exact same-rack lookup at `available_at + 10 minutes` yielded 15,272 training examples, 5,056 validation examples and 5,056 test examples. Labels at or beyond the next cutoff excluded 80 training and 80 validation origins. An unavailable label excluded a further 48 training origins and the final 80 test origins. The source lookup recovered 80 training labels whose target minute lacked a complete feature row. Each test rack supplied 632 predictions. [Split audit](results/10min/split_audit.json)

| Forecast | Validation RMSE (°C) | Validation R² | Validation gain | Test RMSE (°C) | Test R² | Test gain |
|---|---:|---:|---:|---:|---:|---:|
| Ridge, six PCs | 0.311948 | 0.899384 | 7.26% | 0.348222839 | 0.968452 | 13.18% |
| OLS, six PCs | 0.311948 | 0.899385 | 7.26% | 0.348222841 | 0.968452 | 13.18% |
| OLS, 14 features | 0.322061 | 0.892755 | 4.25% | 0.354615579 | 0.967283 | 11.59% |
| Ridge, 14 features | 0.322065 | 0.892753 | 4.25% | 0.354618189 | 0.967283 | 11.59% |
| Persistence | 0.336353 | 0.883025 | 0.00% | 0.401096132 | 0.958144 | 0.00% |

Six-PC OLS had the lowest validation RMSE. Both Ridge fits selected α = 0.01 on validation. On test, six-PC Ridge was ahead of six-PC OLS by less than 0.000001 °C. Six-PC OLS reduced test RMSE by 0.052873 °C over persistence and beat persistence on all eight racks. Its mean residual was −0.1059 °C. In the rack 0 trace, observed temperature fell around 14:15 while both forecasts remained near the earlier peak. [Pooled scores](results/10min/metrics.csv) · [Ridge tuning](results/10min/ridge_validation.csv) · [Rack scores](results/10min/test_by_rack.csv) · [Trace](results/10min/test_trace.png) · [Residuals](results/10min/test_residuals.png) · [Predictions](results/10min/predictions.csv)

## Comparison and limitations

Using six PCs raised OLS test RMSE by 0.006246 °C at five minutes and lowered it by 0.006393 °C at ten minutes. The validation-selected linear models reduced test RMSE relative to persistence by 19.66% and 13.18%, respectively. These percentages use each horizon’s eligible origins and observed future temperatures.

The 54-hour recording comes from eight racks in one container. Adjacent forecast windows overlap and racks share operating conditions. The results describe performance in a later period on those same racks. Additional periods and containers would be needed to assess broader generalization. The primary tables above compare persistence and linear models.

## Five-minute supporting outputs

- [Split audit](results/split_audit.json), [pooled metrics](results/metrics.csv), and [Ridge validation scores](results/ridge_validation.csv)
- [Forecast trace](results/test_trace.png), [residuals and rack comparison](results/test_residuals.png), [per-rack test metrics](results/test_by_rack.csv), and [individual forecasts used to compute residuals](results/predictions.csv)

## Improving accuracy under chronological validation

We fitted a model to the future change in rack temperature and added its prediction to the observed rack mean. A fixed configuration of 80 boosted trees (maximum depth 2, learning rate 0.05, minimum 120 rows per leaf, L2 penalty 5) limited the complexity of the correction. We used no rack identifiers, future inputs or random validation split.

We evaluated on the third and fourth quarters of training origins using expanding training windows. For each fold, training labels had to precede the first scored origin by more than five minutes. We then fitted the candidate on the complete supervised training cohort. Before test scoring, we required lower pooled walk-forward RMSE than persistence, lower pooled validation RMSE than the earlier validation-selected forecast, and lower RMSE in at least two of three consecutive validation blocks.

| Horizon | Earlier model | Validation RMSE, earlier → candidate (°C) | Historical test RMSE, earlier → candidate (°C) | Selection |
|---|---|---:|---:|---|
| 5 minutes | 14-feature OLS | 0.164041 → 0.157979 | 0.186169 → 0.154749 | Boosted temperature change |
| 10 minutes | Six-PC OLS | 0.311948 → 0.318478 | 0.348223 → 0.264125 | Six-PC OLS |

Both candidates beat persistence in both walk-forward training folds. At five minutes, the candidate won two validation blocks, reduced pooled validation RMSE by 3.70%, and reduced historical test RMSE by 16.88% against the earlier OLS and 33.22% against persistence. It beat OLS on all eight test racks. [Five-minute fold scores](results/improvement/blocks.csv) · [Pooled scores](results/improvement/metrics.csv) · [Rack scores](results/improvement/test_by_rack.csv)

At ten minutes, the candidate won the first two validation blocks. In the last block, RMSE rose from 0.492690 °C to 0.543994 °C, which outweighed those earlier gains. Six-PC OLS therefore remained selected. The historical test favored the candidate, illustrating how a choice based on a single period can change with operating conditions. The test period had already been examined in the original analysis. A later recording evaluated with these choices frozen is needed to measure prospective performance. [Ten-minute fold scores](results/10min/improvement/blocks.csv) · [Pooled scores](results/10min/improvement/metrics.csv)
