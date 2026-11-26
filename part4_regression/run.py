"""Train and evaluate five- or ten-minute-ahead battery rack temperature forecasts."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from threadpoolctl import threadpool_limits


PROJECT = Path(__file__).resolve().parent.parent
EMBARGO = pd.Timedelta(minutes=5)
KEYS = ["rack_id", "available_at"]
META = ["available_at", "rack_id", "sample_count"]
FEATURES = [
    "T_mean", "T_min", "T_max", "T_std", "T_spread", "current_A", "voltage_V",
    "T_mean_lag1", "T_mean_lag5", "T_mean_past5_mean", "T_mean_past5_std",
    "T_mean_rate", "abs_current_past5", "current_sq_past5",
]
PCS = [f"PC{i}" for i in range(1, 7)]
TEMPERATURES = [f"Tmp{i}" for i in range(96)]
SPLITS = ("train", "validation", "test")
REPRESENTATIONS = {"original": FEATURES, "standardized": FEATURES, "pca": PCS}
BOUNDARIES = (pd.Timestamp("2025-01-23 02:26:24"), pd.Timestamp("2025-01-23 13:13:12"))
EXPECTED = {
    5: {"train": 15312, "validation": 5096, "test": 5096},
    10: {"train": 15272, "validation": 5056, "test": 5056},
}
EXPECTED_RECOVERED_TRAIN = {5: 32, 10: 80}
ALPHAS = (0.01, 0.1, 1, 10, 100)
NAMES = {
    "persistence": "Persistence",
    "ols_standardized": "OLS · 14 features",
    "ols_pca": "OLS · 6 PCs",
    "ridge_standardized": "Ridge · 14 features",
    "ridge_pca": "Ridge · 6 PCs",
    "gradient_boosting": "Gradient Boosting",
}


def archive_command(*args):
    try:
        return subprocess.run(["tar", *map(str, args)], check=True, capture_output=True,
                              text=True, timeout=30).stdout
    except FileNotFoundError as error:
        raise RuntimeError("Put a tar executable with 7z support (such as bsdtar) on PATH.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Archive command failed: {error.stderr.strip()}") from error


def extract_inputs(project, destination):
    raw_archive = project / "data.7z"
    shared_archive = project / "person3_results.7z"
    for archive in (raw_archive, shared_archive):
        if not archive.is_file():
            raise FileNotFoundError(archive)
    # Select only archive members matching the expected flat rack file names.
    source_members = {}
    for name in archive_command("-tf", raw_archive).splitlines():
        match = re.fullmatch(r"C16_SUBSYS_0\.BCMS_([0-7])_[\d_-]+to_[\d_-]+_tmp\.csv", name)
        if match:
            rack = int(match[1])
            if rack in source_members:
                raise ValueError(f"Multiple source files for rack {rack}")
            source_members[rack] = name
    if set(source_members) != set(range(8)):
        raise ValueError(f"Expected eight rack CSVs, found racks {sorted(source_members)}")
    shared = PurePosixPath("person3_results")
    members = [shared / f"{split}_{kind}.csv" for split in SPLITS for kind in REPRESENTATIONS]
    members.extend([shared / "experiment_summary.json", shared / "pca_components.csv"])
    archive_command("-xf", raw_archive, "-C", destination, *source_members.values())
    archive_command("-xf", shared_archive, "-C", destination, *members)
    return {rack: destination / name for rack, name in source_members.items()}, destination / shared.name


def minute_target_bins(readings, rack):
    """Aggregate retained readings to valid minute-ending temperature labels."""
    retained = readings.loc[readings["time_status"].eq("ok")].copy()
    timestamps = pd.to_datetime(retained["timestamp"], errors="raise")
    if timestamps.isna().any() or timestamps.duplicated().any():
        raise ValueError(f"Rack {rack} has missing or duplicate retained timestamps")
    temps = retained[TEMPERATURES].apply(pd.to_numeric, errors="coerce").to_numpy()
    valid = np.isfinite(temps).all(axis=1)
    means = np.full(len(retained), np.nan)
    means[valid] = temps[valid].mean(axis=1)
    minute_end = timestamps.dt.floor("min") + pd.Timedelta(minutes=1)
    raw_means = pd.DataFrame({"available_at": minute_end, "temperature": means})
    bins = raw_means.groupby("available_at")["temperature"].agg(["mean", "count", "size"])
    good = bins["size"].ge(8) & bins["count"].eq(bins["size"])
    return (bins.loc[good, ["mean", "size"]]
            .rename(columns={"mean": "temperature", "size": "sample_count"})
            .reset_index().assign(rack_id=rack))


def read_dataset(project):
    with tempfile.TemporaryDirectory(prefix=".inputs-", dir=Path(__file__).resolve().parent) as temporary:
        sources, shared = extract_inputs(project, Path(temporary))
        bins = []
        for rack, path in sorted(sources.items()):
            readings = pd.read_csv(path, usecols=[*TEMPERATURES, "rack_id", "timestamp", "time_status"])
            if not readings["rack_id"].eq(rack).all():
                raise ValueError(f"Unexpected rack ID in {path.name}")
            bins.append(minute_target_bins(readings, rack))
        exports = {
            split: {kind: pd.read_csv(shared / f"{split}_{kind}.csv", parse_dates=["available_at"])
                    for kind in REPRESENTATIONS}
            for split in SPLITS
        }
        summary = json.loads((shared / "experiment_summary.json").read_text(encoding="utf-8"))
        loadings = pd.read_csv(shared / "pca_components.csv", index_col="component")
    return pd.concat(bins, ignore_index=True), exports, summary, loadings


def check_exports(exports, summary, loadings):
    boundaries = (pd.Timestamp(summary["boundary1"]), pd.Timestamp(summary["boundary2"]))
    if boundaries != BOUNDARIES or summary["features"] != FEATURES or summary["n_components"] != len(PCS):
        raise ValueError("Shared split or feature definitions differ from the inspected handoff")
    if list(loadings.index) != PCS or list(loadings) != FEATURES:
        raise ValueError("Unexpected PCA loading matrix")
    training = exports["train"]["standardized"][FEATURES]
    center = training.mean()
    pc_variance = exports["train"]["pca"][PCS].var() / training.var().sum()
    if (not np.allclose(pc_variance, summary["train_explained_variance"])
            or round(100 * pc_variance.sum(), 2) != 97.23):
        raise ValueError("Training PC variances differ from the shared handoff")
    lower_bounds = (None, boundaries[0] + EMBARGO, boundaries[1] + EMBARGO)
    upper_bounds = (*boundaries, None)
    for split, lower, upper in zip(SPLITS, lower_bounds, upper_bounds):
        versions = exports[split]
        original = versions["original"]
        times = original["available_at"]
        if (original.duplicated(KEYS).any() or not times.is_monotonic_increasing
                or not times.eq(times.dt.floor("min")).all()
                or set(original["rack_id"]) != set(range(8))):
            raise ValueError(f"Invalid forecast origin or rack keys in {split}")
        if (lower is not None and times.min() < lower) or (upper is not None and times.max() >= upper):
            raise ValueError(f"Shared split embargo or bounds violated in {split}")
        for kind, columns in REPRESENTATIONS.items():
            table = versions[kind]
            if (list(table) != META + columns or not table[META].equals(original[META])
                    or not np.isfinite(table[columns].to_numpy()).all()):
                raise ValueError(f"Schema, alignment or finite value check failed for {split} {kind}")
        projected = (versions["standardized"][FEATURES] - center) @ loadings.T
        if not np.allclose(projected, versions["pca"][PCS], rtol=0, atol=1e-9):
            raise ValueError(f"Shared PC values and standardized predictors disagree for {split}")


def align_split(original, bins, cutoff, horizon_minutes=5):
    """Join exact future timestamps, retaining row indices for all representations."""
    origins = original[KEYS + ["T_mean"]].reset_index(drop=True)
    origins["target_at"] = origins["available_at"] + pd.Timedelta(minutes=horizon_minutes)
    crossing = origins["target_at"].ge(cutoff) if cutoff is not None else pd.Series(False, index=origins.index)
    lookup = bins.set_index(KEYS, verify_integrity=True)["temperature"]
    future_keys = pd.MultiIndex.from_frame(origins[["rack_id", "target_at"]])
    origins["actual_c"] = lookup.reindex(future_keys).to_numpy()
    unavailable = ~np.isfinite(origins["actual_c"]) & ~crossing
    matched = origins.loc[~(crossing | unavailable)].rename(columns={"T_mean": "persistence"})
    export_keys = pd.MultiIndex.from_frame(original[KEYS])
    audit = {
        "input_rows": len(original),
        "boundary_exclusions": int(crossing.sum()),
        "unavailable_labels": int(unavailable.sum()),
        "usable_rows": len(matched),
        "first_origin": str(matched["available_at"].min()),
        "last_origin": str(matched["available_at"].max()),
        "last_target": str(matched["target_at"].max()),
        "valid_labels_without_exported_feature_row": int((~future_keys.isin(export_keys))[matched.index].sum()),
        "rows_by_rack": matched["rack_id"].value_counts().sort_index().to_dict(),
    }
    return matched, audit


def prepare(project, horizon_minutes=5):
    if horizon_minutes not in EXPECTED:
        raise ValueError("Choose a forecast horizon of 5 or 10 minutes")
    bins, exports, summary, loadings = read_dataset(project)
    check_exports(exports, summary, loadings)
    source_lookup = bins.set_index(KEYS, verify_integrity=True)
    data, audit = {}, {}
    for split, cutoff in zip(SPLITS, (*BOUNDARIES, None)):
        versions = exports[split]
        original = versions["original"]
        current = source_lookup.reindex(pd.MultiIndex.from_frame(original[KEYS]))
        if (not np.allclose(current["temperature"], original["T_mean"], rtol=0, atol=1e-9)
                or not np.array_equal(current["sample_count"], original["sample_count"])):
            raise ValueError(f"Source temperature bins differ from shared {split} observations")
        matched, audit[split] = align_split(original, bins, cutoff, horizon_minutes)
        data[split] = {
            "rows": matched,
            **{kind: versions[kind].loc[matched.index, columns].to_numpy()
               for kind, columns in REPRESENTATIONS.items()},
        }
    if {split: counts["usable_rows"] for split, counts in audit.items()} != EXPECTED[horizon_minutes]:
        raise ValueError(f"Unexpected supervised split counts. Check the input archives.\n{json.dumps(audit, indent=2)}")
    if audit["train"]["valid_labels_without_exported_feature_row"] != EXPECTED_RECOVERED_TRAIN[horizon_minutes]:
        raise ValueError(f"Unexpected recovered training labels: {audit['train']}")
    return data, {
        "horizon_minutes": horizon_minutes,
        "predictors": {"standardized": FEATURES, "pca": PCS},
        "cutoffs": [str(boundary) for boundary in BOUNDARIES],
        "pca_training_variance_pct": 100 * sum(summary["train_explained_variance"]),
        "splits": audit,
    }


def score(actual, forecast, baseline):
    """Compute pooled metrics using the same rows for the model and persistence."""
    actual, forecast, baseline = (np.asarray(series, dtype=float) for series in (actual, forecast, baseline))
    if (actual.ndim != 1 or actual.size == 0 or actual.shape != forecast.shape or actual.shape != baseline.shape
            or not np.isfinite([actual, forecast, baseline]).all()):
        raise ValueError("Metrics require nonempty, aligned, finite one-dimensional series")
    squared_error = np.square(actual - forecast).sum()
    total_variation = np.square(actual - actual.mean()).sum()
    rmse = float(np.sqrt(squared_error / actual.size))
    baseline_rmse = float(np.sqrt(np.mean(np.square(actual - baseline))))
    delta = baseline_rmse - rmse
    return {
        "rmse_c": rmse,
        "r2": float(1 - squared_error / total_variation) if np.ptp(actual) else None,
        "rmse_gain_c": delta,
        "rmse_improvement_pct": 100 * delta / baseline_rmse if baseline_rmse else None,
    }


def fit_models(data, boosting):
    train, validation = data["train"], data["validation"]
    actual_train, actual_val = train["rows"]["actual_c"], validation["rows"]["actual_c"]
    models, tuning = {}, []
    for kind in ("standardized", "pca"):
        models[f"ols_{kind}"] = (kind, LinearRegression().fit(train[kind], actual_train))
    for kind in ("standardized", "pca"):
        candidates = []
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha, solver="svd").fit(train[kind], actual_train)
            error = np.sqrt(np.mean(np.square(actual_val - model.predict(validation[kind]))))
            candidates.append((float(error), alpha, model))
        _, selected_alpha, selected = min(candidates, key=lambda item: (item[0], item[1]))
        models[f"ridge_{kind}"] = (kind, selected)
        tuning.extend({"representation": kind, "alpha": alpha, "validation_rmse_c": error,
                       "selected": alpha == selected_alpha} for error, alpha, _ in candidates)
    if boosting:
        model = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=42)
        models["gradient_boosting"] = ("original", model.fit(train["original"], actual_train))
    return models, pd.DataFrame(tuning)


def evaluate(data, models):
    predictions, metrics = [], []
    for split in ("validation", "test"):
        part = data[split]
        rows = part["rows"].assign(split=split)
        for name, (kind, model) in models.items():
            rows[name] = model.predict(part[kind])
        for name in ("persistence", *models):
            metrics.append({"split": split, "model": name, "n": len(rows),
                            **score(rows["actual_c"], rows[name], rows["persistence"])})
        predictions.append(rows)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(metrics)


def rack_scores(test, model_names):
    return pd.DataFrame([
        {"rack_id": rack, "model": name, "n": len(rows),
         **score(rows["actual_c"], rows[name], rows["persistence"])}
        for rack, rows in test.groupby("rack_id") for name in model_names
    ])


class TemperatureChangeModel:
    """Forecast absolute temperature by adding a learned change to the origin mean."""

    def __init__(self):
        self.estimator = HistGradientBoostingRegressor(
            max_iter=80, learning_rate=0.05, max_depth=2, max_leaf_nodes=4,
            min_samples_leaf=120, l2_regularization=5, early_stopping=False, random_state=42,
        )

    def fit(self, features, actual):
        current = features[:, FEATURES.index("T_mean")]
        self.estimator.fit(features, np.asarray(actual) - current)
        return self

    def predict(self, features):
        return features[:, FEATURES.index("T_mean")] + self.estimator.predict(features)


def walk_forward_masks(rows):
    # Fit on an expanding prefix. Each evaluation block contains complete rack-time groups.
    quarters = np.array_split(rows["available_at"].drop_duplicates().to_numpy(), 4)
    for times in quarters[2:]:
        first_origin = pd.Timestamp(times[0])
        yield rows["target_at"].lt(first_origin - EMBARGO), rows["available_at"].isin(times)


def block_comparison(rows, candidate, reference):
    actual = rows["actual_c"].to_numpy()
    return {
        "first_origin": str(rows["available_at"].min()),
        "last_origin": str(rows["available_at"].max()),
        "n": len(rows),
        "candidate_rmse_c": float(np.sqrt(np.mean(np.square(actual - candidate)))),
        "reference_rmse_c": float(np.sqrt(np.mean(np.square(actual - reference)))),
    }


def wins_validation(blocks):
    def pooled_gain(group):
        # Pooled comparison weights squared errors by the number of forecasts in each block.
        return np.sum(group.n * (group.reference_rmse_c ** 2 - group.candidate_rmse_c ** 2)) > 0

    walk = blocks.loc[blocks.stage.eq("train_walk_forward")]
    val = blocks.loc[blocks.stage.eq("validation")]
    wins = (val.candidate_rmse_c < val.reference_rmse_c).sum()
    return bool(pooled_gain(walk) and pooled_gain(val) and wins >= 2)


def validate_change_model(train, validation, incumbent_name, incumbent):
    rows, x = train["rows"], train["original"]
    checks = []
    for index, (fit, hold) in enumerate(walk_forward_masks(rows), start=1):
        model = TemperatureChangeModel().fit(x[fit], rows.loc[fit, "actual_c"])
        held = rows.loc[hold]
        checks.append({
            "stage": "train_walk_forward", "block": index, "reference": "persistence",
            "fit_n": int(fit.sum()), "last_fit_target": str(rows.loc[fit, "target_at"].max()),
            **block_comparison(held, model.predict(x[hold]), held["persistence"].to_numpy()),
        })
    model = TemperatureChangeModel().fit(x, rows["actual_c"])
    held = validation["rows"]
    candidate = model.predict(validation["original"])
    kind, fitted = incumbent
    reference = fitted.predict(validation[kind])
    for index, times in enumerate(np.array_split(held["available_at"].unique(), 3), start=1):
        mask = held["available_at"].isin(times)
        checks.append({
            "stage": "validation", "block": index, "reference": incumbent_name,
            "fit_n": len(rows), "last_fit_target": str(rows["target_at"].max()),
            **block_comparison(held.loc[mask], candidate[mask], reference[mask]),
        })
    blocks = pd.DataFrame(checks)
    selected = "boosted_change" if wins_validation(blocks) else incumbent_name
    return model, blocks, selected


def check_improvement(data, incumbent_name, incumbent, output, horizon_minutes):
    with threadpool_limits(limits=1):
        candidate, blocks, selected = validate_change_model(
            data["train"], data["validation"], incumbent_name, incumbent
        )
        models = {incumbent_name: incumbent, "boosted_change": ("original", candidate)}
        predictions, metrics = evaluate(data, models)
    metrics["selected"] = metrics["model"].eq(selected)
    test = predictions.loc[predictions["split"].eq("test")]
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "blocks": blocks, "metrics": metrics, "predictions": predictions,
        "test_by_rack": rack_scores(test, ("persistence", *models)),
    }.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g")
    print(f"{horizon_minutes}-minute selection after chronological checks: {selected}")


def make_figures(test, per_rack, selected, output, horizon_minutes=5):
    display_model = NAMES[selected]
    color = "#176A61"
    baseline_color = "#A74E20"
    interval = test.loc[test["rack_id"].eq(0)].sort_values("target_at").iloc[:180]
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    ax.plot(interval["target_at"], interval["actual_c"], color="#152B43", label="Observed", linewidth=2)
    ax.plot(interval["target_at"], interval["persistence"], color=baseline_color, label="Persistence", linestyle=":", linewidth=1.8)
    ax.plot(interval["target_at"], interval[selected], color=color, label=display_model, linestyle="--", linewidth=1.6)
    horizon_label = {5: "Five-minute", 10: "Ten-minute"}[horizon_minutes]
    ax.set(title=f"{horizon_label} forecasts for rack 0 · first three test hours", xlabel="Target time (23 January 2025)", ylabel="Mean temperature (°C)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend(frameon=False, ncols=3)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "test_trace.png", dpi=170)
    plt.close(fig)

    fig, (ax, by_rack) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    residual = test["actual_c"] - test[selected]
    ax.scatter(test[selected], residual, s=8, alpha=0.23, color=color, linewidths=0)
    ax.axhline(0, color="#152B43", linestyle="--", linewidth=1)
    ax.set(title=f"{display_model} test residuals", xlabel="Predicted temperature (°C)", ylabel="Observed − predicted (°C)")
    rack_table = per_rack.pivot(index="rack_id", columns="model", values="rmse_c")
    by_rack.bar(rack_table.index - .18, rack_table["persistence"], width=.36, color=baseline_color, label="Persistence")
    by_rack.bar(rack_table.index + .18, rack_table[selected], width=.36, color=color, label=display_model)
    by_rack.set(title="Held-out error by rack", xlabel="Rack ID", ylabel="RMSE (°C)", xticks=rack_table.index, ylim=(0, rack_table.to_numpy().max() * 1.20))
    by_rack.legend(frameon=False)
    for axis in (ax, by_rack):
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.savefig(output / "test_residuals.png", dpi=170)
    plt.close(fig)


def run(project, output, boosting=False, horizon_minutes=5, improvement=False):
    data, audit = prepare(project, horizon_minutes)
    print(json.dumps(audit, indent=2), flush=True)
    models, tuning = fit_models(data, boosting)
    validation = data["validation"]
    actual = validation["rows"]["actual_c"]
    chosen = min(models, key=lambda name: np.mean(np.square(
        actual - models[name][1].predict(validation[models[name][0]]))))
    audit["diagnostic_model_selected_on_validation"] = chosen
    if improvement:
        check_improvement(data, chosen, models[chosen], output / "improvement", horizon_minutes)
    predictions, metrics = evaluate(data, models)
    test = predictions.loc[predictions["split"].eq("test")]
    per_rack = rack_scores(test, ("persistence", *models))
    output.mkdir(parents=True, exist_ok=True)
    (output / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    for name, table in {"metrics": metrics, "predictions": predictions, "ridge_validation": tuning,
                        "test_by_rack": per_rack}.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g")
    make_figures(test, per_rack, chosen, output, horizon_minutes)
    print(metrics.loc[metrics["split"].eq("test")].to_string(index=False, float_format="%.6f".__mod__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT, help="Folder containing both source archives")
    parser.add_argument("--horizon-minutes", type=int, choices=tuple(EXPECTED), default=5)
    parser.add_argument("--output", type=Path, help="Override the results folder for this horizon")
    parser.add_argument("--boosting", action="store_true", help="Include the optional fixed Gradient Boosting model")
    parser.add_argument("--check-improvement", action="store_true",
                        help="Validate a shallow temperature-change model against the existing forecast")
    args = parser.parse_args()
    default_results = Path(__file__).resolve().parent / "results"
    if args.horizon_minutes == 10:
        default_results = default_results / "10min"
    output = args.output or default_results
    run(args.project.resolve(), output.resolve(), boosting=args.boosting,
        horizon_minutes=args.horizon_minutes, improvement=args.check_improvement)


if __name__ == "__main__":
    main()
