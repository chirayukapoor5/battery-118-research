"""Extra fit-size and calibration diagnostics. Never open the historical benchmark."""

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_v3 import evaluate, supplementary
from thermal_data import (BASE, HERE, HORIZONS, KEY, MINUTE, THERMAL, extract, forward_folds, load_features,
                          predictors, read_load, read_split, trajectories)
from thermal_models import binary_metrics, fit_model, load_columns, recipes, tails


def calibration_rows(model, frame):
    raw, path = model.raw(frame)
    if model.calibrator is None:
        return []
    _, _, _, probability = model.predict(frame)
    options = [("calibrated using 0.5", probability > .5, probability)]
    if model.kind in {"ridge", "trajectory"}:
        options.append(("original change cutoff", path[:, -1] > model.original_threshold, probability))
    else:
        options.append(("calibrated using inner F1 cutoff", probability > model.cutoff, probability))
    if model.kind in {"logistic", "pca", "boost", "shallow"}:
        options.append(("native using 0.5", raw > .5, raw))
    return [dict(rule=name, **binary_metrics(frame.high_rise, flag, prob, prob))
            for name, flag, prob in options]


def complete_load_timing(held, paths, load, threshold):
    state = load.set_index(["battery_id", "available_at"]).load_state
    complete = np.isfinite(paths).all(axis=1)
    path = paths[complete]
    frame = held.iloc[complete].reset_index(drop=True)
    keys = frame[["battery_id", "available_at"]].copy()
    active, known = np.zeros(path.shape, dtype=bool), np.ones(len(frame), dtype=bool)
    for minute in range(31):
        keys.available_at = frame.available_at + minute * MINUTE
        label = state.reindex(pd.MultiIndex.from_frame(keys))
        active[:, minute] = label.eq("non_low").to_numpy()
        known &= label.isin(["low", "non_low"]).to_numpy()
    rises = path > threshold
    begun = rises.any(axis=1)
    first = rises.argmax(axis=1)
    minutes = np.arange(31)[None, :]
    prior = (active & (minutes < first[:, None])).any(axis=1)
    results = []
    for rack, index in frame.groupby("rack_id").indices.items():
        i = index[known[index] & begun[index]]
        results.append(dict(rack=rack, observed_crossings=len(i), prior_non_low=int(prior[i].sum()),
                            share=np.mean(prior[i]) if len(i) else np.nan))
    return pd.DataFrame(results)


def run(output, reference):
    output.mkdir()
    with tempfile.TemporaryDirectory(prefix="working_", dir=output) as temp, threadpool_limits(limits=1):
        directory = Path(temp)
        extract("person5.7z", directory, "data_118_multiday/summary.json")
        settings = json.loads((directory / "data_118_multiday/summary.json").read_text(encoding="utf-8"))
        threshold = settings["threshold"]
        load = load_features(read_load(directory))
        train = predictors(read_split(directory, "train", settings), load)
        val = predictors(read_split(directory, "validation", settings), load)
        train_paths = trajectories(train)
        val_paths = trajectories(val)
        complete_load_timing(val, val_paths, load, threshold).to_csv(
            output / "observed_load_before_crossing.csv", index=False)
        prefix, held = list(forward_folds(train))[-1]
        dates = sorted(prefix.source_day.unique())
        curves = []
        alternative_curves = []
        base = pd.read_csv(reference / "fold_metrics.csv")
        base = base[(base.stage == "forward") & (base.fold == 4)].assign(training_days=25)
        fields = ["model", "split", "training_days", "n", "precision", "recall", "f1", "ap"]
        for size in (12, 18):
            smaller = prefix[prefix.source_day.isin(dates[-size:])]
            alternative_curves.extend(dict(row, training_days=size) for row in
                                      supplementary(smaller, held, train_paths, threshold, 4))
            cache = {}
            for recipe in recipes():
                fitted, fit = fit_model(recipe, smaller, train_paths, threshold, cache)
                for split, cohort in (("fit", fit), ("held", held)):
                    result, _ = evaluate(fitted, cohort)
                    curves.append(dict(model=recipe.name, split=split, training_days=size, **result))
                print("Learning curve", size, recipe.name, flush=True)
            pd.concat([pd.DataFrame(curves)[fields], base[fields]]).to_csv(
                output / "learning_curves.csv", index=False)
        alt_base = pd.read_csv(reference / "alternative_targets.csv")
        pd.concat([pd.DataFrame(alternative_curves), alt_base[alt_base.fold.eq(4)].assign(
            training_days=25)]).to_csv(output / "alternative_learning_curves.csv", index=False)
        cache, comparisons = {}, []
        for recipe in recipes():
            fitted, _ = fit_model(recipe, train, train_paths, threshold, cache)
            comparisons.extend(dict(model=recipe.name, **r) for r in calibration_rows(fitted, val))
            if recipe.kind == "trajectory":
                _, predicted = fitted.raw(val)
                export = val[KEY].copy()
                rows = []
                for j, minute in enumerate(HORIZONS):
                    actual = val_paths[:, minute]
                    export[f"observed_{minute}"], export[f"predicted_{minute}"] = actual, predicted[:, j]
                    match = np.isfinite(actual)
                    rows.append(dict(minute=minute, n=int(match.sum()), predicted_mean=predicted[match, j].mean(),
                                     observed_mean=actual[match].mean()))
                export.to_csv(output / "validation_trajectory_predictions.csv.gz", index=False)
                pd.DataFrame(rows).to_csv(output / "validation_predicted_trajectory_means.csv", index=False)
        pd.DataFrame(comparisons).to_csv(output / "calibration_comparison.csv", index=False)
        diagnostics = []
        boost = next(recipe for recipe in recipes() if recipe.kind == "boost")
        for fold, (fit, check) in enumerate([*forward_folds(train), (train, val)], 1):
            for label, extra in [("base thermal", ()), ("plus 5 min system", load_columns(5))]:
                recipe = replace(boost, name=label, columns=tuple(BASE + THERMAL) + extra)
                fitted, model_rows = fit_model(recipe, fit, train_paths, threshold, {})
                for side, frame in (("fit", model_rows), ("held", check)):
                    diagnostics.append(dict(fold=fold, model=label, split=side, **evaluate(fitted, frame)[0]))
        pd.DataFrame(diagnostics).to_csv(output / "boost_feature_ablation.csv", index=False)
        _, calibration, decision = tails(train)
        for label, frame in (("calibration", calibration), ("decision", decision)):
            frame[KEY].to_csv(output / f"development_{label}_keys.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="results_v3")
    parser.add_argument("--output", default="diagnostics_v3")
    args = parser.parse_args()
    paths = [(HERE / s).resolve() for s in (args.output, args.reference)]
    if any(p.parent != HERE for p in paths):
        parser.error("paths must be direct children of part4_v3")
    run(*paths)
