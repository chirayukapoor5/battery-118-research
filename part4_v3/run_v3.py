"""Run development, freeze a recipe, and score one historical benchmark."""

import argparse
import hashlib
import json
import platform
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from thermal_data import (BASE, HERE, HORIZONS, KEY, MINUTE, TARGET, WINDOWS, extract,
                          forward_folds, legacy_hashes, load_features, predictors, read_load,
                          read_split, trajectories)
from thermal_models import binary_metrics, fit_model, linear, load_columns, recipes


def json_dump(file, obj):
    file.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def regression(frame, path, observed):
    if path is None:
        return []
    times = HORIZONS if path.shape[1] == len(HORIZONS) else (30,)
    rows = []
    for j, minute in enumerate(times):
        actual = observed[frame.index, minute]
        ok = np.isfinite(actual)
        delta = path[ok, j] - actual[ok]
        rows.append(dict(horizon=minute, n=int(ok.sum()), mae=np.mean(abs(delta)),
                         rmse=np.sqrt(np.mean(delta ** 2)), bias=np.mean(delta)))
    return rows


def evaluate(fitted, frame):
    score, flag, path, probability = fitted.predict(frame)
    result = binary_metrics(frame.high_rise, flag, score, probability)
    low = frame.load_state.eq("low").to_numpy() & frame.high_rise.eq(1).to_numpy()
    result["low_load_recall"] = np.mean(flag[low]) if low.any() else np.nan
    return result, (score, flag, path, probability)


def ablation_coverage(data):
    return pd.DataFrame([{"split": split, "window": window, "rows": len(frame),
                          "complete_load_history": int(frame[load_columns(window)[0]].notna().sum())}
                         for split, frame in data.items() for window in WINDOWS])


def alternative_targets(path, variability):
    peak = path.max(axis=1)
    return {
        "last ten minutes above original cutoff": path[:, -10:].min(axis=1),
        "mean cumulative deviation": path[:, 1:].mean(axis=1),
        "maximum rise": peak,
        "endpoint above variability proxy": path[:, -1],
        "endpoint severity 0.1": path[:, -1],
        "endpoint severity 0.5": path[:, -1],
        "endpoint severity 1.0": path[:, -1],
    }, [None, None, None, variability, .1, .5, 1.]


def supplementary(fit, held, paths, threshold, fold):
    fit_paths, held_paths = paths[fit.index], paths[held.index]
    f_ok, h_ok = np.isfinite(fit_paths).all(axis=1), np.isfinite(held_paths).all(axis=1)
    fit, held = fit.iloc[f_ok], held.iloc[h_ok]
    fpath, hpath = fit_paths[f_ok], held_paths[h_ok]
    low = fit.load_state.eq("low").to_numpy()
    variability = np.quantile(abs(fpath[low, 1]), .95)
    fy, limits = alternative_targets(fpath, variability)
    hy, _ = alternative_targets(hpath, variability)
    rows = []
    for (name, f_target), limit in zip(fy.items(), limits):
        limit = threshold if limit is None else limit
        y = f_target > limit
        if np.unique(y).size != 2:
            continue
        model = linear().fit(fit[BASE], y)
        for split, cohort, labels in (("fit", fit, y), ("held", held, hy[name] > limit)):
            probability = model.predict_proba(cohort[BASE])[:, 1]
            rows.append(dict(fold=fold, target=name, split=split, limit=limit,
                             **binary_metrics(labels, probability > .5, probability, probability)))
    return rows


def retrospective(data, paths, threshold, load):
    summaries, curves = [], []
    state = load.set_index(["battery_id", "available_at"]).load_state
    for split, frame in data.items():
        path = paths[frame.index]
        eligible = np.isfinite(path).all(axis=1)
        frame, path = frame.iloc[eligible], path[eligible]
        keys = frame[["battery_id", "available_at"]].copy()
        active = np.zeros(path.shape, dtype=bool)
        known = np.ones(len(frame), dtype=bool)
        for minute in range(31):
            keys["available_at"] = frame.available_at + minute * MINUTE
            states = state.reindex(pd.MultiIndex.from_frame(keys))
            known &= states.notna().to_numpy()
            active[:, minute] = states.eq("non_low").to_numpy()
        for rack, group in frame.groupby("rack_id"):
            mask = frame.rack_id.eq(rack).to_numpy()
            for category, condition in (
                ("all", mask), ("all low", mask & known & ~active.any(axis=1)),
                ("active during window", mask & known & active.any(axis=1)),
            ):
                track = path[condition]
                if not len(track):
                    continue
                exceeds = track > threshold
                onset = np.where(exceeds.any(axis=1), exceeds.argmax(axis=1), 31)
                first_load = np.where(active[condition].any(axis=1), active[condition].argmax(axis=1), 31)
                summaries.append(dict(split=split, rack=rack, category=category, n=len(track),
                                      ever_rise=np.mean(onset <= 30), endpoint_rise=np.mean(exceeds[:, -1]),
                                      rise_then_recede=np.mean((onset <= 30) & ~exceeds[:, -1]),
                                      sustained_last10=np.mean(exceeds[:, -10:].all(axis=1)),
                                      median_onset=np.median(onset[onset <= 30]) if (onset <= 30).any() else np.nan,
                                      load_preceded_crossing=np.mean(first_load < onset),
                                      large_one_minute_jump=np.mean(np.diff(track, axis=1).max(axis=1) > .1),
                                      flat_last5=np.mean(np.ptp(track[:, -5:], axis=1) <= threshold)))
                for minute, (p10, med, p90) in enumerate(np.quantile(track, [.1, .5, .9], axis=0).T):
                    curves.append(dict(split=split, rack=rack, category=category, minute=minute,
                                       p10=p10, median=med, p90=p90))
    return pd.DataFrame(summaries), pd.DataFrame(curves)


def by_group(frame, outputs, output, split):
    score, flag, _, probability = outputs
    rows = []
    for field in ("rack_id", "source_day", "load_state", "scenario"):
        for value, positions in frame.groupby(field, dropna=False).indices.items():
            rows.append(dict(field=field, value=value,
                             **binary_metrics(frame.high_rise.iloc[positions], flag[positions],
                                              score[positions], None if probability is None else probability[positions])))
    pd.DataFrame(rows).to_csv(output / f"{split}_breakdown.csv", index=False)
    result = frame[KEY + ["source_day", "scenario", "load_state", TARGET, "high_rise"]].copy()
    result["target_at"] = result.available_at + 30 * MINUTE
    result["score"], result["predicted_high_rise"] = score, flag.astype(int)
    if probability is not None:
        result["probability"] = probability
    if outputs[2] is not None:
        times = HORIZONS if outputs[2].shape[1] == 6 else (30,)
        for i, minute in enumerate(times):
            result[f"predicted_change_{minute}"] = outputs[2][:, i]
    result.to_csv(output / f"{split}_predictions.csv.gz", index=False)


def choose(stats):
    by_name = stats.set_index("model")
    v2 = by_name.loc["V2 Extra Trees"]
    eligible = stats[(stats.held_ap_mean >= v2.held_ap_mean) &
                     (stats.held_f1_min >= v2.held_f1_min - .02)]
    top = eligible.loc[eligible.held_f1_mean.idxmax()]
    near = eligible[eligible.held_f1_mean >= top.held_f1_mean - top.held_f1_std / 2]
    return near.sort_values(["complexity", "held_f1_mean"], ascending=[True, False]).iloc[0].model


def run(output):
    before = legacy_hashes()
    output.mkdir()
    json_dump(output / "preservation_before.json", before)
    with tempfile.TemporaryDirectory(prefix="working_", dir=output) as name, threadpool_limits(limits=1):
        directory = Path(name)
        extract("person5.7z", directory, "data_118_multiday/summary.json")
        settings = json.loads((directory / "data_118_multiday/summary.json").read_text(encoding="utf-8"))
        threshold = settings["threshold"]
        load = load_features(read_load(directory))
        data = {s: predictors(read_split(directory, s, settings), load) for s in ("train", "validation")}
        train, validation = data.values()
        assert train.available_at.max() + 30 * MINUTE < validation.available_at.min()
        assert train[TARGET].quantile(.75) == threshold
        validation.index += len(train)
        paths = np.concatenate([trajectories(frame) for frame in data.values()])
        retrospective_data = retrospective(data, paths, threshold, load)
        retrospective_data[0].to_csv(output / "observed_trajectories.csv", index=False)
        retrospective_data[1].to_csv(output / "observed_quantiles.csv", index=False)
        ablation_coverage(data).to_csv(output / "history_coverage.csv", index=False)
        pd.DataFrame([asdict(r) for r in recipes()]).to_csv(output / "recipes.csv", index=False)
        fold_rows, errors, alternate, gaps = [], [], [], []
        experiments = {r.name: r for r in recipes()}
        for fold, (prefix, held) in enumerate([*forward_folds(train), (train, validation)], 1):
            stage = "forward" if fold <= 4 else "official_validation"
            print(f"{stage} {fold}: {len(prefix):,} prefix, {len(held):,} held", flush=True)
            cache = {}
            alternate.extend(supplementary(prefix, held, paths, threshold, fold))
            for recipe in experiments.values():
                start = perf_counter()
                fitted, fit = fit_model(recipe, prefix, paths, threshold, cache)
                elapsed = perf_counter() - start
                cutoff = fitted.original_threshold if fitted.kind in {"slope", "ridge", "trajectory"} else fitted.cutoff
                measurements = {}
                for split, cohort in (("fit", fit), ("held", held)):
                    start_scorer = perf_counter()
                    results, outputs = evaluate(fitted, cohort)
                    scoring_sec = perf_counter() - start_scorer
                    measurements[split] = results
                    context = dict(model=recipe.name, fold=fold, stage=stage, split=split)
                    fold_rows.append(dict(**context, prefix_n=len(prefix), cutoff=cutoff,
                                          fit_seconds=elapsed, score_seconds=scoring_sec, **results))
                    errors.extend(dict(**context, **row) for row in regression(cohort, outputs[2], paths))
                gaps.append(dict(model=recipe.name, fold=fold, stage=stage, **{
                    metric: measurements["fit"][metric] - measurements["held"][metric]
                    for metric in ("f1", "precision", "recall", "ap")}))
                print(recipe.name, f"{measurements['held']['f1']:.4f}", flush=True)
            pd.DataFrame(fold_rows).to_csv(output / "fold_metrics.csv", index=False)
        pd.DataFrame(errors).to_csv(output / "change_metrics.csv", index=False)
        pd.DataFrame(alternate).to_csv(output / "alternative_targets.csv", index=False)
        pd.DataFrame(gaps).to_csv(output / "performance_gaps.csv", index=False)
        scores = pd.DataFrame(fold_rows)
        scores = scores[scores.stage.eq("forward")]
        stats = scores.pivot_table(index=["model", "fold"], columns="split",
                                   values=["f1", "ap", "precision", "recall", "brier", "pr_auc"])
        stats.columns = [f"{split}_{metric}" for metric, split in stats.columns]
        stats = stats.groupby("model").agg(["mean", "std", "min"])
        stats.columns = ["_".join(column) for column in stats.columns]
        stats = stats.reset_index()
        stats["complexity"] = stats.model.map({r.name: r.complexity for r in recipes()})
        stats.to_csv(output / "fold_summary.csv", index=False)
        challenger = choose(stats)
        winner_metrics, val_pred = evaluate(cache[challenger][0], validation)
        ref_metrics, _ = evaluate(cache["V2 Extra Trees"][0], validation)
        retain = winner_metrics["f1"] <= ref_metrics["f1"] or winner_metrics["ap"] < ref_metrics["ap"]
        selected = "V2 Extra Trees" if retain else challenger
        model = cache[selected][0]
        by_group(validation, evaluate(model, validation)[1], output, "validation")
        joblib.dump(model, output / "frozen_model.joblib", compress=3)
        hashes = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                  for f in ("run_v3.py", "thermal_data.py", "thermal_models.py")}
        json_dump(output / "freeze.json", dict(challenger=challenger, selected=selected,
                  recipe=asdict(experiments[selected]), model_sha256=hashlib.sha256(
                      (output / "frozen_model.joblib").read_bytes()).hexdigest(), code_sha256=hashes,
                  training_rows=len(cache[selected][1]), original_threshold=threshold,
                  decision_cutoff=model.cutoff, confirmation_f1=winner_metrics["f1"],
                  reference_f1=ref_metrics["f1"], confirmation_ap=winner_metrics["ap"],
                  reference_ap=ref_metrics["ap"], input_hashes={a: before[a] for a in ("person4.7z", "person5.7z")},
                  python=platform.python_version(), sklearn=sklearn.__version__, pandas=pd.__version__,
                  numpy=np.__version__, last_fit_origin=str(cache[selected][1].available_at.max())))
        cache[selected][1][KEY].to_csv(output / "frozen_fit_keys.csv.gz", index=False)
        print("Frozen:", selected, flush=True)
        test = predictors(read_split(directory, "test", settings), load)
        assert validation.available_at.max() + 30 * MINUTE < test.available_at.min()
        test_results, outputs = evaluate(model, test)
        json_dump(output / "historical_metrics.json", {k: (None if not np.isfinite(v) else v)
                                                      for k, v in test_results.items()})
        by_group(test, outputs, output, "historical")
        if outputs[2] is not None:
            pd.DataFrame(regression(test, outputs[2], trajectories(test))).to_csv(
                output / "historical_change_metrics.csv", index=False)
    assert legacy_hashes() == before
    json_dump(output / "preservation_after.json", before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results_v3", help="New directory under part4_v3")
    args = parser.parse_args()
    output = (HERE / args.output).resolve()
    if output.parent != HERE or output.exists():
        parser.error("output must be a new directory directly inside part4_v3")
    run(output)


if __name__ == "__main__":
    main()
