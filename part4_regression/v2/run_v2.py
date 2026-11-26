"""Reproduce the battery-118 classification comparison from the two handoff archives."""
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ["battery_id", "rack_id", "available_at"]
THERMAL = ["T_mean", "T_min", "T_max", "T_std", "T_spread", "T_mean_lag1", "T_mean_lag5",
           "T_mean_past5_mean", "T_mean_past5_std", "T_mean_rate"]
B = THERMAL + ["soc"]
C = B + ["current_A", "current_rms_5min"]
SPLITS = ("train", "validation", "test")


def load_inputs():
    with tempfile.TemporaryDirectory(prefix="battery118-") as tmp:
        directory = Path(tmp)
        base = "data_118_multiday/"
        members = [base + s + "_supervised.csv" for s in SPLITS] + [base + "summary.json"]
        for archive, files in [("person5.7z", members),
                               ("person4.7z", ["labels_118_20a_seconds/system_minute_labels.csv"])]:
            subprocess.run(["tar", "-xf", str(ROOT / archive), "-C", tmp, *files], timeout=30, check=True)
        summary = json.loads((directory / base / "summary.json").read_text(encoding="utf-8"))
        data = {s: pd.read_csv(directory / base / f"{s}_supervised.csv", dtype={"battery_id": str},
                               parse_dates=["available_at"], float_precision="round_trip") for s in SPLITS}
        load = pd.read_csv(directory / "labels_118_20a_seconds/system_minute_labels.csv",
                           usecols=["battery_id", "available_at", "load_state"],
                           dtype={"battery_id": str}, parse_dates=["available_at"])
    for s, frame in data.items():
        record = summary["splits"][s]
        assert len(frame) == record["rows"] and frame.high_rise.sum() == record["positive"]
        assert frame[KEY].notna().all().all() and not frame.duplicated(KEY).any()
        assert set(frame.source_day) == set(record["dates"]) and frame.split.eq(s).all()
        assert frame.available_at.is_monotonic_increasing and frame.high_rise.isin([0, 1]).all()
        assert np.isfinite(frame[C + ["delta_T_30min"]]).all().all()
        assert frame.high_rise.eq(frame.delta_T_30min.gt(summary["threshold"])).all()
    assert data["train"].delta_T_30min.quantile(.75) == summary["threshold"]
    for left, right in zip(SPLITS, SPLITS[1:]):
        assert data[left].available_at.max() + pd.Timedelta(minutes=30) < data[right].available_at.min()
    return data, summary, load


def evaluate(y, pred):
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(precision=p, recall=r, f1=f1, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def trees():
    return ExtraTreesClassifier(n_estimators=64, max_depth=14, min_samples_leaf=20,
                                max_features="sqrt", class_weight="balanced", n_jobs=2, random_state=42)


def describe_low_load(train, load):
    # Retrospective diagnostic: require a low system minute at every time from t to t+30.
    # These future load states are never passed into a model.
    state = load.set_index("available_at", verify_integrity=True).load_state.sort_index()
    grid = state.reindex(pd.date_range(state.index.min(), state.index.max(), freq="min"))
    all_low = grid.eq("low").rolling(31, min_periods=31).sum().shift(-30).eq(31)
    observed = train.loc[train.available_at.map(all_low).eq(True)]
    return {"rows": len(observed), "positives": int(observed.high_rise.sum()),
            "fraction_positive": float(observed.high_rise.mean()),
            "median_rise": float(observed.delta_T_30min.median()),
            "q75_rise": float(observed.delta_T_30min.quantile(.75))}


def main():
    data, summary, load = load_inputs()
    train, val, test = (data[s] for s in SPLITS)
    dates = sorted(train.source_day.unique())
    pilot_days = [dates[0], dates[(len(dates)-1)//2], dates[-1]]
    pilot = train.loc[train.source_day.isin(pilot_days)]
    assert set(pilot.rack_id) == set(range(8)) and set(pilot.high_rise) == {0, 1}
    assert train.high_rise.mode().iat[0] == pilot.high_rise.mode().iat[0]
    def svc():
        return SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", cache_size=384)
    candidates = [
        ("A", pilot, B[:1], DummyClassifier(strategy="most_frequent")),
        ("B", pilot, B, make_pipeline(StandardScaler(), svc())),
        ("C", pilot, C, make_pipeline(StandardScaler(), svc())),
        ("D", pilot, C, make_pipeline(StandardScaler(), PCA(n_components=.95, svd_solver="full"), svc())),
        ("ET-pilot", pilot, C, trees()), ("ET-full", train, C, trees()),
    ]
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    (output/"training_low_load.json").write_text(json.dumps(describe_low_load(train, load), indent=2),
                                                 encoding="utf8")
    audit = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
             "sklearn": sklearn.__version__, "threshold": summary["threshold"], "pilot_days": pilot_days,
             "pilot_positives": int(pilot.high_rise.sum()), "features_B": B, "features_C": C,
             "sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                        for name in ["person4.7z", "person5.7z"]},
             "splits": {s: {"rows": len(f), "positives": int(f.high_rise.sum()),
                            "first_origin": str(f.available_at.min()), "last_origin": str(f.available_at.max())}
                        for s, f in data.items()}}
    results = []
    val_predictions = val[KEY+["high_rise"]].copy()
    best_key, winner = None, None
    with threadpool_limits(limits=1):
        for name, cohort, cols, model in candidates:
            print(f"Fitting {name} on {len(cohort):,} rows", flush=True)
            x = cohort[cols].to_numpy()
            xv = val[cols].to_numpy()
            start = perf_counter()
            model.fit(x, cohort.high_rise)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            pred = model.predict(xv)
            predict_seconds = perf_counter() - start
            metrics = evaluate(val.high_rise, pred)
            val_predictions[name] = pred
            results.append(dict(experiment=name, train_n=len(x), score_n=len(val),
                                fit_s=fit_seconds, predict_s=predict_seconds, **metrics))
            if name == "D":
                pca = model.named_steps["pca"]
                audit.update(pilot_D_components=int(pca.n_components_),
                             pilot_D_retained=float(pca.explained_variance_ratio_.sum()))
            key = (metrics["f1"], metrics["precision"])
            if best_key is None or key > best_key:
                best_key, winner = key, (name, cols, model)
            print(name, metrics, flush=True)
        name, cols, fitted = winner
        audit.update(winner=name, selection="Highest validation positive F1, then precision, then listed order")
        pd.DataFrame(results).to_csv(output/"validation_scores.csv", index=False)
        (output/"selection.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
        # All settings are frozen above. Only the winning, already-fitted model sees test inputs here.
        xt = test[cols].to_numpy()
        start = perf_counter()
        pred = fitted.predict(xt)
        test_seconds = perf_counter()-start
    val_predictions.to_csv(output/"validation_predictions.csv.gz",index=False)
    test_metrics = dict(experiment=name, score_n=len(test), predict_s=test_seconds,
                        **evaluate(test.high_rise, pred))
    pd.DataFrame([test_metrics]).to_csv(output/"test_scores.csv",index=False)
    predictions = test[KEY + ["source_day", "scenario", "delta_T_30min", "high_rise"]].assign(predicted=pred)
    predictions = predictions.merge(load, on=["battery_id","available_at"], how="left", validate="many_to_one")
    assert predictions.load_state.notna().all() and len(predictions)==len(test)
    predictions.to_csv(output/"test_predictions.csv.gz", index=False)
    breakdown = []
    for field in ("load_state","rack_id","source_day"):
        for value, group in predictions.groupby(field):
            breakdown.append(dict(field=field, value=value, n=len(group), positives=int(group.high_rise.sum()),
                                  **evaluate(group.high_rise,group.predicted)))
    pd.DataFrame(breakdown).to_csv(output/"test_breakdown.csv",index=False)
    print("Frozen test", test_metrics, flush=True)


if __name__ == "__main__":
    main()
