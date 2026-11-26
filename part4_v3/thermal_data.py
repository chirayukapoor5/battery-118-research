"""Read-only archive loading, causal load histories and retrospective rack targets."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KEY = ["battery_id", "rack_id", "available_at"]
BASE = ["T_mean", "T_min", "T_max", "T_std", "T_spread", "T_mean_lag1",
        "T_mean_lag5", "T_mean_past5_mean", "T_mean_past5_std", "T_mean_rate",
        "soc", "current_A", "current_rms_5min"]
WINDOWS = (5, 10, 15, 30, 45, 60, 120)
HORIZONS = (5, 10, 15, 20, 25, 30)
MINUTE = pd.Timedelta(minutes=1)
TARGET = "delta_T_30min"


def legacy_hashes():
    manifest = json.loads((HERE / "audit/preservation_before.json").read_text())
    actual = {}
    for name, expected in manifest.items():
        with (ROOT / name).open("rb") as stream:
            actual[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual[name] != expected:
            raise ValueError(f"Legacy input changed: {name}")
    return actual


def extract(archive, directory, *names):
    subprocess.run(["tar", "-xf", str(ROOT / archive), "-C", str(directory), *names],
                   timeout=30, check=True)


def read_split(directory, split, settings):
    filename = f"data_118_multiday/{split}_supervised.csv"
    extract("person5.7z", directory, filename)
    frame = pd.read_csv(directory / filename, parse_dates=["available_at"],
                        dtype={"battery_id": str}, float_precision="round_trip")
    expected = settings["splits"][split]
    assert frame[KEY].notna().all().all() and not frame.duplicated(KEY).any()
    assert frame.available_at.is_monotonic_increasing and frame.split.eq(split).all()
    assert len(frame) == expected["rows"] and frame.high_rise.sum() == expected["positive"]
    assert set(frame.source_day) == set(expected["dates"])
    assert np.isfinite(frame[BASE + [TARGET]]).all().all()
    assert frame.high_rise.eq(frame[TARGET].gt(settings["threshold"])).all()
    return frame


def read_load(directory):
    filename = "labels_118_20a_seconds/system_minute_labels.csv"
    extract("person4.7z", directory, filename)
    columns = ["battery_id", "minute_start", "available_at", "load_state", "valid_count",
               "mean_current", "mean_abs_current", "positive_count", "negative_count"]
    return pd.read_csv(directory / filename, usecols=columns, dtype={"battery_id": str},
                       parse_dates=["available_at", "minute_start"])


def load_features(minutes):
    """Each trailing window ends at t, resets at gaps and recording-day boundaries."""
    minutes = minutes.sort_values(["battery_id", "available_at"]).copy()
    assert not minutes.duplicated(["battery_id", "available_at"]).any()
    assert (minutes.available_at - minutes.minute_start).eq(MINUTE).all()
    valid = minutes.valid_count.gt(0) & minutes.load_state.isin(["low", "non_low"])
    valid &= minutes.positive_count.ge(0) & minutes.negative_count.ge(0)
    valid &= (minutes.positive_count + minutes.negative_count).le(minutes.valid_count)
    valid &= minutes.mean_abs_current.ge(0)
    valid &= np.isfinite(minutes[["mean_current", "mean_abs_current"]]).all(axis=1)
    day = minutes.minute_start.dt.normalize()
    segment = (minutes.battery_id.ne(minutes.battery_id.shift()) |
               day.ne(day.shift()) | minutes.available_at.diff().ne(MINUTE)).cumsum()
    signal = pd.DataFrame({
        "abs": minutes.mean_abs_current, "signed": minutes.mean_current,
        "positive": minutes.positive_count / minutes.valid_count,
        "negative": minutes.negative_count / minutes.valid_count,
        "low": minutes.load_state.eq("low").astype(float),
    }).where(valid, np.nan)
    result = minutes[["battery_id", "available_at", "load_state"]].copy()
    for window in WINDOWS:
        avg = signal.groupby(segment).rolling(window).mean().droplevel(0).reindex(signal.index)
        for name in signal:
            result[f"sys_{window}_{name}"] = avg[name]
        result[f"sys_{window}_abs_change"] = signal["abs"] - (
            signal["abs"].groupby(segment).shift(window - 1))
        result[f"sys_{window}_abs_change"] = result[f"sys_{window}_abs_change"].where(avg["abs"].notna())
    return result


THERMAL = ["thermal_recent", "thermal_earlier", "thermal_acceleration", "thermal_above_mean"]


def predictors(frame, load):
    joined = frame.merge(load, on=["battery_id", "available_at"], how="left",
                         sort=False, validate="many_to_one")
    assert len(joined) == len(frame) and joined[KEY].equals(frame[KEY])
    joined["thermal_recent"] = joined.T_mean - joined.T_mean_lag1
    joined["thermal_earlier"] = (joined.T_mean_lag1 - joined.T_mean_lag5) / 4
    joined["thermal_acceleration"] = joined.thermal_recent - joined.thermal_earlier
    joined["thermal_above_mean"] = joined.T_mean - joined.T_mean_past5_mean
    return joined


def trajectories(frame):
    """Label-only lookup. Missing intermediate measurements never filter primary scoring."""
    lookup = frame.set_index(KEY + ["source_day"], verify_integrity=True).T_mean
    keys = frame[KEY + ["source_day"]].copy()
    future = np.empty((len(frame), 31))
    future[:, 0] = 0
    for minute in range(1, 31):
        keys["available_at"] = frame.available_at + minute * MINUTE
        observed = lookup.reindex(pd.MultiIndex.from_frame(keys)).to_numpy() - frame.T_mean.to_numpy()
        if minute == 30:
            overlap = np.isfinite(observed)
            assert np.allclose(observed[overlap], frame[TARGET].to_numpy()[overlap],
                               rtol=0, atol=1e-10)
            observed = frame[TARGET].to_numpy()
        future[:, minute] = observed
    return future


def purge(fit, held):
    return fit[fit.available_at.add(30 * MINUTE).lt(held.available_at.min())]


def forward_folds(train):
    dates = sorted(train.source_day.unique())
    assert len(dates) == 30
    for stop in (10, 15, 20, 25):
        held = train[train.source_day.isin(dates[stop:stop + 5])]
        fit = purge(train[train.source_day.isin(dates[:stop])], held)
        yield fit, held
