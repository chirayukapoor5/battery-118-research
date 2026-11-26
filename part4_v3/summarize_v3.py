"""Verify saved results and generate report figures without fitting or scoring a model."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermal_data import HERE, KEY, ROOT, legacy_hashes


def verify_run(results, output):
    historic = pd.read_csv(results / "historical_predictions.csv.gz")
    earlier = pd.read_csv(ROOT / "part4_regression/v2/results/test_predictions.csv.gz")
    paired = historic.merge(earlier[KEY + ["high_rise", "predicted"]], on=KEY, validate="one_to_one")
    assert len(historic) == len(earlier) == len(paired) == 119592
    assert paired.high_rise_x.equals(paired.high_rise_y)
    assert pd.to_datetime(historic.target_at).sub(pd.to_datetime(historic.available_at)).eq(
        pd.Timedelta(minutes=30)).all()
    assert len(pd.read_csv(results / "validation_predictions.csv.gz")) == 108661
    assert not historic.duplicated(KEY).any()
    freeze = json.loads((results / "freeze.json").read_text())
    for name, expected in freeze["code_sha256"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected
    assert hashlib.sha256((results / "frozen_model.joblib").read_bytes()).hexdigest() == freeze["model_sha256"]
    assert legacy_hashes() == json.loads((results / "preservation_after.json").read_text())
    columns = []
    y = paired.high_rise_x.eq(1)
    for field in ("predicted_high_rise", "predicted"):
        flag = paired[field].eq(1)
        counts = pd.DataFrame(dict(source_day=paired.source_day, tp=y & flag, fp=~y & flag, fn=y & ~flag))
        columns.append(counts.groupby("source_day").sum())
    assert columns[0].index.equals(columns[1].index)
    rng = np.random.default_rng(42)
    n = len(columns[0])
    draw = rng.integers(n, size=(4000, n))
    deltas = []
    for matrix in columns:
        tp, fp, fn = matrix.to_numpy()[draw].sum(axis=1).T
        deltas.append(2 * tp / np.maximum(2 * tp + fp + fn, 1))
    bounds = np.quantile(deltas[0] - deltas[1], [.025, .5, .975])
    report = dict(historical_rows=len(historic), validation_rows=108661, historical_dates=n,
                  historical_predictions_identical=bool(np.array_equal(paired.predicted_high_rise, paired.predicted)),
                  paired_day_bootstrap_f1_deltas=bounds.tolist(), legacy_files_verified=len(legacy_hashes()))
    (output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def save(fig, output, name):
    fig.savefig(output / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panels(results, diagnostics, output):
    all_folds = pd.read_csv(results / "fold_metrics.csv")
    summary = pd.read_csv(results / "fold_summary.csv")
    delta = pd.read_csv(results / "change_metrics.csv")
    curves = pd.read_csv(diagnostics / "learning_curves.csv")
    trajectory = pd.read_csv(diagnostics / "validation_predicted_trajectory_means.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.alpha": .2})
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    order = summary.sort_values("held_f1_mean")
    ax.barh(order.model, order.held_f1_mean, xerr=order.held_f1_std,
            color=["#195b77" if s == "V2 Extra Trees" else "#5d9d90" for s in order.model], capsize=2)
    ax.set(xlabel="Positive-class F1 (mean ± fold SD)", title="Four forward validation folds")
    save(fig, output, "forward_comparison.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True, sharey=True)
    for ax, name in zip(axes.flat, ["V2 Extra Trees", "D lagged boosting", "A system 5 min", "C multi-output forest"]):
        for split, label, colour in (("fit", "Fit rows", "#195b77"), ("held", "Fixed final fold", "#a35421")):
            data = curves[(curves.model == name) & (curves.split == split)].sort_values("training_days")
            ax.plot(data.training_days, data.f1, "o-", label=label, color=colour)
        ax.set(title=name, xticks=[12, 18, 25], ylim=(0, 1))
    axes[0, 0].legend(loc="lower right")
    fig.supxlabel("Development dates available to the training procedure")
    fig.supylabel("Positive-class F1")
    save(fig, output, "learning_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot(trajectory.minute, trajectory.observed_mean, "o-", label="Measured", color="#195b77")
    axes[0].plot(trajectory.minute, trajectory.predicted_mean, "o-", label="Forecast", color="#a35421")
    axes[0].axhline(0, color="#333333", linewidth=.7)
    axes[0].set(ylabel="Mean change (source units)", title="Matched trajectories")
    axes[0].legend()
    e = delta[(delta.model == "C multi-output forest") & (delta.stage == "official_validation") &
              (delta.split == "held")]
    axes[1].plot(e.horizon, e.rmse, "o-", label="RMSE", color="#195b77")
    axes[1].plot(e.horizon, e.mae, "o-", label="MAE", color="#5d9d90")
    axes[1].set(ylabel="Forecast error (source units)", title="Error by horizon")
    axes[1].legend()
    for ax in axes:
        ax.set(xlabel="Minutes after issue", xticks=[5, 10, 15, 20, 25, 30])
    fig.suptitle("Six-output model on the official validation block")
    save(fig, output, "trajectory_validation.png")

    found = pd.read_csv(results / "historical_breakdown.csv")
    test = found[found.field.eq("rack_id")]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.bar(test.value, test.recall, color="#195b77", label="Recall")
    ax.plot(test.value, test.precision, "o-", color="#a35421", label="Precision")
    ax.set(ylim=(0, 1), xlabel="Rack", ylabel="Fraction", title="Frozen procedure on the historical benchmark")
    ax.legend()
    save(fig, output, "historical_by_rack.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results_v3")
    parser.add_argument("--diagnostics", default="diagnostics_v3")
    parser.add_argument("--output", default="report_figures_v3")
    args = parser.parse_args()
    results, diagnostics, output = [(HERE / s).resolve() for s in (args.results, args.diagnostics, args.output)]
    if any(p.parent != HERE for p in (results, diagnostics, output)):
        parser.error("paths must be direct children of part4_v3")
    output.mkdir()
    verify_run(results, output)
    panels(results, diagnostics, output)
