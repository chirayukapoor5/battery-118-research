"""Build notebook figures and their source tables from archived inputs and saved results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(V3))
from thermal_data import KEY, BASE, extract, read_load, read_split, legacy_hashes

RESULTS = V3 / "results_v3"
DIAG = V3 / "diagnostics_v3"
AUDIT = V3 / "audit"
V2 = V3.parent / "part4_regression/v2/results"
PLOTS = HERE / "figures"
DATA = HERE / "source_data"
COLORS = ["#15667B", "#AF571E", "#557C56"]
SPLITS = ["train", "validation", "test"]
DISPLAY = ["Train", "Validation", "Historical"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .20, "axes.axisbelow": True})


def table(name, df):
    df.to_csv(DATA / f"{name}.csv", index=False)
    return df


def save(name, fig):
    fig.savefig(PLOTS / f"{name}.png", facecolor="white", dpi=220)
    plt.close(fig)


def layout(cols=2, rows=1, height=3.5):
    return plt.subplots(rows, cols, figsize=(9, height), layout="constrained")


def dataset(frames, settings):
    rows = frames["train"].iloc[:10]
    table("sample_10_actual_rows", rows)
    audit = []
    for split, frame in frames.items():
        for col in frame:
            audit.append(dict(split=split, field=col, rows=len(frame), nulls=frame[col].isna().sum(),
                              dates=frame.source_day.nunique(), first=frame.available_at.min(),
                              last=frame.available_at.max(), positives=frame.high_rise.sum(),
                              duplicate_keys=frame.duplicated(KEY).sum()))
    table("field_audit", pd.DataFrame(audit))
    table("recording_dates", pd.DataFrame(settings["audit"]))
    fields = ["T_mean", "T_std", "current_rms_5min", "soc"]
    fig, ax = layout(2, 2, 5.3)
    hist = []
    for col, axis in zip(fields, ax.flat):
        series = pd.concat([f[col] for f in frames.values()])
        if col == "current_rms_5min":
            edges = np.r_[-.00001, .00001, np.linspace(2, series.max() + 1, 39)]
        else:
            edges = np.linspace(series.min(), series.max() + 1e-9, 40)
        for split, title, color in zip(SPLITS, DISPLAY, COLORS):
            counts, _ = np.histogram(frames[split][col], bins=edges)
            share = counts / len(frames[split])
            hist.extend(dict(feature=col, split=split, left=l, right=r, count=n, share=s)
                        for l, r, n, s in zip(edges, edges[1:], counts, share))
            axis.step(np.arange(len(share)), share * 100, where="mid", color=color, label=title)
        ticks = np.unique(np.r_[0, [9, 19, 29, 38]])
        axis.set(xticks=ticks, xticklabels=[f"{edges[i]:.2g}" if i else f"{max(0, edges[0]):.2g}" for i in ticks],
                 ylabel="% of split per bin")
    for axis, title in zip(ax.flat, ["Rack average temperature", "Within-rack probe spread (SD)",
                                     "Rack current RMS (first bin ≈ zero)", "Rack state of charge (fraction)"]):
        axis.set_title(title)
    ax[0, 0].legend()
    table("split_distributions", pd.DataFrame(hist))
    save("split_distributions", fig)

    fig, ax = layout(2, 1, 4.1)
    racks = pd.concat([f.groupby("rack_id").T_mean.quantile([.1, .5, .9]).unstack()
                       .rename(columns={.1:"p10", .5:"median", .9:"p90"})
                       .assign(split=s).reset_index() for s, f in frames.items()])
    table("rack_temperature", racks)
    for offset, split, label, color in zip([-.2, 0, .2], SPLITS, DISPLAY, COLORS):
        r = racks[racks.split.eq(split)]
        ax[0].errorbar(r.rack_id + offset, r["median"],
                       yerr=[r["median"] - r.p10, r.p90 - r["median"]],
                       fmt="o", color=color, label=label)
    ax[0].set(xlabel="Rack", ylabel="Temperature (source units)", title="Rack medians and 10th–90th percentiles")
    ax[0].legend()
    current = frames["train"]
    subset = ["T_mean", "T_std", "soc", "current_A", "current_rms_5min", "T_mean_rate", "delta_T_30min"]
    corr = current[subset].corr()
    table("training_correlations", corr.rename_axis("feature").reset_index())
    heat = ax[1].imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    short = ["Temp", "Probe SD", "SOC", "Current", "Load RMS", "Slope", "Future Δ"]
    ax[1].set(xticks=range(7), yticks=range(7), xticklabels=short, yticklabels=short, title="Training correlations")
    ax[1].tick_params(axis="x", labelrotation=35)
    ax[1].grid(False)
    fig.colorbar(heat, ax=ax[1], shrink=.76)
    save("racks_correlations", fig)

    fields = ["available_at", "rack_id", "T_mean", "T_mean_lag5", "soc"]
    series = frames["validation"]
    day = series[series.rack_id.eq(0)].groupby("source_day").current_rms_5min.mean().idxmax()
    one = series.loc[series.rack_id.eq(0) & series.source_day.eq(day), fields].copy()
    one["slope_5min"] = (one.T_mean - one.T_mean_lag5) / 5
    return one


def time_patterns(one, load, frames):
    one = one.merge(load[["available_at", "mean_abs_current"]], on="available_at", validate="one_to_one", how="left")
    table("temperature_load_timeline", one)
    fig, ax = layout(1, 2, 4.1)
    ax = ax.flat
    times = one.available_at
    ax[0].plot(times, one.T_mean, color=COLORS[0], label="Rack 0 temperature")
    other = ax[0].twinx()
    other.plot(times, one.mean_abs_current, color=COLORS[1], alpha=.65, label="System absolute current")
    other.set_ylabel("Current (source units)", color=COLORS[1])
    ax[0].set(ylabel="Temp. (source units)", title=f"Rack 0 and system load · validation · {times.iloc[0]:%Y-%m-%d}")
    ax[1].plot(times, one.slope_5min, color=COLORS[0])
    ax[1].set(ylabel="Change per minute", xlabel="Time on source clock")
    import matplotlib.dates as mdates
    for axis in ax:
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    save("temperature_load_timeline", fig)

    sample = frames["train"].groupby("rack_id", group_keys=False).sample(n=350, random_state=42)
    table("temperature_soc_sample", sample[KEY + ["soc", "T_mean"]])
    fig, ax = layout(1, 1, 2.7)
    for rack, block in sample.groupby("rack_id"):
        ax.scatter(block.soc, block.T_mean, s=7, alpha=.40, label=str(rack))
    ax.set(xlabel="Rack SOC (fraction)", ylabel="Temperature (source units)", title="Training sample · 350 rows per rack")
    ax.legend(ncols=8, title="Rack")
    save("temperature_soc_sample", fig)


def paths(frame, load):
    """Reconstruct for illustration only. Exact keys and recording day at all offsets."""
    keys = frame[KEY + ["source_day"]].copy()
    lookup = frame.set_index(list(keys)).T_mean
    matrix = []
    for i in range(-5, 31):
        keys["available_at"] = frame.available_at + pd.Timedelta(minutes=i)
        matrix.append(lookup.reindex(pd.MultiIndex.from_frame(keys)).to_numpy())
    x = np.column_stack(matrix)
    target = frame.T_mean + frame.delta_T_30min
    match = np.isfinite(x[:, -1])
    assert np.allclose(x[match, -1], target[match], rtol=0, atol=1e-9)
    x[:, -1] = target
    status = load.set_index("available_at").load_state
    all_low = np.column_stack([(frame.available_at + pd.Timedelta(minutes=i)).map(status).eq("low")
                               for i in range(31)]).all(axis=1)
    return x, all_low


def choose_case(scores, mask, ideal, used):
    indices = np.flatnonzero(mask & ~np.isin(np.arange(len(scores)), used))
    return indices[np.argmin(abs(scores[indices] - ideal))]


def draw_cases(name, frame, x, picks, load, threshold):
    fig, axs = layout(2, 2, 5.7)
    rows = []
    current = load.set_index("available_at").mean_abs_current
    for ax, (label, i) in zip(axs.flat, picks):
        row = frame.iloc[i]
        offset = np.arange(-5, 31)
        minute = row.available_at + pd.to_timedelta(offset, unit="min")
        amps = current.reindex(minute).to_numpy()
        change = x[i] - x[i, 5]
        twin = ax.twinx()
        twin.fill_between(offset, 0, amps, color="#D3A27C", alpha=.31)
        twin.tick_params(axis="y", labelsize=8, labelcolor=COLORS[1])
        twin.set_ylabel("System load", color=COLORS[1], fontsize=8)
        ax.plot(offset[:6], change[:6], color=COLORS[0], lw=2)
        ax.plot(offset[5:], change[5:], color=COLORS[2], lw=2)
        ax.scatter([30], [change[-1]], s=20, color=COLORS[2], zorder=5)
        ax.axvline(0, color="#555555", lw=.9)
        ax.axhline(threshold, color=COLORS[1], ls="--", lw=.9)
        t = f"{label} · rack {row.rack_id} · {row.available_at:%m-%d %H:%M}"
        ax.set(title=t, xlabel="Minutes relative to issue", ylabel="Temperature change",
               xticks=[-5, 0, 10, 20, 30])
        for j, k in enumerate(offset):
            record = dict(case=label, rack_id=row.rack_id, origin=row.available_at, offset=k,
                          timestamp=minute[j], T_mean=x[i, j], delta=change[j], system_mean_abs=amps[j],
                          high_rise=row.high_rise, endpoint_delta=row.delta_T_30min, threshold=threshold)
            for col in ("probability", "v2_predicted", "predicted_high_rise"):
                if col in row:
                    record[col] = row[col]
            rows.append(record)
    table(name, pd.DataFrame(rows))
    save(name, fig)


def illustrate(load, frames, threshold, joined):
    val = frames["validation"]
    x, fully_low = paths(val, load)
    eligible = np.isfinite(x).all(axis=1)
    diff = np.diff(x[:, 5:], axis=1)
    end = val.delta_T_30min.to_numpy()
    masks = [("Continuous warming", (diff >= -1e-10).all(axis=1) & (end > .08), .24),
             ("Warming then cooling", (np.max(x[:, 6:-1] - x[:, 5:6], axis=1) > .12) & (end < threshold), -.01),
             ("Rise during low load", fully_low & (end > threshold), .10),
             ("Declining", (end < -.05) & (diff <= 1e-10).all(axis=1), -.12)]
    cases = []
    for title, mask, ideal in masks:
        i = choose_case(end, eligible & mask, ideal, [j for _, j in cases])
        cases.append((title, i))
    draw_cases("four_thermal_cases", val, x, cases, load, threshold)
    hist = joined
    x, _ = paths(hist, load)
    eligible = np.isfinite(x).all(axis=1)
    cases = []
    for label, actual, decision, probability in [("Correct rise", 1, 1, .75), ("Correct no-rise", 0, 0, .15),
                                                 ("False alert", 0, 1, .65), ("Missed rise", 1, 0, .18)]:
        mask = hist.high_rise.eq(actual) & hist.predicted_high_rise.eq(decision)
        if label == "Missed rise":
            mask &= hist.delta_T_30min.gt(.1)
        i = choose_case(hist.probability.to_numpy(), eligible & mask, probability, [])
        cases.append((label, i))
    draw_cases("four_prediction_cases", hist, x, cases, load, threshold)


def experiment_figures(frames, load, result, joined):
    v2 = table("v2_experiments", pd.read_csv(AUDIT / "scores.csv"))
    folds = table("v3_fold_metrics", pd.read_csv(RESULTS / "fold_metrics.csv"))
    summary = table("v3_fold_summary", pd.read_csv(RESULTS / "fold_summary.csv"))
    names = ["V2 Extra Trees", "A logistic raw", "A logistic PCA", "A shallow Extra Trees", "D lagged boosting"]
    fig, ax = layout(2, 1, 3.3)
    for name, group in folds.query('stage == "forward" and split == "held"').groupby("model"):
        if name in names:
            ax[0].plot(group.fold, group.f1, "o-", label=name)
    ax[0].set(title="Forward validation F1", xticks=[1, 2, 3, 4], xlabel="Fold", ylabel="Positive F1")
    ax[0].legend(fontsize=7)
    curves = table("learning_curves", pd.read_csv(DIAG / "learning_curves.csv"))
    for name in ["V2 Extra Trees", "D lagged boosting"]:
        for split, fmt in [("fit", "o--"), ("held", "o-")]:
            c = curves[curves.model.eq(name) & curves.split.eq(split)].sort_values("training_days")
            ax[1].plot(c.training_days, c.f1, fmt, label=f"{name} · {split}")
    ax[1].set(title="Same held fold, different fit sizes", xticks=[12, 18, 25], xlabel="Development dates available", ylabel="Positive F1")
    ax[1].legend(fontsize=7)
    save("forward_learning", fig)

    official = folds.query('fold == 5 and split == "held"').set_index("model")
    by_model = summary.set_index("model")
    for file, models in {
        "linear_pca": ["A logistic raw", "A logistic PCA", "A thermal"],
        "trees_boost": ["V2 Extra Trees", "A shallow Extra Trees", "D lagged boosting", "slope"],
        "model_families": ["V2 Extra Trees", "A thermal", "B ridge change", "C multi-output forest",
                           "D lagged boosting", "F hybrid"],
    }.items():
        plotted = table(file, by_model.loc[models, ["fit_f1_mean", "held_f1_mean", "held_ap_mean"]]
                        .join(official[["f1", "ap"]].rename(columns={"f1":"official_f1", "ap":"official_ap"}))
                        .reset_index())
        fig, ax = layout(1, 1, 3.2 if len(models) < 5 else 3.8)
        y = np.arange(len(models))
        for offset, col, label, color in zip([-.22, 0, .22], ["fit_f1_mean", "held_f1_mean", "official_f1"],
                                             ["Fit mean", "Forward held mean", "Official validation"], COLORS):
            ax.barh(y + offset, plotted[col], height=.2, color=color, label=label)
        ax.set(xlim=(0, 1), yticks=y, yticklabels=models, xlabel="Positive F1")
        ax.invert_yaxis()
        ax.legend(loc="lower right")
        save(file, fig)

    windows = table("history_coverage", pd.read_csv(RESULTS / "history_coverage.csv"))
    plotted = by_model.loc[[f"A system {m} min" for m in [5,10,15,30,45,60,120]],
                           ["held_f1_mean", "held_f1_std"]].reset_index()
    plotted["window"] = [5,10,15,30,45,60,120]
    table("history_window_f1", plotted)
    fig, ax = layout()
    ax[0].bar(range(7), plotted.held_f1_mean, yerr=plotted.held_f1_std, color=COLORS[0], capsize=3)
    ax[0].axhline(by_model.loc["A thermal", "held_f1_mean"], ls="--", color=COLORS[1], label="Thermal logistic")
    ax[0].set(xticks=range(7), xticklabels=plotted.window, xlabel="Past window (minutes)", ylabel="Forward mean F1")
    ax[0].legend(fontsize=8)
    for split, block in windows.groupby("split"):
        ax[1].plot(range(7), block.complete_load_history / block.rows * 100, "o-", label=split)
    ax[1].set(xticks=range(7), xticklabels=plotted.window, xlabel="Past window (minutes)", ylabel="% with complete history")
    ax[1].legend()
    save("history_windows", fig)

    err = table("change_metrics", pd.read_csv(RESULTS / "change_metrics.csv"))
    traj = table("predicted_trajectory_means", pd.read_csv(DIAG / "validation_predicted_trajectory_means.csv"))
    fig, ax = layout()
    for col, label, color in [("observed_mean", "Measured", COLORS[0]), ("predicted_mean", "Predicted", COLORS[1])]:
        ax[0].plot(traj.minute, traj[col], "o-", label=label, color=color)
    ax[0].set(title="Matched validation means", ylabel="Temperature change", xlabel="Future minute")
    ax[0].legend()
    tail = err.query('fold == 5 and split == "held"')
    for name, block in tail.groupby("model"):
        ax[1].plot(block.horizon, block.rmse, "o-", label=name)
    ax[1].set(title="Numerical errors", xlabel="Future minute", ylabel="RMSE (source units)")
    ax[1].legend(fontsize=8)
    save("trajectory_regression", fig)

    alt = table("alternative_targets", pd.read_csv(RESULTS / "alternative_targets.csv"))
    ref = alt.query('fold == 5 and split == "held"')
    fig, ax = layout(1, 1, 3.5)
    ax.barh(ref.target, ref.ap, color=COLORS[0], label="Average precision")
    ax.scatter(ref.positives / ref.n, ref.target, color=COLORS[1], label="Positive rate", zorder=3)
    ax.set(xlim=(0, 1), xlabel="Official validation · complete paths")
    ax.legend()
    save("alternative_outcomes", fig)

    calib = table("calibration_and_threshold", pd.read_csv(DIAG / "calibration_comparison.csv"))
    cv = calib[calib.model.eq("D lagged boosting")]
    bins, pr_rows = [], []
    fig, ax = layout()
    ax[0].plot([0, 1], [0, 1], ls="--", color="#666666", label="Perfect match")
    fig2, ax2 = layout(1, 1, 3.15)
    for f, split, color in zip([result, joined], DISPLAY[1:], COLORS):
        observed, forecast = calibration_curve(f.high_rise, f.probability, n_bins=10)
        bins.extend(dict(split=split, forecast=a, observed=b) for a, b in zip(forecast, observed))
        ax[0].plot(forecast, observed, "o-", label=split, color=color)
        p, r, _ = precision_recall_curve(f.high_rise, f.probability)
        pr_rows.extend(dict(split=split, recall=a, precision=b) for a, b in zip(r, p))
        ax2.plot(r, p, label=split, color=color)
    ax[0].set(xlabel="Mean predicted probability", ylabel="Observed rise fraction", title="Frozen V3 reliability")
    ax[0].legend(fontsize=8)
    ax[1].bar(["Calibration\n0.5", "Calibration\ninner cutoff", "Native\n0.5"], cv.f1, color=COLORS)
    ax[1].set(ylim=(0, 1), ylabel="Positive F1", title="Official validation only")
    ax2.set(xlabel="Recall", ylabel="Precision", xlim=(0,1), ylim=(0,1), title="Precision–recall curves · saved V3 probabilities")
    ax2.legend()
    table("calibration_bins", pd.DataFrame(bins))
    table("precision_recall_points", pd.DataFrame(pr_rows))
    save("calibration_cutoff", fig)
    save("precision_recall_curves", fig2)

    ablation = table("boost_ablation", pd.read_csv(DIAG / "boost_feature_ablation.csv"))
    obs = table("observed_trajectory_summary", pd.read_csv(RESULTS / "observed_trajectories.csv"))
    table("observed_trajectory_quantiles", pd.read_csv(RESULTS / "observed_quantiles.csv"))
    table("load_before_crossing", pd.read_csv(DIAG / "observed_load_before_crossing.csv"))
    fig, ax = layout()
    for name, block in ablation.query('split == "held"').groupby("model"):
        ax[0].plot(block.fold, block.f1, "o-", label=name)
    orig = folds.query('model == "D lagged boosting" and split == "held"')
    ax[0].plot(orig.fold, orig.f1, "o-", label="all windows")
    ax[0].set(xlabel="Fold (5 = official validation)", ylabel="F1", title="Matched boosting ablations")
    ax[0].legend(fontsize=7)
    tally = []
    for cat, block in obs.query('split == "validation" and category != "all"').groupby("category"):
        for field in ["ever_rise", "endpoint_rise", "sustained_last10"]:
            tally.append(dict(category=cat, event=field, share=np.average(block[field], weights=block.n)))
    t = table("low_load_warming_rates", pd.DataFrame(tally))
    for i, (cat, block) in enumerate(t.groupby("category")):
        ax[1].bar(np.arange(3) + i*.35, block.share * 100, width=.32, label=cat, color=COLORS[i])
    ax[1].set(xticks=np.arange(3)+.175, xticklabels=["Ever", "At +30", "Last 10 min"],
              ylabel="% of validated complete paths", title="Warming during low load")
    ax[1].legend(fontsize=7)
    save("ablation_low_load", fig)

    paths_measured = pd.read_csv(RESULTS / "observed_quantiles.csv")
    paths_measured = paths_measured.query('split == "validation" and category == "all"')
    fig, ax = layout(2, 1, 3.4)
    for rack, block in paths_measured.groupby("rack"):
        ax[0].plot(block.minute, block["median"], label=str(rack))
        ax[1].plot(block.minute, block.p90, label=str(rack))
    for axis, title in zip(ax, ["Median observed paths", "90th-percentile observed paths"]):
        axis.set(xlabel="Minutes after issue", ylabel="Change (source units)", title=title)
        axis.legend(ncols=4, title="Rack", fontsize=8)
    save("observed_paths_by_rack", fig)

    shifts = table("shift_statistics", pd.read_csv(AUDIT / "shift.csv"))
    med = table("daily_shift", pd.read_csv(AUDIT / "daily.csv"))
    fig, ax = layout()
    for split, block in med.groupby("split", sort=False):
        date = pd.to_datetime(block.date)
        ax[0].plot(date, block.T_mean, "o", ms=4, label=split)
    ax[0].set(ylabel="Mean temp. (source units)", title="Date means, all eligible racks")
    ax[0].tick_params(axis="x", labelrotation=35)
    ax[0].legend(fontsize=8)
    large = shifts[shifts.split.eq("test")].nlargest(6, "KS")
    ax[1].barh(large.feature, large.KS, color=COLORS[0])
    ax[1].set(xlabel="KS distance (0 to 1)", title="Historical vs train feature shift")
    save("operating_shift", fig)

    comparison_figures(v2, official, result, joined)


def comparison_figures(v2, official, result, joined):
    v2selected = v2[v2.model.eq("ET-full")].copy().assign(version="V2")
    v2selected["split"] = v2selected.split.replace({"test": "historical"})
    assert len(v2selected) == 2
    v3val = official.loc["D lagged boosting"].to_dict()
    v3test = json.loads((RESULTS / "historical_metrics.json").read_text())
    v3break = table("v3_historical_breakdown", pd.read_csv(RESULTS / "historical_breakdown.csv"))
    v2break = table("v2_historical_breakdown", pd.read_csv(V2 / "test_breakdown.csv"))
    s = pd.concat([v2selected, pd.DataFrame([dict(v3val, split="validation", version="V3"),
                                           dict(v3test, split="historical", version="V3")])], ignore_index=True)
    valp = pd.read_csv(V2 / "validation_predictions.csv.gz", usecols=KEY + ["ET-full"])
    valp = result.merge(valp, on=KEY, validate="one_to_one")
    v2low = valp[valp.load_state.eq("low") & valp.high_rise.eq(1)]["ET-full"].mean()
    low_hist = joined[joined.load_state.eq("low") & joined.high_rise.eq(1)].v2_predicted.mean()
    s.loc[s.version.eq("V2"), "low_load_recall"] = s[s.version.eq("V2")].split.map(
        {"validation": v2low, "historical": low_hist})
    c = official.loc["V2 Extra Trees"]
    s.loc[s.version.eq("V2") & s.split.eq("validation"), "ap"] = c.ap
    table("version_comparison", s[["version","split","n","tn","fp","fn","tp","precision","recall","f1","ap","low_load_recall"]])
    fig, axs = layout(2, 2, 5.2)
    for axis, row in zip(axs.flat, s.sort_values(["split","version"], ascending=[False,True]).itertuples()):
        mat = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        axis.imshow(mat / mat.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for (i, j), n in np.ndenumerate(mat):
            axis.text(j, i, f"{int(n):,}", ha="center", va="center",
                      color="white" if n / mat[i].sum() > .58 else "#172D3A", fontweight="bold")
        axis.set(title=f"{row.version} · {row.split}", xticks=[0,1], yticks=[0,1],
                 xticklabels=["No alert","Alert"], yticklabels=["No rise","Rise"])
        axis.grid(False)
    save("confusion_matrices", fig)
    fig, ax = layout()
    for axis, split in zip(ax, ["validation","historical"]):
        for i, row in enumerate(s[s.split.eq(split)].itertuples()):
            axis.bar(np.arange(4)+i*.33, [row.precision,row.recall,row.f1,row.low_load_recall],
                     width=.3, color=COLORS[i], label=row.version)
        axis.set(ylim=(0,1), xticks=np.arange(4)+.16,
                 xticklabels=["Precision","Recall","F1","Low-load recall"], title=split.capitalize())
        axis.legend()
    save("version_scores", fig)
    fig, ax = layout()
    for i, (version, b) in enumerate([("V2",v2break),("V3",v3break)]):
        for axis, field, metric in zip(ax, ["source_day","rack_id"], ["f1","recall"]):
            z = b[b.field.eq(field)].sort_values("value")
            labels = [v[-5:] if field == "source_day" else v for v in z.value.astype(str)]
            axis.plot(labels, z[metric], "o-", color=COLORS[i], label=version)
            axis.set(ylabel=metric.upper() if metric=="f1" else "Recall", xlabel="April 2025" if field=="source_day" else "Rack")
            axis.tick_params(axis="x", rotation=45 if field=="source_day" else 0)
            axis.legend()
    save("historical_stability", fig)


def main():
    before = legacy_hashes()
    for directory in (PLOTS, DATA):
        directory.mkdir(exist_ok=True)
    flow = table("forecast_workflow", pd.DataFrame([
        ("Until 10:01", "Rack temperature, SOC\nand trailing current"),
        ("At 10:01", "Model estimates chance\nof a rise by 10:31"),
        ("At 10:31", "Compare with the measured\nsame-rack temperature")
    ], columns=["time", "step"]))
    fig, ax = layout(1, 1, 1.55)
    ax.set_axis_off()
    for x, row in zip([.17, .50, .83], flow.itertuples()):
        ax.text(x, .51, f"{row.time}\n{row.step}", ha="center", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.65", fc="#E8F3F2", ec="#6E9F9C"))
    for x in (.335, .665):
        ax.text(x, .51, "→", fontsize=18, ha="center", va="center", transform=ax.transAxes)
    save("forecast_workflow", fig)
    with TemporaryDirectory(dir=HERE, prefix="extract_") as temp:
        temp = Path(temp)
        extract("person5.7z", temp, "data_118_multiday/summary.json")
        settings = json.loads((temp / "data_118_multiday/summary.json").read_text(encoding="utf-8"))
        frames = {split:read_split(temp, split, settings) for split in SPLITS}
        load = read_load(temp)
        one = dataset(frames, settings)
        time_patterns(one, load, frames)
        pr = pd.read_csv(RESULTS / "historical_predictions.csv.gz", parse_dates=["available_at"],
                         dtype={"battery_id":str})
        v2 = pd.read_csv(V2 / "test_predictions.csv.gz", parse_dates=["available_at"],
                         dtype={"battery_id":str}, usecols=KEY + ["predicted"])
        hist = frames["test"].merge(pr[KEY + ["high_rise","probability","predicted_high_rise","load_state"]],
                                    on=KEY+["high_rise"], validate="one_to_one").merge(
                 v2.rename(columns={"predicted":"v2_predicted"}),on=KEY,validate="one_to_one")
        assert len(hist) == len(frames["test"])
        result = pd.read_csv(RESULTS / "validation_predictions.csv.gz")
        illustrate(load, frames, settings["threshold"], hist)
        experiment_figures(frames, load, result, hist)
    assert legacy_hashes() == before


if __name__ == "__main__":
    main()
