"""Fixed V3 candidates and chronological post-processing."""

from dataclasses import dataclass

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, auc, brier_score_loss, confusion_matrix,
                             precision_recall_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from thermal_data import BASE, HORIZONS, TARGET, THERMAL, WINDOWS, purge


@dataclass(frozen=True)
class Recipe:
    name: str
    kind: str
    columns: tuple[str, ...]
    complexity: int


def load_columns(*windows):
    return tuple(f"sys_{w}_{feature}" for w in windows
                 for feature in ("abs", "signed", "positive", "negative", "low", "abs_change"))


def recipes():
    base = tuple(BASE)
    thermal = tuple(BASE + THERMAL)
    return [
        Recipe("majority", "majority", base[:1], 0),
        Recipe("slope", "slope", base, 0),
        Recipe("V2 Extra Trees", "v2", base, 4),
        Recipe("A logistic raw", "logistic", base, 1),
        Recipe("A logistic PCA", "pca", base, 2),
        Recipe("A thermal", "logistic", thermal, 1),
        *(Recipe(f"A system {w} min", "logistic", thermal + load_columns(w), 2)
          for w in WINDOWS),
        Recipe("A system multiscale", "logistic", thermal + load_columns(5, 30, 120), 2),
        Recipe("A shallow Extra Trees", "shallow", thermal + load_columns(5, 30, 120), 3),
        Recipe("B ridge change", "ridge", thermal + load_columns(5, 30, 120), 2),
        Recipe("C multi-output forest", "trajectory", thermal + load_columns(5, 30, 120), 5),
        Recipe("D lagged boosting", "boost", thermal + load_columns(*WINDOWS), 5),
        Recipe("F hybrid", "hybrid", thermal + load_columns(5, 30, 120), 6),
    ]


def linear(pca=False, regression=False):
    preparation = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if pca:
        preparation.append(PCA(n_components=.95, svd_solver="full"))
    return make_pipeline(*preparation, Ridge(alpha=100) if regression else
                         LogisticRegression(C=.1, max_iter=300))


def trees(shallow=False):
    model = ExtraTreesClassifier(n_estimators=64, max_depth=8 if shallow else 14,
                                 min_samples_leaf=80 if shallow else 20,
                                 max_features="sqrt", class_weight="balanced",
                                 n_jobs=2, random_state=42)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), model) if shallow else model


def cutoffs(y, probability):
    """Predeclared quantile grid. Favor a higher cutoff on an exact F1 tie."""
    candidates = np.unique(np.r_[.5, np.quantile(probability, np.linspace(.05, .95, 37))])
    positive = int(np.sum(y))
    return float(max(candidates, key=lambda cutoff: (
        2 * np.sum((probability > cutoff) & y) /
        max(1, np.sum(probability > cutoff) + positive), cutoff)))


def tails(prefix):
    days = sorted(prefix.source_day.unique())
    cutoff = prefix[prefix.source_day.isin(days[-2:])]
    calibration = purge(prefix[prefix.source_day.isin(days[-4:-2])], cutoff)
    fit = purge(prefix[prefix.source_day.isin(days[:-4])], calibration)
    assert len(fit) and len(calibration) and len(cutoff)
    return fit, calibration, cutoff


@dataclass
class Fitted:
    kind: str
    columns: tuple
    model: object
    original_threshold: float
    calibrator: object = None
    cutoff: float = .5

    def raw(self, frame):
        if self.kind == "hybrid":
            signals = np.column_stack([part.raw(frame)[0] for part in self.model])
            return signals, None
        x = frame[list(self.columns)].to_numpy()
        if self.kind == "slope":
            change = 6 * (frame.T_mean - frame.T_mean_lag5).to_numpy()
            return change, change[:, None]
        if self.kind == "ridge":
            change = self.model.predict(x)
            return change, change[:, None]
        if self.kind == "trajectory":
            path = self.model.predict(x)
            return path[:, -1], path
        return self.model.predict_proba(x)[:, 1], None

    def predict(self, frame):
        raw, path = self.raw(frame)
        fixed_change = self.kind in {"slope", "ridge", "trajectory"}
        probability = (None if fixed_change else raw) if self.calibrator is None else (
            self.calibrator.predict_proba(as_features(raw))[:, 1])
        flag = raw > self.original_threshold if fixed_change else probability > self.cutoff
        return raw if probability is None else probability, flag, path, probability


def as_features(scores):
    return scores[:, None] if scores.ndim == 1 else scores


def fit_model(recipe, prefix, paths, threshold, cache):
    if recipe.name in cache:
        return cache[recipe.name]
    kind = recipe.kind
    fit, calibration, cutoff = tails(prefix)
    if kind in {"majority", "slope", "v2"}:
        fit = prefix
    x = fit[list(recipe.columns)].to_numpy()
    y = fit.high_rise
    if kind == "majority":
        model = DummyClassifier(strategy="prior").fit(x, y)
    elif kind == "slope":
        model = None
    elif kind in {"v2", "shallow"}:
        model = trees(kind == "shallow").fit(x, y)
    elif kind in {"logistic", "pca", "ridge"}:
        model = linear(kind == "pca", kind == "ridge").fit(x, fit[TARGET] if kind == "ridge" else y)
    elif kind == "trajectory":
        labels = paths[fit.index][:, HORIZONS]
        complete = np.isfinite(labels).all(axis=1)
        # Equalize horizon scales using only this fit cohort.
        forest = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               RandomForestRegressor(n_estimators=24, max_depth=8,
                                                     min_samples_leaf=120, max_features=.7,
                                                     n_jobs=2, random_state=42))
        model = TransformedTargetRegressor(regressor=forest, transformer=StandardScaler())
        model.fit(x[complete], labels[complete])
        fit = fit.iloc[complete]
    elif kind == "boost":
        # The early-stopping tail is chronologically held out with a 30-minute purge.
        model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=7, max_depth=3,
                                               min_samples_leaf=100, learning_rate=.07,
                                               l2_regularization=5, early_stopping=True,
                                               n_iter_no_change=8, random_state=42)
        model.fit(x, y, X_val=calibration[list(recipe.columns)].to_numpy(),
                  y_val=calibration.high_rise)
    elif kind == "hybrid":
        components = [r for r in recipes() if r.name in
                      {"A system multiscale", "B ridge change", "C multi-output forest"}]
        model = [fit_model(r, prefix, paths, threshold, cache)[0] for r in components]
        # Measure in-sample performance on origins shared by the three fitted components.
        fit = fit.loc[fit.index.intersection(cache["C multi-output forest"][1].index)]
    else:
        raise ValueError(kind)
    fitted = Fitted(kind, recipe.columns, model, threshold)
    if kind not in {"majority", "v2", "slope"}:
        fitted.calibrator = linear().fit(as_features(fitted.raw(calibration)[0]), calibration.high_rise)
        if kind not in {"ridge", "trajectory"}:
            fitted.cutoff = cutoffs(cutoff.high_rise.to_numpy(dtype=bool),
                                    fitted.predict(cutoff)[3])
    cache[recipe.name] = fitted, fit
    return fitted, fit


def binary_metrics(y, flag, ranking, probability=None):
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    two_classes = np.unique(y).size == 2
    pr = precision_recall_curve(y, ranking) if two_classes else None
    return dict(n=len(y), positives=int(tp + fn), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                precision=precision, recall=recall, f1=2 * tp / max(1, 2 * tp + fp + fn),
                ap=average_precision_score(y, ranking) if two_classes else np.nan,
                pr_auc=auc(pr[1], pr[0]) if two_classes else np.nan,
                false_alarms_per_1000=1000 * fp / max(1, len(y)),
                brier=brier_score_loss(y, probability) if probability is not None else np.nan)
