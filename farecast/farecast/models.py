"""Fare estimation models, chronological evaluation and interpretation.

Candidate models (all predict log(price) and are exponentiated back):

* Group-median baseline  - median fare of the same route + class + stops in the training data
* Linear Regression      - one-hot categoricals + numeric features (the blueprint's baseline)
* Random Forest          - nonlinear interactions
* Hist Gradient Boosting - scikit-learn's gradient-boosted trees (XGBoost-style algorithm)
* XGBoost                - only if the optional `xgboost` package is installed

Evaluation uses a chronological split on flight date (train -> validation -> test),
never a random split, so that later flights are never used to predict earlier ones.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config

CAT = config.CATEGORICAL_FEATURES
NUM = config.NUMERIC_FEATURES
FEATURES = config.FEATURES


# --------------------------------------------------------------------------- data split
def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df["flight_date"] < config.VALID_START]
    valid = df[(df["flight_date"] >= config.VALID_START) & (df["flight_date"] < config.TEST_START)]
    test = df[df["flight_date"] >= config.TEST_START]
    return train, valid, test


def X_of(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CAT:
        X[c] = X[c].astype(str)
    X["duration_hours"] = X["duration_hours"].astype(float)
    X["days_left"] = X["days_left"].astype(float)
    return X


# --------------------------------------------------------------------------- models
class GroupMedianBaseline(BaseEstimator, RegressorMixin):
    """Predicts the training median price of the same route + class + stops.

    Falls back to route + class, then class, then the global median.
    """

    def __init__(self, keys=(("source_city", "destination_city", "class", "stops"),
                             ("source_city", "destination_city", "class"), ("class",))):
        self.keys = keys

    def fit(self, X, y):
        d = X.copy()
        d["_y"] = np.asarray(y)
        self.tables_ = [d.groupby(list(k), observed=True)["_y"].median() for k in self.keys]
        self.global_ = float(np.median(y))
        return self

    def predict(self, X):
        pred = pd.Series(np.nan, index=X.index, dtype=float)
        for k, table in zip(self.keys, self.tables_):
            missing = pred.isna()
            if not missing.any():
                break
            idx = pd.MultiIndex.from_frame(X.loc[missing, list(k)]) if len(k) > 1 else X.loc[missing, k[0]]
            pred.loc[missing] = table.reindex(idx).to_numpy()
        return pred.fillna(self.global_).to_numpy()


def _log_target(reg) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=reg, func=np.log, inverse_func=np.exp)


def _ordinal() -> ColumnTransformer:
    return ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
         ("num", "passthrough", NUM)], verbose_feature_names_out=False)


def make_linear():
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CAT),
         ("num", StandardScaler(), NUM)], verbose_feature_names_out=False)
    return _log_target(Pipeline([("prep", pre), ("model", LinearRegression())]))


def make_random_forest(n_estimators: int = 60):
    # min_samples_leaf / max_samples keep the saved model a manageable size (tens of MB, not hundreds)
    rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=5, max_features=0.6,
                               max_samples=0.5, n_jobs=-1, random_state=config.RANDOM_STATE)
    return _log_target(Pipeline([("prep", _ordinal()), ("model", rf)]))


def _hgb(**kw) -> HistGradientBoostingRegressor:
    params = dict(max_iter=600, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=20,
                  l2_regularization=1.0, categorical_features=list(range(len(CAT))),
                  early_stopping=False, random_state=config.RANDOM_STATE)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


def make_hgb():
    return _log_target(Pipeline([("prep", _ordinal()), ("model", _hgb())]))


def make_xgboost():
    try:
        from xgboost import XGBRegressor  # optional dependency
    except Exception:  # pragma: no cover - depends on environment
        return None
    xgb = XGBRegressor(n_estimators=600, learning_rate=0.08, max_depth=8, subsample=0.9,
                       colsample_bytree=0.9, n_jobs=-1, random_state=config.RANDOM_STATE)
    return _log_target(Pipeline([("prep", _ordinal()), ("model", xgb)]))


def candidate_models() -> dict:
    models = {
        "Group-median baseline": GroupMedianBaseline(),
        "Linear Regression": make_linear(),
        "Random Forest": make_random_forest(),
        "Hist Gradient Boosting": make_hgb(),
    }
    xgb = make_xgboost()
    if xgb is not None:
        models["XGBoost"] = xgb
    return models


def make_quantile_models(alphas=(0.1, 0.9)) -> dict:
    """Quantile gradient boosting on log(price) -> prediction intervals."""
    return {a: _log_target(Pipeline([("prep", _ordinal()),
                                      ("model", _hgb(loss="quantile", quantile=a, max_iter=400))]))
            for a in alphas}


# --------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),  # prices are all > 0
        "n": int(len(y_true)),
    }


def metrics_by_class(df: pd.DataFrame, y_pred) -> dict:
    out = {}
    pred = pd.Series(np.asarray(y_pred), index=df.index)
    for cls, part in df.groupby("class", observed=True):
        out[str(cls)] = metrics(part[config.TARGET], pred.loc[part.index])
    return out


@dataclass
class FitResult:
    name: str
    model: object
    seconds: float
    valid: dict


def compare_on_validation(train: pd.DataFrame, valid: pd.DataFrame, models: dict | None = None,
                          log=print) -> list[FitResult]:
    models = models or candidate_models()
    Xtr, ytr = X_of(train), train[config.TARGET]
    Xva, yva = X_of(valid), valid[config.TARGET]
    results = []
    for name, model in models.items():
        t0 = time.perf_counter()
        m = clone(model).fit(Xtr, ytr)
        secs = time.perf_counter() - t0
        res = FitResult(name, m, secs, metrics(yva, m.predict(Xva)))
        log(f"  {name:<24} valid MAE={res.valid['MAE']:>8.0f}  R2={res.valid['R2']:.4f}  ({secs:.1f}s)")
        results.append(res)
    return results


def raw_interval(q_models: dict, X: pd.DataFrame, margin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Lower/upper fare bounds. `margin` widens both sides on the log scale (conformal adjustment)."""
    lo = np.log(q_models[min(q_models)].predict(X)) - margin
    hi = np.log(q_models[max(q_models)].predict(X)) + margin
    return np.exp(lo), np.exp(hi)


def conformal_margin(q_models: dict, X_cal: pd.DataFrame, y_cal, target: float | None = None) -> float:
    """Conformalised quantile regression (Romano et al., 2019) on the log scale.

    Score each calibration row by how far it falls outside the raw interval, then take
    the finite-sample-corrected quantile. Adding that margin to both bounds gives an
    interval whose coverage on exchangeable data is at least `target`.
    """
    target = target if target is not None else max(q_models) - min(q_models)
    lo, hi = raw_interval(q_models, X_cal)
    ly = np.log(np.asarray(y_cal, dtype=float))
    scores = np.maximum(np.log(lo) - ly, ly - np.log(hi))
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * target) / n)
    return float(np.quantile(scores, level, method="higher"))


def interval_coverage(q_models: dict, X: pd.DataFrame, y, margin: float = 0.0) -> dict:
    lo, hi = raw_interval(q_models, X, margin)
    y = np.asarray(y, dtype=float)
    inside = (y >= lo) & (y <= hi)
    return {"nominal": float(max(q_models) - min(q_models)), "empirical": float(inside.mean()),
            "median_width": float(np.median(hi - lo)), "margin_log": float(margin),
            "median_relative_width": float(np.median((hi - lo) / y))}


def permutation_table(model, X: pd.DataFrame, y: pd.Series, n_repeats: int = 5,
                      sample: int = 8000) -> pd.DataFrame:
    """Permutation importance: drop in R^2 when one feature is shuffled, on held-out data."""
    if len(X) > sample:
        idx = X.sample(sample, random_state=config.RANDOM_STATE).index
        X, y = X.loc[idx], y.loc[idx]
    r = permutation_importance(model, X, y, scoring="r2", n_repeats=n_repeats,
                               random_state=config.RANDOM_STATE, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def random_split_score(model, df: pd.DataFrame, test_size: float = 0.2):
    """For comparison only: score with a random split, which lets the model see
    fares from the same flight dates (and the same days_left) during training.

    Returns (metrics, fitted_model, test_frame)."""
    tr, te = train_test_split(df, test_size=test_size, random_state=config.RANDOM_STATE)
    m = clone(model).fit(X_of(tr), tr[config.TARGET])
    return metrics(te[config.TARGET], m.predict(X_of(te))), m, te


# --------------------------------------------------------------------------- inference helpers
def _bounds(q_bundle: dict | None, X: pd.DataFrame):
    if not q_bundle:
        return None
    return raw_interval(q_bundle["models"], X, q_bundle.get("margin", 0.0))


def predict_one(model, q_bundle: dict | None, row: dict) -> dict:
    """Point estimate plus calibrated 80% range for one query row."""
    X = X_of(pd.DataFrame([row]))
    out = {"estimate": float(model.predict(X)[0])}
    b = _bounds(q_bundle, X)
    if b is not None:
        out.update(low=float(min(b[0][0], out["estimate"])), high=float(max(b[1][0], out["estimate"])))
    return out


def predict_curve(model, q_bundle: dict | None, base_row: dict, days=range(1, 50)) -> pd.DataFrame:
    days = list(days)
    X = X_of(pd.DataFrame([dict(base_row, days_left=d) for d in days]))
    out = pd.DataFrame({"days_left": days, "estimate": model.predict(X)})
    b = _bounds(q_bundle, X)
    if b is not None:
        out["low"] = np.minimum(b[0], out["estimate"])
        out["high"] = np.maximum(b[1], out["estimate"])
    return out
