import numpy as np
import pandas as pd
import pytest

from farecast import config, models
from tests.test_analysis import make_df


def _df():
    df = make_df(n_days=49)
    for c in config.CATEGORICAL_FEATURES:
        df[c] = df[c].astype(str)
    return df


def test_chronological_split_has_no_overlap():
    df = _df()
    tr, va, te = models.chronological_split(df)
    assert tr["flight_date"].max() < va["flight_date"].min() <= va["flight_date"].max() < te["flight_date"].min()
    assert len(tr) + len(va) + len(te) == len(df)


def test_metrics_perfect_prediction():
    m = models.metrics([100, 200], [100, 200])
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1 and m["MAPE"] == 0


def test_group_median_baseline_fallback():
    df = _df()
    X = models.X_of(df)
    b = models.GroupMedianBaseline().fit(X, df["price"])
    unseen = X.iloc[:1].copy()
    unseen["source_city"] = "Nowhere"
    assert np.isfinite(b.predict(unseen)).all()


def test_models_fit_and_predict_positive():
    df = _df()
    X, y = models.X_of(df), df["price"]
    for name, m in models.candidate_models().items():
        p = m.fit(X, y).predict(X)
        assert (p > 0).all(), name


def test_conformal_margin_improves_coverage():
    df = _df()
    tr, va, te = models.chronological_split(df)
    q = {a: m.fit(models.X_of(tr), tr["price"]) for a, m in models.make_quantile_models().items()}
    margin = models.conformal_margin(q, models.X_of(va), va["price"])
    raw = models.interval_coverage(q, models.X_of(va), va["price"])
    cal = models.interval_coverage(q, models.X_of(va), va["price"], margin)
    assert margin >= 0 or cal["empirical"] >= 0.8
    assert cal["empirical"] >= raw["empirical"]


def test_predict_one_and_curve():
    df = _df()
    model = models.make_hgb().fit(models.X_of(df), df["price"])
    q = {a: m.fit(models.X_of(df), df["price"]) for a, m in models.make_quantile_models().items()}
    row = df.iloc[0][config.FEATURES].to_dict()
    p = models.predict_one(model, {"models": q, "margin": 0.0}, row)
    assert p["low"] <= p["estimate"] <= p["high"]
    curve = models.predict_curve(model, {"models": q, "margin": 0.0}, row, days=range(1, 10))
    assert len(curve) == 9 and (curve["low"] <= curve["high"]).all()


@pytest.mark.skipif(not config.MODEL_FILE.exists(), reason="model not trained")
def test_saved_model_loads_and_predicts():
    import joblib
    b = joblib.load(config.MODEL_FILE)
    row = {"airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai", "class": "Economy",
           "stops": "non-stop", "departure_slot": "Morning", "arrival_slot": "Morning", "duration_hours": 2.2,
           "days_left": 20}
    est = models.predict_one(b["model"], None, row)["estimate"]
    assert 2000 < est < 20000
