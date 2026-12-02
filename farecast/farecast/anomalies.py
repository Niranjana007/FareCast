"""Price anomaly identification.

Two complementary methods:

1. Peer-group extreme-outlier fences (primary, interpretable). Peers share route, class,
   stops and booking window. On log price, a fare is flagged when it lies outside
   Tukey's *extreme* fences: below Q1 - 3*IQR or above Q3 + 3*IQR. A robust score
   z = (log price - peer median) / (IQR / 1.349) is reported for ranking.

   Why not median/MAD? Many fares in this dataset are identical (airlines price in
   buckets), so the MAD collapses towards zero in a sizeable share of peer groups and
   ordinary fares look extreme. IQR fences are less sensitive to that clustering.

2. Isolation Forest (multivariate). Scores how easy a row is to isolate using log
   price, duration, days left, stops, departure hour and airline/class codes.

An "anomaly" is a fare that is unusual relative to its peers in this dataset. It is
not evidence of an error or of a pricing mistake by an airline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import analysis, config

PEER_KEYS = ["route", "class", "stops", "window"]
FENCE_K = 3.0          # Tukey's "extreme outlier" multiplier
MIN_GROUP = 20         # peer groups smaller than this are not judged


def peer_scores(df: pd.DataFrame, keys: list[str] = PEER_KEYS, k: float = FENCE_K,
                min_group: int = MIN_GROUP) -> pd.DataFrame:
    """Returns columns robust_z (float, NaN if not judged) and fence_flag (bool)."""
    d = df.assign(window=analysis.booking_window(df["days_left"]), _lp=np.log(df["price"].astype(float)))
    g = d.groupby(keys, observed=True)["_lp"]
    med = g.transform("median")
    q1 = g.transform(lambda s: s.quantile(0.25))
    q3 = g.transform(lambda s: s.quantile(0.75))
    size = g.transform("size")
    iqr = q3 - q1
    scale = np.maximum(iqr / 1.349, 1e-3)
    z = (d["_lp"] - med) / scale
    flag = (d["_lp"] < q1 - k * iqr) | (d["_lp"] > q3 + k * iqr)
    judged = size >= min_group
    return pd.DataFrame({"robust_z": z.where(judged), "fence_flag": flag & judged}, index=df.index)


def robust_z(df: pd.DataFrame, keys: list[str] = PEER_KEYS) -> pd.Series:
    return peer_scores(df, keys)["robust_z"]


def isolation_scores(df: pd.DataFrame, contamination: float = 0.01) -> tuple[pd.Series, pd.Series]:
    """Returns (anomaly_score, is_outlier). Higher score = more anomalous."""
    X = pd.DataFrame({
        "log_price": np.log(df["price"].astype(float)),
        "duration": df["duration_hours"].astype(float),
        "days_left": df["days_left"].astype(float),
        "stops": df["stops"].cat.codes if hasattr(df["stops"], "cat") else pd.factorize(df["stops"])[0],
        "dep_hour": df["dep_hour"].astype(float),
        "airline": pd.factorize(df["airline"])[0],
        "class": pd.factorize(df["class"].astype(str))[0],
    }, index=df.index)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=config.RANDOM_STATE)
    iso.fit(X)
    score = pd.Series(-iso.score_samples(X), index=df.index)
    flag = pd.Series(iso.predict(X) == -1, index=df.index)
    return score, flag


def flag_anomalies(df: pd.DataFrame, contamination: float = 0.01) -> pd.DataFrame:
    out = df.copy()
    ps = peer_scores(df)
    out["robust_z"] = ps["robust_z"]
    out["z_flag"] = ps["fence_flag"]
    if len(df) >= 50:
        out["iso_score"], out["iso_flag"] = isolation_scores(df, contamination)
    else:
        out["iso_score"], out["iso_flag"] = np.nan, False
    out["direction"] = np.where(out["robust_z"] > 0, "high", np.where(out["robust_z"] < 0, "low", ""))
    return out
