"""Descriptive and exploratory analysis helpers (pure pandas, no UI code)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

BOOKING_WINDOWS = [(1, 3, "1-3 days"), (4, 7, "4-7 days"), (8, 14, "8-14 days"),
                   (15, 30, "15-30 days"), (31, 49, "31-49 days")]
WINDOW_ORDER = [w[2] for w in BOOKING_WINDOWS]


def booking_window(days_left: pd.Series) -> pd.Series:
    bins = [0] + [w[1] for w in BOOKING_WINDOWS]
    return pd.cut(days_left, bins=bins, labels=WINDOW_ORDER, right=True)


def filter_df(df: pd.DataFrame, **filters) -> pd.DataFrame:
    """Equality / membership filters. None or empty values are ignored."""
    mask = pd.Series(True, index=df.index)
    for col, val in filters.items():
        if val is None or (isinstance(val, (list, tuple, set)) and len(val) == 0) or val == "All":
            continue
        if isinstance(val, (list, tuple, set)):
            mask &= df[col].astype(str).isin([str(v) for v in val])
        else:
            mask &= df[col].astype(str) == str(val)
    return df[mask]


def describe_prices(s: pd.Series) -> dict:
    if s.empty:
        return {"n": 0}
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    return {"n": int(s.size), "mean": float(s.mean()), "median": float(med), "min": float(s.min()),
            "max": float(s.max()), "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
            "cv": float(s.std(ddof=0) / s.mean()) if s.mean() else float("nan")}


def kpis(df: pd.DataFrame) -> dict:
    return {
        "observations": int(len(df)),
        "routes": int(df["route"].nunique()),
        "airlines": int(df["airline"].nunique()),
        "flights": int(df["flight"].nunique()),
        "dates": int(df["flight_date"].nunique()),
        "median_economy": float(df.loc[df["class"] == "Economy", "price"].median()),
        "median_business": float(df.loc[df["class"] == "Business", "price"].median()),
    }


def group_summary(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    g = df.groupby(by, observed=True)["price"]
    out = g.agg(n="size", mean="mean", median="median", min="min", max="max",
                q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75), std="std").reset_index()
    out["cv"] = out["std"] / out["mean"]
    return out.drop(columns="std")


def route_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = group_summary(df, ["route", "source_city", "destination_city"])
    return out.sort_values("median", ascending=False).reset_index(drop=True)


def route_matrix(df: pd.DataFrame, stat: str = "median") -> pd.DataFrame:
    return df.pivot_table(index="source_city", columns="destination_city", values="price", aggfunc=stat)


def booking_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Median and inter-quartile range of fares by days before departure."""
    g = df.groupby("days_left")["price"]
    return pd.DataFrame({"median": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75),
                         "n": g.size()}).reset_index()


def window_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(window=booking_window(df["days_left"]))
    return group_summary(d, "window")


def daily_series(df: pd.DataFrame) -> pd.Series:
    """Median fare per flight date (a short daily series, 49 points at most)."""
    s = df.groupby("flight_date")["price"].median().sort_index()
    return s.asfreq("D")


def weekly_decomposition(s: pd.Series) -> pd.DataFrame:
    """Additive decomposition of a daily series into trend + weekly pattern + residual.

    trend    : centred 7-day moving average
    weekly   : mean de-trended value per weekday, centred to sum to zero
    residual : what remains

    Implemented directly (no statsmodels dependency) so it runs offline with the
    base requirements. Requires at least two full weeks of data.
    """
    s = s.dropna()
    if len(s) < 14:
        raise ValueError("Need at least 14 daily observations for a weekly decomposition.")
    s = s.asfreq("D").interpolate()
    trend = s.rolling(7, center=True).mean()
    detr = s - trend
    dow = s.index.day_of_week
    pattern = detr.groupby(dow).mean()
    pattern = pattern - pattern.mean()
    weekly = pd.Series(pattern.reindex(dow).to_numpy(), index=s.index)
    return pd.DataFrame({"observed": s, "trend": trend, "weekly": weekly, "residual": s - trend - weekly})


def premium(df: pd.DataFrame, col: str, a, b) -> float | None:
    """Median fare of group a divided by group b, minus one (e.g. 0.25 = 25% higher)."""
    ma = df.loc[df[col].astype(str) == str(a), "price"].median()
    mb = df.loc[df[col].astype(str) == str(b), "price"].median()
    if pd.isna(ma) or pd.isna(mb) or mb == 0:
        return None
    return float(ma / mb - 1)


def last_minute_premium(df: pd.DataFrame, near=(1, 3), far=(15, 49)) -> float | None:
    a = df.loc[df["days_left"].between(*near), "price"].median()
    b = df.loc[df["days_left"].between(*far), "price"].median()
    if pd.isna(a) or pd.isna(b) or b == 0:
        return None
    return float(a / b - 1)


def comparable_fares(df: pd.DataFrame, route_src: str, route_dst: str, cls: str, stops: str | None = None,
                     airline: str | None = None, days_left: int | None = None, window: int = 3,
                     min_n: int = 30) -> tuple[pd.DataFrame, list[str]]:
    """Historical observations comparable to a query. Widens the match if too few rows.

    Returns (rows, description_of_match_used).
    """
    base = df[(df["source_city"] == route_src) & (df["destination_city"] == route_dst)
              & (df["class"].astype(str) == cls)]
    attempts = []
    if days_left is not None:
        attempts.append(("stops", "airline", "days"))
        attempts.append(("stops", "days"))
        attempts.append(("days",))
    attempts += [("stops", "airline"), ("stops",), ()]
    for keys in attempts:
        d = base
        desc = [f"{route_src} → {route_dst}", cls]
        if "stops" in keys and stops:
            d = d[d["stops"].astype(str) == stops]
            desc.append(stops)
        if "airline" in keys and airline:
            d = d[d["airline"] == airline]
            desc.append(airline)
        if "days" in keys and days_left is not None:
            d = d[d["days_left"].between(days_left - window, days_left + window)]
            desc.append(f"{max(1, days_left - window)}-{days_left + window} days before departure")
        if len(d) >= min_n:
            return d, desc
    return base, [f"{route_src} → {route_dst}", cls]


def percentile_of(value: float, values: pd.Series) -> float:
    """Share of observations strictly below value plus half of ties, in [0, 100]."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan")
    return float(((v < value).sum() + 0.5 * (v == value).sum()) / v.size * 100)
