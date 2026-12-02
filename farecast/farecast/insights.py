"""Price insight engine: evidence-based statements computed from the data.

Every insight carries the numbers it was derived from and the size of the sample,
and statements are only produced when the sample is large enough. Nothing here is
a recommendation to buy or wait; it describes the February-March 2022 snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import analysis, config

MIN_GROUP = 30  # minimum observations per group before a comparison is reported


@dataclass
class Insight:
    title: str
    text: str
    kind: str = "info"          # info | up | down | warning
    evidence: dict = field(default_factory=dict)


def _fmt_money(v: float) -> str:
    return f"{config.CURRENCY_SYMBOL}{v:,.0f}"


def _pct(v: float) -> str:
    return f"{v * 100:+.0f}%"


def route_insights(df: pd.DataFrame) -> list[Insight]:
    """Insights for one route + class subset."""
    out: list[Insight] = []
    if len(df) < MIN_GROUP:
        return [Insight("Not enough data", f"Only {len(df)} observations match this selection.", "warning")]

    # 1. Booking window / last-minute premium
    lm = analysis.last_minute_premium(df)
    near = df[df["days_left"].between(1, 3)]
    far = df[df["days_left"].between(15, 49)]
    if lm is not None and len(near) >= MIN_GROUP and len(far) >= MIN_GROUP:
        kind = "up" if lm > 0.1 else ("down" if lm < -0.1 else "info")
        out.append(Insight(
            "Booking window",
            f"Flights 1-3 days out had a median fare of {_fmt_money(near['price'].median())}, "
            f"{_pct(lm)} versus flights 15-49 days out ({_fmt_money(far['price'].median())}).",
            kind, {"near_n": len(near), "far_n": len(far), "premium": lm}))

    # 2. Cheapest / most expensive airline
    by_air = analysis.group_summary(df, "airline")
    by_air = by_air[by_air["n"] >= MIN_GROUP].sort_values("median")
    if len(by_air) >= 2:
        lo, hi = by_air.iloc[0], by_air.iloc[-1]
        out.append(Insight(
            "Airlines",
            f"{lo['airline']} had the lowest median fare ({_fmt_money(lo['median'])}, n={int(lo['n']):,}); "
            f"{hi['airline']} the highest ({_fmt_money(hi['median'])}, n={int(hi['n']):,}).",
            "info", {"table": by_air[["airline", "n", "median"]].to_dict("records")}))

    # 3. Stops
    st = analysis.group_summary(df, "stops")
    st = st[st["n"] >= MIN_GROUP].set_index("stops")
    if "non-stop" in st.index and "1 stop" in st.index:
        p = st.loc["non-stop", "median"] / st.loc["1 stop", "median"] - 1
        cheaper = "cheaper" if p < 0 else "more expensive"
        out.append(Insight(
            "Stops",
            f"Non-stop flights were {abs(p) * 100:.0f}% {cheaper} than 1-stop flights at the median "
            f"({_fmt_money(st.loc['non-stop', 'median'])} vs {_fmt_money(st.loc['1 stop', 'median'])}). "
            "1-stop itineraries are often longer, so this is not a like-for-like comparison.",
            "down" if p < 0 else "up", {"premium": float(p)}))

    # 4. Departure time
    ds = analysis.group_summary(df, "departure_slot")
    ds = ds[ds["n"] >= MIN_GROUP].sort_values("median")
    if len(ds) >= 2:
        lo, hi = ds.iloc[0], ds.iloc[-1]
        out.append(Insight(
            "Time of day",
            f"{lo['departure_slot']} departures had the lowest median fare ({_fmt_money(lo['median'])}); "
            f"{hi['departure_slot']} the highest ({_fmt_money(hi['median'])}).", "info"))

    # 5. Price variability
    desc = analysis.describe_prices(df["price"])
    if desc["cv"] >= 0.5:
        out.append(Insight(
            "High variability",
            f"Fares on this selection vary widely (coefficient of variation {desc['cv']:.2f}; middle 50% "
            f"between {_fmt_money(desc['q1'])} and {_fmt_money(desc['q3'])}). A single quote can be "
            "far from typical in either direction.", "warning", desc))

    # 6. Weekday vs weekend (confounded with booking window - say so)
    we = df[df["is_weekend"]]
    wd = df[~df["is_weekend"]]
    if len(we) >= MIN_GROUP and len(wd) >= MIN_GROUP:
        p = we["price"].median() / wd["price"].median() - 1
        out.append(Insight(
            "Weekend flights",
            f"Weekend flight dates had a median fare {_pct(p)} relative to weekdays. Because the data is a "
            "single snapshot, weekday and days-before-departure are linked, so treat this as descriptive.",
            "info", {"premium": float(p)}))
    return out


@dataclass
class FareCheck:
    quote: float
    n_comparable: int
    match: list[str]
    percentile: float
    median: float
    q1: float
    q3: float
    verdict: str
    kind: str
    model_estimate: float | None = None
    model_low: float | None = None
    model_high: float | None = None


def fare_check(df: pd.DataFrame, quote: float, src: str, dst: str, cls: str, stops: str | None,
               airline: str | None, days_left: int | None, model_pred: dict | None = None) -> FareCheck:
    """Position a quoted fare within comparable historical observations."""
    comp, desc = analysis.comparable_fares(df, src, dst, cls, stops, airline, days_left)
    pct = analysis.percentile_of(quote, comp["price"])
    d = analysis.describe_prices(comp["price"])
    if pct < 25:
        verdict, kind = "Low compared with similar historical fares", "down"
    elif pct <= 75:
        verdict, kind = "Within the typical range of similar historical fares", "info"
    elif pct <= 90:
        verdict, kind = "Above the typical range of similar historical fares", "up"
    else:
        verdict, kind = "High: above 90% of similar historical fares", "up"
    fc = FareCheck(quote, len(comp), desc, pct, d.get("median", float("nan")), d.get("q1", float("nan")),
                   d.get("q3", float("nan")), verdict, kind)
    if model_pred:
        fc.model_estimate = model_pred.get("estimate")
        fc.model_low = model_pred.get("low")
        fc.model_high = model_pred.get("high")
    return fc
