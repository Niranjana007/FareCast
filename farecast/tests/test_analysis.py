import numpy as np
import pandas as pd
import pytest

from farecast import analysis, anomalies, insights


def make_df(n_days=28, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(1, n_days + 1):
        for airline, base in (("A", 5000), ("B", 7000)):
            for stops in ("non-stop", "1 stop"):
                for k in range(5):
                    price = base * (1.6 if d <= 3 else 1.0) * (0.9 if stops == "1 stop" else 1.0)
                    rows.append({"flight_date": pd.Timestamp("2022-02-10") + pd.Timedelta(days=d), "days_left": d,
                                 "airline": airline, "flight": f"{airline}-{k}", "source_city": "Delhi",
                                 "destination_city": "Mumbai", "route": "Delhi → Mumbai", "class": "Economy",
                                 "stops": stops, "departure_slot": ["Morning", "Evening"][k % 2],
                                 "arrival_slot": "Night", "duration_hours": 2.0 + k, "dep_hour": 8,
                                 "price": int(price * rng.uniform(0.95, 1.05))})
    df = pd.DataFrame(rows)
    df["is_weekend"] = df["flight_date"].dt.day_of_week >= 5
    df["stops"] = pd.Categorical(df["stops"], categories=["non-stop", "1 stop", "2+ stops"], ordered=True)
    return df


def test_percentile_of():
    vals = pd.Series([1, 2, 3, 4])
    assert analysis.percentile_of(0, vals) == 0
    assert analysis.percentile_of(5, vals) == 100
    assert analysis.percentile_of(2.5, vals) == 50
    assert analysis.percentile_of(2, vals) == pytest.approx(37.5)  # ties count half


def test_booking_window_bins():
    w = analysis.booking_window(pd.Series([1, 3, 4, 7, 8, 14, 15, 30, 31, 49]))
    assert list(w.astype(str)) == ["1-3 days", "1-3 days", "4-7 days", "4-7 days", "8-14 days", "8-14 days",
                                   "15-30 days", "15-30 days", "31-49 days", "31-49 days"]


def test_last_minute_premium_detected():
    df = make_df()
    p = analysis.last_minute_premium(df)
    assert p == pytest.approx(0.6, abs=0.08)


def test_comparable_fares_widens_when_sparse():
    df = make_df()
    rows, desc = analysis.comparable_fares(df, "Delhi", "Mumbai", "Economy", "non-stop", "A", 10, window=1, min_n=1000)
    assert len(rows) == len(df)  # fell back to whole route/class
    rows, desc = analysis.comparable_fares(df, "Delhi", "Mumbai", "Economy", "non-stop", "A", 10, window=3, min_n=10)
    assert set(rows["airline"]) == {"A"} and rows["days_left"].between(7, 13).all()


def test_weekly_decomposition_recovers_pattern():
    idx = pd.date_range("2022-02-11", periods=35, freq="D")
    weekly = np.array([0, 0, 0, 0, 0, 100, 100])
    s = pd.Series(1000 + weekly[idx.day_of_week] + np.arange(35), index=idx, dtype=float)
    dec = analysis.weekly_decomposition(s)
    pat = dec.groupby(dec.index.day_of_week)["weekly"].first()
    assert pat[5] > 40 and pat[0] < -20
    with pytest.raises(ValueError):
        analysis.weekly_decomposition(s.iloc[:10])


def test_insights_and_fare_check():
    df = make_df()
    ins = insights.route_insights(df)
    titles = {i.title for i in ins}
    assert "Booking window" in titles and "Airlines" in titles
    cheap = insights.fare_check(df, 1000, "Delhi", "Mumbai", "Economy", "non-stop", "A", 20)
    dear = insights.fare_check(df, 50000, "Delhi", "Mumbai", "Economy", "non-stop", "A", 20)
    assert cheap.percentile == 0 and cheap.kind == "down"
    assert dear.percentile == 100 and dear.kind == "up"


def test_peer_fences_flag_injected_outliers_only():
    df = make_df()
    df.loc[0, "price"] = df.loc[0, "price"] * 8      # extreme high
    df.loc[1, "price"] = df.loc[1, "price"] // 8     # extreme low
    out = anomalies.flag_anomalies(df)
    assert bool(out.loc[0, "z_flag"]) and out.loc[0, "direction"] == "high"
    assert bool(out.loc[1, "z_flag"]) and out.loc[1, "direction"] == "low"
    assert int(out["z_flag"].sum()) == 2  # nothing else flagged


def test_peer_fences_robust_to_identical_fares():
    # Many identical fares make MAD = 0; IQR fences must not flag ordinary neighbours.
    df = make_df()
    df["price"] = 5000
    df.loc[:9, "price"] = 5100
    out = anomalies.flag_anomalies(df)
    assert out["robust_z"].notna().any()
    assert int(out["z_flag"].sum()) <= 10
