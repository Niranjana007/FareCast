import math

import pandas as pd
import pytest

from farecast import config
from farecast.data import clean, hour_to_slot, parse_duration, parse_stops, validate


def test_parse_duration():
    assert parse_duration("02h 10m") == pytest.approx(2 + 10 / 60)
    assert parse_duration("2h 25m") == pytest.approx(2 + 25 / 60)
    assert math.isnan(parse_duration("1.03h m"))
    assert math.isnan(parse_duration(None))


def test_parse_stops():
    assert parse_stops("non-stop ") == ("non-stop", None)
    assert parse_stops("1-stop\n\t\t\tVia IXU") == ("1 stop", "IXU")
    assert parse_stops("2+-stop") == ("2+ stops", None)
    assert parse_stops("weird")[0] is None


@pytest.mark.parametrize("hour,slot", [(0, "Late night"), (3, "Late night"), (4, "Early morning"),
                                       (8, "Morning"), (12, "Afternoon"), (16, "Evening"), (23, "Night")])
def test_hour_to_slot(hour, slot):
    assert hour_to_slot(hour) == slot


def _raw(rows):
    cols = ["date", "airline", "ch_code", "num_code", "dep_time", "from", "time_taken", "stop", "arr_time", "to",
            "price", "class"]
    return pd.DataFrame(rows, columns=cols).astype(str)


def test_clean_pipeline_small():
    base = ["11-02-2022", "Vistara", "UK", "995", "08:00", "Delhi", "02h 10m", "non-stop ", "10:10", "Mumbai",
            "5,953", "Economy"]
    rows = [base] * 150  # duplicates -> collapse to one
    rows += [[*base[:6], "1.03h m", *base[7:]]]  # malformed duration -> dropped
    rows += [["12-02-2022", "Trujet", "2T", "1", "08:00", "Delhi", "02h 10m", "non-stop ", "10:10", "Mumbai",
              "4,000", "Economy"]]  # tiny airline -> dropped
    df, rep = clean(_raw(rows))
    assert len(df) == 1
    r = df.iloc[0]
    assert r["price"] == 5953
    assert r["days_left"] == 1  # 11 Feb 2022 - 10 Feb 2022
    assert r["route"] == "Delhi → Mumbai"
    assert r["departure_slot"] == "Morning"
    removed = {s["step"]: s["removed"] for s in rep.steps}
    assert removed["Parse duration ('02h 10m' -> hours)"] == 1
    assert any("Trujet" in s["note"] for s in rep.steps)


def test_validate_rejects_bad_price():
    df = pd.DataFrame({"price": [0], "duration_hours": [1.0], "days_left": [3], "source_city": ["A"],
                       "destination_city": ["B"], "airline": ["X"], "class": ["Economy"], "stops": ["non-stop"]})
    with pytest.raises(AssertionError):
        validate(df)


@pytest.mark.skipif(not config.FLIGHTS_PARQUET.exists(), reason="processed data not built")
def test_processed_dataset_properties():
    from farecast.data import load_processed
    df = load_processed()
    assert len(df) == 300153
    assert df["days_left"].between(1, 49).all()
    assert set(df["class"].astype(str)) == {"Economy", "Business"}
    assert df["route"].nunique() == 30
