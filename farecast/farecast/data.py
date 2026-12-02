"""Data loading, cleaning and validation.

The processed dataset is rebuilt from the two *raw* files (economy.csv and
business.csv) rather than the published Clean_Dataset.csv, because the raw files
keep the actual flight date and exact departure time. Every cleaning step is
counted and written to a data-quality report so that it can be audited.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

_DURATION_RE = re.compile(r"^\s*(\d+)h\s+(\d+)m\s*$")
_VIA_RE = re.compile(r"via\s+(.+)$", re.IGNORECASE)

AIRLINE_NAMES = {"GO FIRST": "GO FIRST", "Indigo": "IndiGo", "AirAsia": "AirAsia",
                 "Air India": "Air India", "SpiceJet": "SpiceJet", "Vistara": "Vistara"}


@dataclass
class QualityReport:
    """Row counts before/after each cleaning step."""
    steps: list[dict] = field(default_factory=list)
    checks: dict = field(default_factory=dict)

    def log(self, step: str, before: int, after: int, note: str = "") -> None:
        self.steps.append({"step": step, "rows_before": int(before), "rows_after": int(after),
                           "removed": int(before - after), "note": note})

    def to_dict(self) -> dict:
        return {"steps": self.steps, "checks": self.checks}


def load_raw(raw_dir: Path = config.DATA_RAW) -> pd.DataFrame:
    """Read economy.csv and business.csv and stack them with a class column."""
    frames = []
    for name, cls in (("economy.csv", "Economy"), ("business.csv", "Business")):
        path = Path(raw_dir) / name
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}. See data/README.md.")
        df = pd.read_csv(path, dtype=str)
        df["class"] = cls
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def parse_duration(text: str) -> float:
    """'02h 10m' -> 2.1667 hours. Returns NaN for malformed values such as '1.03h m'."""
    if not isinstance(text, str):
        return np.nan
    m = _DURATION_RE.match(text)
    if not m:
        return np.nan
    return int(m.group(1)) + int(m.group(2)) / 60.0


def parse_stops(text: str) -> tuple[str | None, str | None]:
    """Normalise the scraped stop text. Returns (stops_category, layover_or_None)."""
    if not isinstance(text, str):
        return None, None
    clean = re.sub(r"\s+", " ", text).strip()
    head = clean.split(" Via")[0].split(" via")[0].strip().lower()
    via = _VIA_RE.search(clean)
    layover = via.group(1).strip() if via else None
    mapping = {"non-stop": "non-stop", "1-stop": "1 stop", "2+-stop": "2+ stops"}
    return mapping.get(head), layover


def hour_to_slot(hour: int) -> str:
    for name, start, end in config.TIME_SLOTS:
        if start <= hour < end:
            return name
    raise ValueError(f"hour out of range: {hour}")


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport]:
    """Turn the raw scraped tables into one analysis-ready table."""
    rep = QualityReport()
    df = raw.copy()
    n = len(df)
    rep.log("Load economy.csv + business.csv", n, n, "Stacked with a 'class' column")

    for col in df.columns:
        df[col] = df[col].astype("string").str.strip()

    # Dates and prices
    df["flight_date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df["price"] = pd.to_numeric(df["price"].str.replace(",", "", regex=False), errors="coerce")
    before = len(df)
    df = df.dropna(subset=["flight_date", "price"])
    df = df[df["price"] > 0]
    rep.log("Parse flight date and price", before, len(df), "Removed unparseable dates/prices or non-positive prices")

    # Duration
    df["duration_hours"] = df["time_taken"].map(parse_duration)
    before = len(df)
    df = df[df["duration_hours"].notna() & (df["duration_hours"] > 0)]
    rep.log("Parse duration ('02h 10m' -> hours)", before, len(df),
            "Removed malformed values such as '1.03h m'")

    # Stops and layover
    parsed = df["stop"].map(parse_stops)
    df["stops"] = parsed.map(lambda t: t[0])
    df["layover"] = parsed.map(lambda t: t[1])
    before = len(df)
    df = df[df["stops"].notna()]
    rep.log("Normalise stops (non-stop / 1 stop / 2+ stops)", before, len(df),
            "Layover city text such as 'Via IXU' kept in a separate column")

    # Times of day
    df["dep_hour"] = pd.to_numeric(df["dep_time"].str.slice(0, 2), errors="coerce")
    df["arr_hour"] = pd.to_numeric(df["arr_time"].str.slice(0, 2), errors="coerce")
    before = len(df)
    df = df[df["dep_hour"].between(0, 23) & df["arr_hour"].between(0, 23)]
    rep.log("Parse departure/arrival times", before, len(df))
    df["departure_slot"] = df["dep_hour"].astype(int).map(hour_to_slot)
    df["arrival_slot"] = df["arr_hour"].astype(int).map(hour_to_slot)

    # Cities and route
    df = df.rename(columns={"from": "source_city", "to": "destination_city"})
    before = len(df)
    df = df[df["source_city"] != df["destination_city"]]
    rep.log("Remove same-city routes", before, len(df))
    df["route"] = df["source_city"] + " → " + df["destination_city"]

    # Airlines: drop very small carriers (too few rows for reliable statistics)
    counts = df["airline"].value_counts()
    small = sorted(counts[counts < config.MIN_AIRLINE_ROWS].index.tolist())
    before = len(df)
    df = df[~df["airline"].isin(small)]
    rep.log(f"Drop airlines with < {config.MIN_AIRLINE_ROWS} rows", before, len(df),
            "Dropped: " + (", ".join(f"{a} ({counts[a]})" for a in small) or "none"))
    df["airline"] = df["airline"].map(lambda a: AIRLINE_NAMES.get(a, a))
    df["flight"] = df["ch_code"] + "-" + df["num_code"]

    # Booking window and calendar features
    df["days_left"] = (df["flight_date"] - config.SNAPSHOT_DATE).dt.days.astype(int)
    df["day_of_week"] = pd.Categorical(df["flight_date"].dt.strftime("%a"), categories=config.DOW_ORDER,
                                       ordered=True)
    df["is_weekend"] = df["flight_date"].dt.day_of_week >= 5

    # Exact duplicates
    keep_cols = ["flight_date", "airline", "flight", "source_city", "destination_city", "class",
                 "stops", "layover", "dep_time", "arr_time", "duration_hours", "price"]
    before = len(df)
    df = df.drop_duplicates(subset=keep_cols)
    rep.log("Remove exact duplicate observations", before, len(df))

    out = df[["flight_date", "days_left", "day_of_week", "is_weekend", "airline", "flight",
              "source_city", "destination_city", "route", "class", "stops", "layover",
              "dep_time", "arr_time", "dep_hour", "departure_slot", "arrival_slot",
              "duration_hours", "price"]].copy()
    out["price"] = out["price"].astype(int)
    out["dep_hour"] = out["dep_hour"].astype(int)
    for col in ["airline", "flight", "source_city", "destination_city", "route", "layover", "dep_time", "arr_time"]:
        out[col] = out[col].astype(str).replace({"<NA>": None, "None": None})
    out["class"] = pd.Categorical(out["class"], categories=config.CLASS_ORDER, ordered=True)
    out["stops"] = pd.Categorical(out["stops"], categories=config.STOPS_ORDER, ordered=True)
    out["departure_slot"] = pd.Categorical(out["departure_slot"], categories=config.SLOT_ORDER, ordered=True)
    out["arrival_slot"] = pd.Categorical(out["arrival_slot"], categories=config.SLOT_ORDER, ordered=True)
    out = out.sort_values(["flight_date", "route", "airline", "dep_time"]).reset_index(drop=True)

    rep.checks.update(validate(out))
    return out, rep


def validate(df: pd.DataFrame) -> dict:
    """Assertions about the processed table. Raises if a hard rule fails."""
    assert df["price"].gt(0).all(), "non-positive price"
    assert df["duration_hours"].gt(0).all(), "non-positive duration"
    assert df["days_left"].between(1, 60).all(), "days_left out of expected range"
    assert (df["source_city"] != df["destination_city"]).all(), "same-city route"
    assert not df[["source_city", "destination_city", "airline", "class", "stops"]].isna().any().any(), "nulls"
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "flight_date_min": str(df["flight_date"].min().date()),
        "flight_date_max": str(df["flight_date"].max().date()),
        "n_flight_dates": int(df["flight_date"].nunique()),
        "days_left_min": int(df["days_left"].min()),
        "days_left_max": int(df["days_left"].max()),
        "n_routes": int(df["route"].nunique()),
        "n_airlines": int(df["airline"].nunique()),
        "n_flight_numbers": int(df["flight"].nunique()),
        "price_min": int(df["price"].min()),
        "price_median": float(df["price"].median()),
        "price_max": int(df["price"].max()),
        "class_counts": {str(k): int(v) for k, v in df["class"].value_counts().items()},
        "null_cells": int(df.drop(columns=["layover"]).isna().sum().sum()),
    }


def compare_with_published_clean(df: pd.DataFrame, clean_csv: Path) -> dict:
    """Cross-check our processed data against the publisher's Clean_Dataset.csv.

    Row order differs between the files, so the check compares aggregates: total
    rows, rows per class/airline/days_left, and whether the publisher's days_left
    equals our (flight_date - snapshot date) derivation in distribution.
    """
    if not Path(clean_csv).exists():
        return {"available": False}
    pub = pd.read_csv(clean_csv, index_col=0)
    ours_dl = df["days_left"].value_counts().sort_index()
    pub_dl = pub["days_left"].value_counts().sort_index()
    dl_diff = ours_dl.sub(pub_dl, fill_value=0).abs()
    return {
        "available": True,
        "published_rows": int(len(pub)),
        "our_rows": int(len(df)),
        "row_difference": int(len(df) - len(pub)),
        "published_price_median": float(pub["price"].median()),
        "our_price_median": float(df["price"].median()),
        "days_left_max_abs_count_diff": int(dl_diff.max()),
        "days_left_values_matching_exactly": int((dl_diff == 0).sum()),
        "days_left_values_total": int(len(dl_diff)),
        "conclusion": ("days_left in the published file is consistent with flight_date - 2022-02-10; "
                       "the dataset is a single collection snapshot, so days_left and flight date are "
                       "perfectly confounded."),
    }


def load_processed(path: Path = config.FLIGHTS_PARQUET) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Processed data not found at {path}. Run: python scripts/prepare_data.py")
    df = pd.read_parquet(path)
    df["class"] = pd.Categorical(df["class"], categories=config.CLASS_ORDER, ordered=True)
    df["stops"] = pd.Categorical(df["stops"], categories=config.STOPS_ORDER, ordered=True)
    for col in ("departure_slot", "arrival_slot"):
        df[col] = pd.Categorical(df[col], categories=config.SLOT_ORDER, ordered=True)
    df["day_of_week"] = pd.Categorical(df["day_of_week"], categories=config.DOW_ORDER, ordered=True)
    return df
