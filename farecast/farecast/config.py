"""Central configuration: paths, constants and category orderings."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
EVAL_DIR = ROOT / "evaluation"
ASSETS = ROOT / "assets"

FLIGHTS_PARQUET = DATA_PROCESSED / "flights.parquet"
QUALITY_JSON = DATA_PROCESSED / "data_quality.json"
RESULTS_JSON = EVAL_DIR / "results.json"
MODEL_FILE = MODELS_DIR / "fare_model.joblib"
QUANTILE_FILE = MODELS_DIR / "fare_quantiles.joblib"

# The dataset is a single snapshot. days_left in the published clean file equals
# (flight date - 10 Feb 2022) for every row, so the fares were collected on/around
# that date. Verified in scripts/prepare_data.py and recorded in data_quality.json.
SNAPSHOT_DATE = pd.Timestamp("2022-02-10")

# Chronological split on flight date (never random) to avoid look-ahead leakage.
VALID_START = pd.Timestamp("2022-03-15")
TEST_START = pd.Timestamp("2022-03-22")

RANDOM_STATE = 42
MIN_AIRLINE_ROWS = 100  # airlines with fewer observations are dropped (documented)

CURRENCY = "INR"
CURRENCY_SYMBOL = "₹"

# Departure / arrival time-of-day slots (hour ranges, inclusive start, exclusive end)
TIME_SLOTS = [
    ("Late night", 0, 4),
    ("Early morning", 4, 8),
    ("Morning", 8, 12),
    ("Afternoon", 12, 16),
    ("Evening", 16, 20),
    ("Night", 20, 24),
]
SLOT_ORDER = [s[0] for s in TIME_SLOTS]
STOPS_ORDER = ["non-stop", "1 stop", "2+ stops"]
CLASS_ORDER = ["Economy", "Business"]
DOW_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Model features. The flight number is deliberately excluded so the estimator
# works for "a flight like this" rather than memorising individual flight codes.
CATEGORICAL_FEATURES = ["airline", "source_city", "destination_city", "class",
                        "stops", "departure_slot", "arrival_slot"]
NUMERIC_FEATURES = ["duration_hours", "days_left"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "price"
