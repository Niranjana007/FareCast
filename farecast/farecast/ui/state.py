"""Cached loaders for data, models and evaluation results (Streamlit caching)."""
from __future__ import annotations

import json

import joblib
import pandas as pd
import streamlit as st

from .. import config
from ..data import load_processed


@st.cache_data(show_spinner="Loading flight data...")
def flights() -> pd.DataFrame:
    return load_processed()


@st.cache_resource(show_spinner="Loading fare model...")
def model_bundle() -> dict | None:
    if not config.MODEL_FILE.exists():
        return None
    bundle = joblib.load(config.MODEL_FILE)
    bundle["quantiles"] = joblib.load(config.QUANTILE_FILE) if config.QUANTILE_FILE.exists() else None
    return bundle


@st.cache_data
def results() -> dict | None:
    if not config.RESULTS_JSON.exists():
        return None
    return json.loads(config.RESULTS_JSON.read_text(encoding="utf-8"))


@st.cache_data
def quality() -> dict | None:
    if not config.QUALITY_JSON.exists():
        return None
    return json.loads(config.QUALITY_JSON.read_text(encoding="utf-8"))


def require_data() -> pd.DataFrame:
    """Return the processed data or stop the page with setup instructions."""
    if not config.FLIGHTS_PARQUET.exists():
        st.error("Processed data not found. Run **`python scripts/prepare_data.py`** "
                 "(or double-click `setup_offline_windows.bat` / `setup_windows.bat`).", icon=":material/error:")
        st.stop()
    return flights()


def require_model() -> dict:
    b = model_bundle()
    if b is None:
        st.error("Trained model not found. Run **`python scripts/train_models.py`**.", icon=":material/error:")
        st.stop()
    return b
