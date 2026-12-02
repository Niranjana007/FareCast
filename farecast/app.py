"""FareCast - Streamlit entry point.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from farecast import config
from farecast.ui.theme import GLOBAL_CSS

st.set_page_config(page_title="FareCast", page_icon=str(config.ASSETS / "farecast_icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")
st.logo(str(config.ASSETS / "farecast_logo.svg"), size="large", icon_image=str(config.ASSETS / "farecast_icon.svg"))
st.html(GLOBAL_CSS)

pages = {
    "FareCast": [
        st.Page("app_pages/home.py", title="Home", icon=":material/flight_takeoff:", default=True),
        st.Page("app_pages/explorer.py", title="1. Historical Prices", icon=":material/query_stats:"),
        st.Page("app_pages/routes.py", title="2. Route Comparison", icon=":material/connecting_airports:"),
        st.Page("app_pages/booking.py", title="3. Booking Window & Trends", icon=":material/date_range:"),
        st.Page("app_pages/estimator.py", title="4. Fare Estimator & Check", icon=":material/price_check:"),
        st.Page("app_pages/insights.py", title="5. Insights & Anomalies", icon=":material/lightbulb:"),
        st.Page("app_pages/model.py", title="6. Model Performance", icon=":material/model_training:"),
    ],
    "Information": [
        st.Page("app_pages/about.py", title="Method, Data & Limitations", icon=":material/info:"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### :material/flight: About the data")
    st.caption("EaseMyTrip fares, Indian domestic flights, departures 11 Feb - 31 Mar 2022. "
               "Historical analysis only - not live prices.")
    if not config.MODEL_FILE.exists():
        st.warning("Model not trained yet - run `scripts/train_models.py`.", icon=":material/warning:")

nav.run()
