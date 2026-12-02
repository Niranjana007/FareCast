import pandas as pd
import streamlit as st

from farecast.ui import state

st.title("Method, Data & Limitations")

q = state.quality()
st.subheader("Data provenance")
st.markdown(
    "- **Source:** *Flight Price Prediction* dataset (fares scraped from EaseMyTrip), obtained as a Kaggle archive "
    "by the project owner. Files used: `economy.csv`, `business.csv` (raw, with flight dates) and "
    "`Clean_Dataset.csv` (publisher's cleaned version, used only for cross-checking).\n"
    "- **Coverage:** six Indian domestic airlines, six cities (30 routes), departures 11 Feb - 31 Mar 2022.\n"
    "- **Collection:** a single snapshot. Days before departure = flight date - 10 Feb 2022 for every row "
    "(verified against the publisher's file).\n"
    "- **No synthetic data** is used anywhere in FareCast. No personal data is present.")

if q:
    st.subheader("Cleaning steps (audited)")
    st.dataframe(pd.DataFrame(q["steps"]), hide_index=True, width="stretch")
    cc = q.get("cross_check_published_clean", {})
    if cc.get("available"):
        st.success(f"Cross-check: {cc['our_rows']:,} rows vs {cc['published_rows']:,} in the publisher's clean file; "
                   f"days-before-departure counts match exactly for {cc['days_left_values_matching_exactly']} of "
                   f"{cc['days_left_values_total']} values.", icon=":material/verified:")

st.subheader("Methods")
st.markdown("""
| Feature | Technique |
|---|---|
| Historical price analysis | Descriptive statistics, distributions, group medians and IQR |
| Route comparison | Filtered comparable observations, airline and flight-number summaries |
| Price estimation | Linear Regression baseline, Random Forest, Hist Gradient Boosting (log target) |
| Fare range | Quantile gradient boosting + split-conformal calibration (80%) |
| Fare trend | Booking-window curve; additive weekly decomposition of the daily series |
| Price factors | Permutation feature importance (chronological and random hold-out) |
| Anomalies | Peer-group extreme-outlier fences (Tukey, 3×IQR on log fare) + Isolation Forest |
| Fare check | Percentile of a quote among comparable historical fares |
""")

st.subheader("Limitations and responsible use")
st.markdown("""
- **Historical, not live.** Fares are from Feb-Mar 2022. Prices, airlines and demand have changed since.
- **One snapshot.** The booking-window curve and the calendar (flight date / weekday) are inseparable in this data.
- **Estimates are not quotes.** The model estimates a typical fare for similar flights; actual fares can fall outside
  the 80% range about 1 time in 5, and more often under unusual demand.
- **Missing pricing factors.** Seat availability, fare class buckets, holidays, fuel prices and promotions are not in the data.
- **Test horizon.** The chronological test covers flights 40-49 days out; accuracy is lower close to departure.
- **Anomaly flags** mark fares unusual for their peer group, not errors.
- FareCast does not tell anyone when to buy. It describes historical patterns.
""")
