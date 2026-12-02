import streamlit as st

from farecast import analysis
from farecast.ui import components as ui
from farecast.ui import state
from farecast.ui.theme import HERO_HTML

st.html(HERO_HTML)
st.write("")

df = state.require_data()
k = analysis.kpis(df)

c = st.columns(5)
c[0].metric("Fare observations", f"{k['observations']:,}")
c[1].metric("Routes", k["routes"])
c[2].metric("Airlines", k["airlines"])
c[3].metric("Median economy fare", ui.money(k["median_economy"]))
c[4].metric("Median business fare", ui.money(k["median_business"]))
ui.snapshot_notice()

st.markdown(
    "FareCast analyses **historical airfare data** to show how prices vary by route, airline, class, stops, "
    "time of day and how many days before departure a ticket is bought. It compares routes, estimates a typical "
    "fare (with a calibrated range) for a given set of conditions, and tells you where a quoted fare sits "
    "compared with similar historical fares.")

b1, b2, b3 = st.columns(3)
if b1.button("Check a fare", type="primary", icon=":material/price_check:", width="stretch"):
    st.switch_page("app_pages/estimator.py")
if b2.button("Compare a route", icon=":material/connecting_airports:", width="stretch"):
    st.switch_page("app_pages/routes.py")
if b3.button("See the booking window effect", icon=":material/date_range:", width="stretch"):
    st.switch_page("app_pages/booking.py")

st.subheader("What you can do")
cards = [
    (":material/query_stats:", "Historical prices", "Distributions, airline and route comparisons, time-of-day and stops effects."),
    (":material/connecting_airports:", "Route comparison", "Pick a route and conditions; compare airlines and the cheapest regular flights."),
    (":material/date_range:", "Booking window & trends", "How fares change as departure approaches, plus a daily trend with weekly pattern."),
    (":material/price_check:", "Fare estimator & check", "Model estimate with an 80% range, and the percentile of a fare you were quoted."),
    (":material/lightbulb:", "Insights & anomalies", "Evidence-based statements and unusually high or low fares versus their peers."),
    (":material/model_training:", "Model performance", "Chronological evaluation, baseline comparison, interval coverage and feature importance."),
]
for row in range(2):
    cols = st.columns(3)
    for col, (icon, title, text) in zip(cols, cards[row * 3:(row + 1) * 3]):
        with col.container(border=True):
            st.markdown(f"#### {icon} {title}")
            st.caption(text)
