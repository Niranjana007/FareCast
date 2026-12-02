import plotly.express as px
import streamlit as st

from farecast import analysis, config
from farecast.ui import charts, theme
from farecast.ui import components as ui
from farecast.ui import state

st.title("Historical Price Analysis")
ui.snapshot_notice()
df = state.require_data()

with st.container(border=True):
    f1, f2, f3, f4 = st.columns(4)
    cls = f1.multiselect("Class", config.CLASS_ORDER, default=["Economy"])
    airlines = f2.multiselect("Airline", sorted(df["airline"].unique()), placeholder="All airlines")
    srcs = f3.multiselect("From", sorted(df["source_city"].unique()), placeholder="All cities")
    dsts = f4.multiselect("To", sorted(df["destination_city"].unique()), placeholder="All cities")
    stops = st.pills("Stops", config.STOPS_ORDER, selection_mode="multi", default=config.STOPS_ORDER)

d = analysis.filter_df(df, **{"class": cls, "airline": airlines, "source_city": srcs,
                              "destination_city": dsts, "stops": stops})
if d.empty:
    st.warning("No observations match these filters.")
    st.stop()

s = analysis.describe_prices(d["price"])
m = st.columns(5)
m[0].metric("Observations", f"{s['n']:,}")
m[1].metric("Median fare", ui.money(s["median"]))
m[2].metric("Average fare", ui.money(s["mean"]))
m[3].metric("Lowest observed", ui.money(s["min"]))
m[4].metric("Highest observed", ui.money(s["max"]))

t1, t2, t3, t4 = st.tabs(["Distribution", "Airlines", "Time of day & stops", "Route matrix"])

with t1:
    log = st.toggle("Log scale (useful when both classes are shown)", value=len(cls) > 1)
    fig = px.histogram(d, x="price", color="class", nbins=80, barmode="overlay", opacity=.75,
                       color_discrete_map=theme.CLASS_COLORS, title="Fare distribution", log_x=log)
    st.plotly_chart(charts.style(fig, 400, money_axis="x").update_yaxes(title="Observations"), width="stretch")
    st.caption(f"Middle 50% of fares: {ui.money(s['q1'])} - {ui.money(s['q3'])}. "
               f"Coefficient of variation: {s['cv']:.2f}.")

with t2:
    order = analysis.group_summary(d, "airline").sort_values("median")["airline"].tolist()
    st.plotly_chart(charts.box_by(d, "airline", "Fares by airline", order=order, log=len(cls) > 1), width="stretch")
    tbl = analysis.group_summary(d, "airline").sort_values("median")
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format=f"{config.CURRENCY_SYMBOL}%,.0f")
        for c in ["mean", "median", "min", "max", "q1", "q3"]} | {
        "cv": st.column_config.NumberColumn("CV", format="%.2f"), "n": st.column_config.NumberColumn("Obs.")})

with t3:
    a, b = st.columns(2)
    slot = analysis.group_summary(d, ["departure_slot", "class"])
    a.plotly_chart(charts.median_bar(slot, "departure_slot", "Median fare by departure time", color="class",
                                     order=config.SLOT_ORDER), width="stretch")
    stp = analysis.group_summary(d, ["stops", "class"])
    b.plotly_chart(charts.median_bar(stp, "stops", "Median fare by number of stops", color="class",
                                     order=config.STOPS_ORDER), width="stretch")
    fig = px.scatter(d.sample(min(len(d), 6000), random_state=1), x="duration_hours", y="price", color="class",
                     opacity=.35, color_discrete_map=theme.CLASS_COLORS,
                     title="Fare vs flight duration (sample of up to 6,000 points)")
    st.plotly_chart(charts.style(fig, 380).update_xaxes(title="Duration (hours)"), width="stretch")

with t4:
    mat = analysis.route_matrix(d)
    fig = px.imshow(mat, text_auto=",.0f", aspect="auto", color_continuous_scale=["#EAF6FF", "#5DB7F5", "#0A4D8C"],
                    title="Median fare by route (rows = from, columns = to)")
    st.plotly_chart(charts.style(fig, 440, money_axis=None), width="stretch")
