import plotly.express as px
import streamlit as st

from farecast import analysis, config
from farecast.ui import charts, theme
from farecast.ui import components as ui
from farecast.ui import state

st.title("Route Comparison")
ui.snapshot_notice()
df = state.require_data()

with st.container(border=True):
    c = st.columns([1, 1, 1, 1, 1.4])
    src, dst = ui.route_picker(df, "rc", cols=(c[0], c[1]))
    cls = c[2].selectbox("Class", config.CLASS_ORDER, key="rc_cls")
    stops = ui.any_option("Stops", config.STOPS_ORDER, "rc_stops", container=c[3])
    days = c[4].slider("Days before departure", 1, 49, (1, 49), key="rc_days")

d = df[(df["source_city"] == src) & (df["destination_city"] == dst) & (df["class"].astype(str) == cls)
       & df["days_left"].between(*days)]
if stops:
    d = d[d["stops"].astype(str) == stops]
if d.empty:
    st.warning("No observations for this selection. Try widening the filters.")
    st.stop()

s = analysis.describe_prices(d["price"])
m = st.columns(4)
m[0].metric("Similar observations", f"{s['n']:,}")
m[1].metric("Median fare", ui.money(s["median"]))
m[2].metric("Typical range (middle 50%)", f"{ui.money(s['q1'])} - {ui.money(s['q3'])}")
m[3].metric("Airlines on route", d["airline"].nunique())

a, b = st.columns([1.1, 1])
air = analysis.group_summary(d, "airline").sort_values("median")
a.plotly_chart(charts.box_by(d, "airline", f"{src} → {dst}: fares by airline",
                             order=air["airline"].tolist()), width="stretch")
with b:
    st.markdown("##### Airline summary")
    st.dataframe(air[["airline", "n", "median", "min", "max"]], hide_index=True, width="stretch",
                 column_config={"n": "Obs.", **{c: st.column_config.NumberColumn(format=f"{config.CURRENCY_SYMBOL}%,.0f")
                                               for c in ["median", "min", "max"]}})

st.subheader("Cheapest regular flights on this route")
st.caption("Flight numbers seen on at least 5 dates in this selection, ranked by their median fare.")
fl = (d.groupby(["flight", "airline", "dep_time", "stops"], observed=True)["price"]
      .agg(dates="size", median="median", min="min", max="max").reset_index())
fl = fl[fl["dates"] >= 5].sort_values("median").head(10)
st.dataframe(fl, hide_index=True, width="stretch", column_config={
    "dep_time": "Departs", "dates": "Dates seen",
    **{c: st.column_config.NumberColumn(format=f"{config.CURRENCY_SYMBOL}%,.0f") for c in ["median", "min", "max"]}})

st.subheader("All routes compared")
all_r = analysis.group_summary(df[df["class"].astype(str) == cls], "route").sort_values("median")
all_r["selected"] = all_r["route"] == f"{src} → {dst}"
fig = px.bar(all_r, x="median", y="route", orientation="h", color="selected",
             color_discrete_map={True: theme.SUN, False: theme.SKY}, error_x=all_r["q3"] - all_r["median"],
             error_x_minus=all_r["median"] - all_r["q1"], title=f"Median {cls.lower()} fare by route (bars = middle 50%)")
fig.update_layout(showlegend=False)
st.plotly_chart(charts.style(fig, 820, money_axis="x").update_yaxes(title=None), width="stretch")
