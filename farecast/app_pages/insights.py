import plotly.express as px
import streamlit as st

from farecast import anomalies, config, insights
from farecast.ui import charts, theme
from farecast.ui import components as ui
from farecast.ui import state

st.title("Price Insights & Anomalies")
ui.snapshot_notice()
df = state.require_data()

with st.container(border=True):
    c = st.columns(3)
    src, dst = ui.route_picker(df, "pi", cols=(c[0], c[1]))
    cls = c[2].selectbox("Class", config.CLASS_ORDER, key="pi_cls")
d = df[(df["source_city"] == src) & (df["destination_city"] == dst) & (df["class"].astype(str) == cls)]

t1, t2 = st.tabs(["Insight engine", "Anomalous fares"])
with t1:
    st.caption(f"Statements computed from {len(d):,} observations for {src} → {dst} ({cls}). "
               f"Comparisons need at least {insights.MIN_GROUP} observations per group.")
    for ins in insights.route_insights(d):
        ui.insight_card(ins.title, ins.text, ins.kind)

with t2:
    st.markdown("A fare is flagged when it is unusual **compared with its peers** - the same route, class, stops "
                "and booking window. Flagged does not mean wrong; it means worth a closer look.")
    cont = st.slider("Isolation Forest expected outlier share", 0.005, 0.05, 0.01, 0.005, format="%.3f")

    @st.cache_data(show_spinner="Scoring fares...")
    def _flag(src, dst, cls, cont):
        sub = df[(df["source_city"] == src) & (df["destination_city"] == dst) & (df["class"].astype(str) == cls)]
        return anomalies.flag_anomalies(sub, cont)

    a = _flag(src, dst, cls, cont)
    z_n, i_n = int(a["z_flag"].sum()), int(a["iso_flag"].sum())
    both = int((a["z_flag"] & a["iso_flag"]).sum())
    m = st.columns(4)
    m[0].metric("Fares scored", f"{len(a):,}")
    m[1].metric("Peer-fence flags (outside Q1/Q3 ± 3×IQR)", z_n)
    m[2].metric("Isolation Forest flags", i_n)
    m[3].metric("Flagged by both", both)

    a["flag"] = "Normal"
    a.loc[a["iso_flag"], "flag"] = "Isolation Forest only"
    a.loc[a["z_flag"], "flag"] = "Peer fence only"
    a.loc[a["z_flag"] & a["iso_flag"], "flag"] = "Both methods"
    order = ["Normal", "Isolation Forest only", "Peer fence only", "Both methods"]
    plot = a.sort_values("flag", key=lambda s: s.map({k: i for i, k in enumerate(order)}))
    fig = px.scatter(plot, x="days_left", y="price", color="flag", category_orders={"flag": order},
                     color_discrete_map={"Normal": theme.SKY_LIGHT, "Isolation Forest only": theme.SKY_DEEP,
                                         "Peer fence only": theme.SUN, "Both methods": theme.RED},
                     hover_data=["airline", "flight", "stops", "dep_time", "flight_date"], opacity=.8,
                     title="Fares by days before departure, coloured by anomaly flag")
    fig.update_xaxes(title="Days before departure", autorange="reversed")
    st.plotly_chart(charts.style(fig, 440), width="stretch")

    flagged = a[a["z_flag"]].assign(abs_z=lambda x: x["robust_z"].abs()).sort_values("abs_z", ascending=False)
    st.markdown(f"##### Fares most unusual for their peer group ({len(flagged)})")
    st.dataframe(flagged[["flight_date", "airline", "flight", "stops", "days_left", "dep_time", "duration_hours",
                          "price", "robust_z", "direction", "iso_flag"]].head(50),
                 hide_index=True, width="stretch", column_config={
                     "price": st.column_config.NumberColumn(format=f"{config.CURRENCY_SYMBOL}%,.0f"),
                     "robust_z": st.column_config.NumberColumn("Robust z", format="%.1f"),
                     "duration_hours": st.column_config.NumberColumn("Hours", format="%.1f"),
                     "flight_date": st.column_config.DateColumn("Flight date"),
                     "iso_flag": st.column_config.CheckboxColumn("Also Isolation Forest")})
