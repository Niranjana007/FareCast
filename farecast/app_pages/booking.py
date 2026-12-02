import plotly.graph_objects as go
import streamlit as st

from farecast import analysis, config, models
from farecast.ui import charts, theme
from farecast.ui import components as ui
from farecast.ui import state

st.title("Booking Window & Fare Trends")
ui.snapshot_notice()
df = state.require_data()

with st.container(border=True):
    c = st.columns(5)
    src, dst = ui.route_picker(df, "bw", cols=(c[0], c[1]))
    cls = c[2].selectbox("Class", config.CLASS_ORDER, key="bw_cls")
    route = df[(df["source_city"] == src) & (df["destination_city"] == dst) & (df["class"].astype(str) == cls)]
    airline = ui.any_option("Airline", sorted(route["airline"].unique()), "bw_air", container=c[3])
    stops = ui.any_option("Stops", [s for s in config.STOPS_ORDER if s in set(route["stops"].astype(str))],
                          "bw_stops", container=c[4])

d = analysis.filter_df(route, airline=airline, stops=stops)
if len(d) < 50:
    st.warning(f"Only {len(d)} observations match - choose 'Any' for airline or stops.")
    st.stop()

tab1, tab2 = st.tabs(["Booking-window curve", "Daily trend & weekly pattern"])

with tab1:
    curve = analysis.booking_curve(d)
    fig = charts.band_curve(curve["days_left"], curve["median"], curve["q1"], curve["q3"],
                            "Fare by days before departure")
    bundle = state.model_bundle()
    show_model = st.toggle("Overlay model estimate with 80% range", value=bundle is not None, disabled=bundle is None)
    if show_model and bundle is not None:
        typical = d.mode(numeric_only=False).iloc[0]
        base = {"airline": airline or typical["airline"], "source_city": src, "destination_city": dst,
                "class": cls, "stops": stops or str(typical["stops"]),
                "departure_slot": str(typical["departure_slot"]), "arrival_slot": str(typical["arrival_slot"]),
                "duration_hours": float(d["duration_hours"].median()), "days_left": 10}
        pc = models.predict_curve(bundle["model"], bundle["quantiles"], base)
        fig.add_trace(go.Scatter(x=pc["days_left"], y=pc["estimate"], name="Model estimate",
                                 line=dict(color=theme.SKY_DEEP, dash="dash", width=2)))
        if "low" in pc:
            fig.add_trace(go.Scatter(x=list(pc["days_left"]) + list(pc["days_left"])[::-1],
                                     y=list(pc["high"]) + list(pc["low"])[::-1], fill="toself",
                                     fillcolor="rgba(10,77,140,.08)", line=dict(width=0),
                                     name="Model 80% range", hoverinfo="skip"))
        st.caption(f"Model curve for a typical flight in this selection: {base['airline']}, {base['stops']}, "
                   f"{base['departure_slot'].lower()} departure, {base['duration_hours']:.1f} h.")
    fig.update_xaxes(title="Days before departure", autorange="reversed")
    st.plotly_chart(fig, width="stretch")

    ws = analysis.window_summary(d)
    near = ws.iloc[0]["median"] if len(ws) else None
    cols = st.columns(len(ws))
    for col, (_, r) in zip(cols, ws.iterrows()):
        delta = None if near is None or r["window"] == ws.iloc[0]["window"] else f"{(r['median'] / near - 1) * 100:+.0f}% vs 1-3 days"
        col.metric(str(r["window"]), ui.money(r["median"]), delta=delta, delta_color="inverse",
                   help=f"{int(r['n']):,} observations")
    st.info("Each flight date appears with only one 'days before departure' value because the data was collected "
            "on a single day (10 Feb 2022). The curve therefore mixes the booking-window effect with any "
            "calendar effect for those dates.", icon=":material/info:")

with tab2:
    s = analysis.daily_series(d)
    try:
        dec = analysis.weekly_decomposition(s)
    except ValueError as e:
        st.warning(str(e))
        st.stop()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dec.index, y=dec["observed"], name="Daily median", mode="lines+markers",
                             line=dict(color=theme.SKY, width=2)))
    fig.add_trace(go.Scatter(x=dec.index, y=dec["trend"], name="7-day trend", line=dict(color=theme.SKY_DEEP, width=3)))
    fig.update_layout(title="Median fare by flight date")
    st.plotly_chart(charts.style(fig, 380), width="stretch")
    wk = dec.groupby(dec.index.day_of_week)["weekly"].first()
    wk.index = [config.DOW_ORDER[i] for i in wk.index]
    fig2 = go.Figure(go.Bar(x=wk.index, y=wk.values, marker_color=[theme.SKY if v < 0 else theme.SKY_DEEP for v in wk.values],
                            text=[f"{v:+,.0f}" for v in wk.values], textposition="outside"))
    fig2.update_layout(title="Weekly pattern (difference from trend)")
    st.plotly_chart(charts.style(fig2, 320), width="stretch")
    st.caption("Additive decomposition: trend = centred 7-day moving average; weekly pattern = average "
               "de-trended value per weekday. Only 49 daily points, so treat the pattern as descriptive.")
