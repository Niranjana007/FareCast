import plotly.graph_objects as go
import streamlit as st

from farecast import analysis, config, insights, models
from farecast.ui import charts, theme
from farecast.ui import components as ui
from farecast.ui import state

st.title("Fare Estimator & Fare Check")
ui.snapshot_notice()
df = state.require_data()
bundle = state.require_model()

st.markdown("Describe a flight to get a **model estimate with an 80% range**. Optionally enter a fare you were "
            "quoted to see where it sits among **similar historical fares**.")

with st.container(border=True):
    c = st.columns(4)
    src, dst = ui.route_picker(df, "fe", cols=(c[0], c[1]))
    cls = c[2].selectbox("Class", config.CLASS_ORDER, key="fe_cls")
    pool = df[(df["source_city"] == src) & (df["destination_city"] == dst) & (df["class"].astype(str) == cls)]
    if pool.empty:
        st.warning("No historical flights for this route and class.")
        st.stop()
    airlines = pool["airline"].value_counts().index.tolist()
    airline = c[3].selectbox("Airline", airlines, key="fe_air")
    pa = pool[pool["airline"] == airline]
    c2 = st.columns(4)
    stop_opts = [s for s in config.STOPS_ORDER if s in set(pa["stops"].astype(str))]
    stops = c2[0].selectbox("Stops", stop_opts, key="fe_stops")
    ps = pa[pa["stops"].astype(str) == stops]
    dep_opts = [s for s in config.SLOT_ORDER if s in set(ps["departure_slot"].astype(str))]
    dep = c2[1].selectbox("Departure time", dep_opts, index=0, key="fe_dep")
    arr_opts = [s for s in config.SLOT_ORDER if s in set(ps["arrival_slot"].astype(str))]
    arr_default = ps[ps["departure_slot"].astype(str) == dep]["arrival_slot"].astype(str).mode()
    arr_idx = arr_opts.index(arr_default.iloc[0]) if len(arr_default) and arr_default.iloc[0] in arr_opts else 0
    arr = c2[2].selectbox("Arrival time", arr_opts, index=arr_idx, key="fe_arr")
    med_dur = float(ps["duration_hours"].median())
    duration = c2[3].number_input("Duration (hours)", 0.5, 50.0, round(med_dur, 1), 0.25, key=f"fe_dur_{src}{dst}{airline}{stops}",
                                  help=f"Pre-filled with the median duration for this airline/stops ({med_dur:.1f} h).")
    c3 = st.columns([2, 1])
    days_left = c3[0].slider("Days before departure", 1, 49, 14, key="fe_days")
    quote = c3[1].number_input(f"Quoted fare ({config.CURRENCY_SYMBOL}, optional)", min_value=0, value=0, step=100,
                               key="fe_quote")

row = {"airline": airline, "source_city": src, "destination_city": dst, "class": cls, "stops": stops,
       "departure_slot": dep, "arrival_slot": arr, "duration_hours": duration, "days_left": days_left}
pred = models.predict_one(bundle["model"], bundle["quantiles"], row)

left, right = st.columns([1, 1.25])
with left:
    st.metric("Model estimate", ui.money(pred["estimate"]))
    if "low" in pred:
        st.metric("80% range", f"{ui.money(pred['low'])} - {ui.money(pred['high'])}")
    st.caption(f"Model: {bundle['meta']['model_name']} trained on {bundle['meta']['trained_on_rows']:,} historical "
               "fares. The range is calibrated so that about 80% of held-out fares fell inside it "
               "(see Model Performance). It is an estimate from 2022 data, not a live quote.")

with right:
    pc = models.predict_curve(bundle["model"], bundle["quantiles"], row)
    fig = charts.band_curve(pc["days_left"], pc["estimate"], pc.get("low", pc["estimate"]),
                            pc.get("high", pc["estimate"]), "Estimate across the booking window",
                            name="Model estimate", band_name="80% range")
    fig.add_vline(x=days_left, line_dash="dot", line_color=theme.SUN)
    fig.update_xaxes(title="Days before departure", autorange="reversed")
    st.plotly_chart(fig, width="stretch")

if quote and quote > 0:
    st.subheader("Fare check")
    fc = insights.fare_check(df, float(quote), src, dst, cls, stops, airline, days_left, pred)
    ui.insight_card(fc.verdict, f"A fare of {ui.money(quote)} is higher than {fc.percentile:.0f}% of {fc.n_comparable:,} "
                    f"comparable historical fares (matched on: {', '.join(fc.match)}). Their median was "
                    f"{ui.money(fc.median)}; the middle 50% ranged {ui.money(fc.q1)} - {ui.money(fc.q3)}.", fc.kind)
    if fc.model_low is not None:
        inside = fc.model_low <= quote <= fc.model_high
        st.caption(("Inside" if inside else "Outside") + f" the model's 80% range "
                   f"({ui.money(fc.model_low)} - {ui.money(fc.model_high)}).")
    comp, _ = analysis.comparable_fares(df, src, dst, cls, stops, airline, days_left)
    fig = go.Figure(go.Histogram(x=comp["price"], nbinsx=40, marker_color=theme.SKY_MID, name="Comparable fares"))
    fig.add_vline(x=quote, line_color=theme.SUN, line_width=4, annotation_text="Your quote",
                  annotation_position="top")
    fig.update_layout(title="Your quote vs comparable historical fares", showlegend=False)
    st.plotly_chart(charts.style(fig, 320, money_axis="x").update_yaxes(title="Observations"), width="stretch")
