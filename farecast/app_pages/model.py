import pandas as pd
import plotly.express as px
import streamlit as st

from farecast import config
from farecast.ui import charts, theme
from farecast.ui import components as ui
from farecast.ui import state

st.title("Model Performance")
res = state.results()
if res is None:
    st.error("No evaluation results yet. Run `python scripts/train_models.py`.")
    st.stop()
if res.get("quick_run"):
    st.warning("These results come from a --quick smoke-test run on a 15% sample.", icon=":material/warning:")

best = next(m for m in res["models"] if m["model"] == res["selected_model"])
base = res["models"][0]
st.markdown(f"#### :material/flight: Selected model: **{res['selected_model']}**")
m = st.columns(4)
m[0].metric("Test MAE", ui.money(best["test"]["MAE"]))
m[1].metric("Test R²", f"{best['test']['R2']:.3f}")
m[2].metric("Test MAPE", f"{best['test']['MAPE'] * 100:.1f}%")
m[3].metric("MAE vs baseline", f"{(best['test']['MAE'] / base['test']['MAE'] - 1) * 100:+.0f}%",
            help=f"Group-median baseline test MAE: {ui.money(base['test']['MAE'])}")

st.subheader("Evaluation design")
sp = res["split"]
st.markdown(
    f"- **Chronological split on flight date** (no random shuffling): train {sp['train']['from']} - {sp['train']['to']} "
    f"({sp['train']['rows']:,} rows), validation {sp['validation']['from']} - {sp['validation']['to']} "
    f"({sp['validation']['rows']:,}), test {sp['test']['from']} - {sp['test']['to']} ({sp['test']['rows']:,}).\n"
    f"- Models are compared on validation; the **{res['selection_rule']}** wins. Every model is then refit on "
    "train + validation and scored once on the untouched test period.\n"
    "- All models predict log(price) and convert back, so errors are roughly proportional to the fare.\n"
    f"- Because days-before-departure equals flight date minus 10 Feb 2022, the test period only contains "
    f"flights **{sp['test']['days_left'][0]}-{sp['test']['days_left'][1]} days** out. Test metrics describe that "
    "horizon; see the booking-window breakdown below for nearer departures.")

rows = []
for r in res["models"]:
    rows.append({"Model": r["model"], "Valid MAE": r["validation"]["MAE"], "Test MAE": r["test"]["MAE"],
                 "Test RMSE": r["test"]["RMSE"], "Test R²": r["test"]["R2"], "Test MAPE": r["test"]["MAPE"] * 100,
                 "Fit time (s)": r["fit_seconds"], "Selected": r["model"] == res["selected_model"]})
tbl = pd.DataFrame(rows)
money_fmt = st.column_config.NumberColumn(format=f"{config.CURRENCY_SYMBOL}%,.0f")
st.dataframe(tbl, hide_index=True, width="stretch", column_config={
    "Valid MAE": money_fmt, "Test MAE": money_fmt, "Test RMSE": money_fmt,
    "Test R²": st.column_config.NumberColumn(format="%.4f"),
    "Test MAPE": st.column_config.NumberColumn(format="%.1f%%")})

a, b = st.columns(2)
with a:
    st.markdown("##### Test error by class (selected model)")
    bc = pd.DataFrame([{"Class": k, "MAE": v["MAE"], "MAPE %": v["MAPE"] * 100, "R²": v["R2"], "n": v["n"]}
                       for k, v in best["test_by_class"].items()])
    st.dataframe(bc, hide_index=True, width="stretch", column_config={
        "MAE": money_fmt, "MAPE %": st.column_config.NumberColumn(format="%.1f"),
        "R²": st.column_config.NumberColumn(format="%.3f")})
with b:
    st.markdown("##### 80% fare range: does it hold?")
    iv = res["interval_80"]
    st.metric("Coverage before calibration", f"{iv['raw']['empirical'] * 100:.1f}%")
    st.metric("Coverage after conformal calibration", f"{iv['calibrated']['empirical'] * 100:.1f}%",
              delta=f"{(iv['calibrated']['empirical'] - 0.8) * 100:+.1f} pts vs 80% target", delta_color="off")
    st.caption(iv["method"])

st.subheader("Which features matter?")
st.caption("Permutation importance = drop in R² when one feature is shuffled. Left: chronological test "
           "(only 40-49 days out, where the booking curve is flat, so days_left shows ~0). Right: a random "
           "hold-out containing every booking window.")
c1, c2 = st.columns(2)
for col, key, title in ((c1, "permutation_importance", "Chronological test"),
                        (c2, "permutation_importance_random_holdout", "Random hold-out")):
    imp = pd.DataFrame(res[key]).sort_values("importance")
    fig = px.bar(imp, x="importance", y="feature", orientation="h", error_x="std", title=title)
    fig.update_traces(marker_color=theme.SKY)
    col.plotly_chart(charts.style(fig, 360, money_axis=None).update_xaxes(type="log", title="Drop in R² (log scale)"),
                     width="stretch")

if "error_by_window_random_holdout" in res:
    st.subheader("Accuracy by booking window (random hold-out)")
    w = pd.DataFrame(res["error_by_window_random_holdout"])
    fig = px.bar(w, x="window", y="MAPE", text_auto=".1%", title="Mean absolute % error by days before departure")
    fig.update_traces(marker_color=theme.SKY_DEEP)
    st.plotly_chart(charts.style(fig, 320, money_axis=None).update_yaxes(tickformat=".0%"), width="stretch")
    st.caption("Fares close to departure are more volatile and harder to estimate.")

st.subheader("Chronological vs random split")
rnd = res["random_split_contrast"]
st.markdown(
    f"Scoring the same model with a random 80/20 split gives MAE {ui.money(rnd['MAE'])} and R² {rnd['R2']:.3f}, "
    f"versus {ui.money(best['test']['MAE'])} / {best['test']['R2']:.3f} on the chronological test. The difference "
    "comes mostly from *which* fares are in each test set (the random set includes volatile last-minute fares), "
    "which is why the evaluation design and horizon are reported alongside every number.")

with st.expander("Error by route (chronological test, selected model)"):
    er = pd.DataFrame(res["error_by_route_class"])
    st.dataframe(er, hide_index=True, width="stretch", column_config={
        "MAE": money_fmt, "MAPE": st.column_config.NumberColumn(format="%.3f")})
st.caption(f"Generated {res['generated_at']} - Python {res['environment']['python']}, "
           f"scikit-learn {res['environment']['sklearn']}, runtime {res['runtime_seconds']} s.")
