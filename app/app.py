"""PharmaPredict Streamlit app. Run: streamlit run app/app.py"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURES, make_row  # noqa: E402

st.set_page_config(page_title="PharmaPredict", page_icon="💊", layout="wide")


@st.cache_data
def load():
    pb = ROOT / "powerbi"
    return (pd.read_csv(ROOT / "data" / "weekly_clean.csv", parse_dates=["week_start"], index_col="week_start"),
            pd.read_csv(pb / "future_forecast.csv", parse_dates=["week_start"]),
            pd.read_csv(pb / "test_predictions.csv", parse_dates=["week_start"]),
            pd.read_csv(pb / "model_metrics.csv"))


@st.cache_resource
def load_models():
    return joblib.load(ROOT / "models" / "pharmapredict_models.joblib")


wk, fut, pred, met = load()
bundle = load_models()
ATC = bundle["atc"]
codes = list(ATC)

st.title("💊 PharmaPredict")
st.caption("Medicine demand forecasting and inventory intelligence - weekly demand per ATC drug class")

with st.sidebar:
    st.header("Controls")
    code = st.selectbox("Drug class (ATC)", codes, format_func=lambda c: f"{c} - {ATC[c]}")
    horizon = st.slider("Forecast horizon (weeks)", 1, 8, 4)
    st.subheader("Inventory settings")
    lead = st.number_input("Supplier lead time (weeks)", 1, 8, 1)
    service = st.slider("Target service level", 0.80, 0.99, 0.95, 0.01)
    on_hand = st.number_input("Current stock on hand (units)", 0, 100000, 0)
    st.caption("Data: public pharmacy POS sales (Kaggle 'Pharma Sales Data', 2014-2019). Units are normalised sales counts.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Forecast & stock plan", "Model comparison", "Try your own data", "About / limits"])

with tab1:
    s = wk[code]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total units (2014-19)", f"{s.sum():,.0f}")
    c2.metric("Mean weekly units", f"{s.mean():.1f}")
    c3.metric("Last full week", f"{s.iloc[-1]:.1f}", f"{s.iloc[-1] - s.iloc[-2]:+.1f} vs prior")
    c4.metric("Share of all classes", f"{s.sum() / wk.sum().sum() * 100:.1f}%")
    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s.values, name="weekly units", line=dict(width=1))
    fig.add_scatter(x=s.index, y=s.rolling(8).mean(), name="8-week mean", line=dict(width=2.5))
    fig.update_layout(title=f"{code} weekly units", height=380, yaxis_title="units", margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    m = s.groupby(s.index.month).mean()
    st.bar_chart((m / m.mean()).rename("seasonality index (1 = avg)"))

with tab2:
    f = fut[(fut.drug == code) & (fut.horizon_weeks <= horizon)]
    s = wk[code].iloc[-26:]
    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s.values, name="history")
    fig.add_scatter(x=f.week_start, y=f.upper_95, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=f.week_start, y=f.lower_95, fill="tonexty", line=dict(width=0), name="95% interval",
                    fillcolor="rgba(231,111,81,.25)")
    fig.add_scatter(x=f.week_start, y=f.forecast, name=f"forecast ({f.model.iloc[0]})", line=dict(color="#e76f51"))
    fig.update_layout(height=380, title=f"{code}: {horizon}-week forecast", yaxis_title="units")
    st.plotly_chart(fig, width="stretch")
    resid_sd = bundle["models"][code]["residual_sd"]
    lead_f = f[f.horizon_weeks <= lead]
    exp_demand = float(lead_f.forecast.sum())
    ss = float(norm.ppf(service) * resid_sd * np.sqrt(lead))
    reorder = exp_demand + ss
    order_qty = max(reorder - on_hand, 0)
    a, b, c = st.columns(3)
    a.metric(f"Expected demand over {lead}-wk lead time", f"{exp_demand:,.0f}")
    b.metric("Safety stock", f"{ss:,.0f}")
    c.metric("Suggested order now", f"{order_qty:,.0f}",
             "stock sufficient" if order_qty == 0 else "order needed", delta_color="off")
    st.info(f"Reorder point = expected lead-time demand + safety stock = **{reorder:,.0f} units** "
            f"({service:.0%} service level, forecast error SD {resid_sd:.1f}/week from the 2019 hold-out).")
    st.dataframe(f[["week_start", "forecast", "lower_95", "upper_95"]].round({"forecast": 1, "lower_95": 1, "upper_95": 1}), hide_index=True)
    st.download_button("Download forecast CSV", f.to_csv(index=False), f"forecast_{code}.csv")

with tab3:
    st.subheader("Hold-out test results (2019 weeks, never used for tuning or selection)")
    piv = met.pivot(index="drug", columns="model", values="MAE").round(2)
    st.dataframe(piv)
    g = pred[pred.drug == code]
    sel = bundle["models"][code]["model_name"]
    models = st.multiselect("Models to plot", sorted(g.model.unique()), default=[sel, "Naive (last week)"])
    fig = go.Figure()
    a = g[g.model == sel]
    fig.add_scatter(x=a.week_start, y=a.actual, name="actual", line=dict(color="black"))
    for mm in models:
        h = g[g.model == mm]
        fig.add_scatter(x=h.week_start, y=h.predicted, name=mm)
    fig.update_layout(height=380, title=f"{code}: actual vs predicted (2019)")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Model selected for {code} on validation RMSE: **{sel}**.")

with tab4:
    st.subheader("Predict next week from your own sales")
    st.write("Enter the last 8 weekly sales totals (oldest first, comma-separated) for any medicine, and the start date of the week to predict.")
    txt = st.text_input("Last 8 weeks", ", ".join(f"{v:.0f}" for v in wk[code].iloc[-8:]))
    when = st.date_input("Week to predict (Monday)", (wk.index.max() + pd.Timedelta(weeks=1)).date())
    if st.button("Predict"):
        try:
            vals = [float(x) for x in txt.replace(";", ",").split(",") if x.strip() != ""]
            if len(vals) != 8:
                raise ValueError(f"Need exactly 8 values, got {len(vals)}.")
            if any(v < 0 or not np.isfinite(v) for v in vals):
                raise ValueError("Sales cannot be negative.")
            if max(vals) > 10 * max(wk[code].max(), 1):
                st.warning("Values are far above anything seen for this class - the model may extrapolate badly.")
            x = pd.DataFrame([make_row(vals, pd.Timestamp(when))])[FEATURES]
            yhat = max(float(bundle["models"][code]["model"].predict(x)[0]), 0)
            sd = bundle["models"][code]["residual_sd"]
            st.success(f"Predicted demand for week of {when}: **{yhat:,.1f} units** "
                       f"(approx. 95% range {max(yhat - 1.96 * sd, 0):,.0f} to {yhat + 1.96 * sd:,.0f})")
        except ValueError as e:
            st.error(f"Invalid input: {e}")

with tab5:
    st.markdown("""
**What it does:** one forecasting model per ATC drug class predicts next-week unit sales from lagged sales and calendar seasonality; a reorder point is derived from the forecast and its error.

**Limits:** results are modest for erratic classes (R03, M01AE, N05C) - treat their forecasts as guidance only. The dataset is one pharmacy's normalised POS data, so units are not directly comparable to a different pharmacy. Expiry prediction is out of scope (no expiry records). Not medical advice; supports stock planning only.
""")
