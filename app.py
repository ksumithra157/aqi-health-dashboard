import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401
import streamlit as st

try:
    from src.features import (
        BASE_FEATURE_COLS,
        add_features,
        add_target_calendar_features,
        load_and_clean,
    )
    from src.health_risk import get_cpcb_category, get_health_risks
except ModuleNotFoundError:
    from features import (
        BASE_FEATURE_COLS,
        add_features,
        add_target_calendar_features,
        load_and_clean,
    )
    from health_risk import get_cpcb_category, get_health_risks

DATA_PATH = "data/air_quality.csv" if os.path.exists("data/air_quality.csv") else "air_quality.csv"
MODEL_PATH = "models/artifacts.joblib" if os.path.exists("models/artifacts.joblib") else "artifacts.joblib"
METRICS_PATH = "models/metrics.json" if os.path.exists("models/metrics.json") else "metrics.json"

st.set_page_config(
    page_title="India AQI Forecast & Health Risk Dashboard",
    page_icon="🌫️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        return None, None
    artifacts = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
    return artifacts, metrics


@st.cache_data
def load_dataset(_city_to_code):
    df = load_and_clean(DATA_PATH)
    df = add_features(df, _city_to_code)
    return df


def make_forecast(city_df: pd.DataFrame, artifacts: dict, horizon: int) -> pd.DataFrame:
    last_row = city_df.iloc[[-1]]
    last_date = last_row["date"].iloc[0]
    rows = []
    for h in range(1, horizon + 1):
        Xh = add_target_calendar_features(last_row[BASE_FEATURE_COLS], last_row["date"], horizon=h)
        pred_aqi = float(np.clip(artifacts["aqi_models"][h].predict(Xh)[0], 0, 500))
        pred_pm25 = float(max(0.0, artifacts["pm25_models"][h].predict(Xh)[0]))
        cat = get_cpcb_category(pred_aqi)
        rows.append({
            "date": last_date + pd.Timedelta(days=h),
            "day": f"Day +{h}",
            "pred_aqi": round(pred_aqi, 1),
            "pred_pm25": round(pred_pm25, 1),
            "category": cat["category"],
            "color": cat["color"],
        })
    return pd.DataFrame(rows)


artifacts, metrics = load_artifacts()
if artifacts is None:
    st.error("Models not found! Make sure `artifacts.joblib` and `metrics.json` are uploaded.")
    st.stop()

df = load_dataset(artifacts["city_to_code"])
cities = artifacts["cities"]

# Sidebar
st.sidebar.title("Controls")
default_city = "Delhi" if "Delhi" in cities else cities[0]
selected_city = st.sidebar.selectbox("Select City", cities, index=cities.index(default_city))
horizon = st.sidebar.slider("Forecast Horizon (Days)", min_value=1, max_value=7, value=7)

preferred_defaults = [c for c in ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru", "Hyderabad", "Lucknow", "Kanpur"] if c in cities]
compare_cities = st.sidebar.multiselect(
    "Cities to Compare",
    options=cities,
    default=preferred_defaults[:6] if preferred_defaults else cities[:5],
)

st.sidebar.markdown("---")
st.sidebar.caption(f"Model: **{artifacts['engine']}**")
st.sidebar.caption(f"Data up to: **{df['date'].max().date()}**")

# Header
st.title("India Air Quality Forecast & Health Risk Dashboard")
st.caption("CPCB-based 1–7 day AQI & PM2.5 forecasting with tailored health advisories")

city_df = df[df["city"] == selected_city].sort_values("date").copy()
latest = city_df.iloc[-1]
forecast_df = make_forecast(city_df, artifacts, horizon)

tab1, tab2, tab3, tab4 = st.tabs([
    "Forecast & Health Risk",
    "Historical Trends",
    "City Comparison",
    "Model Performance",
])

# ---------------- TAB 1: FORECAST & HEALTH RISK ----------------
with tab1:
    cur_aqi = float(latest["india_aqi"])
    cur_info = get_cpcb_category(cur_aqi)
    tmr_aqi = float(forecast_df.iloc[0]["pred_aqi"])
    avg_fc_aqi = float(forecast_df["pred_aqi"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Latest AQI ({latest['date'].strftime('%d %b %Y')})", f"{cur_aqi:.0f}", cur_info["category"])
    c2.metric("Tomorrow Forecast (Day +1)", f"{tmr_aqi:.0f}", f"{tmr_aqi - cur_aqi:+.1f} vs latest", delta_color="inverse")
    c3.metric(f"{horizon}-Day Avg Forecast", f"{avg_fc_aqi:.0f}", get_cpcb_category(avg_fc_aqi)["category"])
    c4.metric("Latest PM2.5 Mean", f"{latest['pm2_5_mean']:.1f} µg/m³", f"Dominant: {latest.get('dominant_pollutant', 'N/A')}")

    st.subheader(f"Health Risk Advisory for {selected_city} (Day +1 Predicted AQI: {tmr_aqi:.0f})")
    risks = get_health_risks(tmr_aqi)
    cols = st.columns(3)
    for col, (group_name, g_info) in zip(cols, risks["groups"].items()):
        col.markdown(
            f"""
            <div style="border-left: 6px solid {g_info['color']}; background: {risks['bg']};
                        padding: 14px 16px; border-radius: 8px; color: #1f2937;">
                <div style="font-size: 0.85rem; font-weight: 600; opacity: 0.8;">{group_name}</div>
                <div style="font-size: 1.25rem; font-weight: 700; color: {g_info['color']}; margin: 4px 0;">
                    {g_info['level']}
                </div>
                <div style="font-size: 0.9rem;">{g_info['advice']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader(f"Recent 30 Days & Next {horizon}-Day Forecast ({selected_city})")
    recent = city_df.tail(30)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent["date"], y=recent["india_aqi"], mode="lines+markers",
                             name="Actual AQI", line=dict(color="#2563eb", width=2.5)))
    bridge_x = [recent["date"].iloc[-1]] + forecast_df["date"].tolist()
    bridge_y = [cur_aqi] + forecast_df["pred_aqi"].tolist()
    fig.add_trace(go.Scatter(x=bridge_x, y=bridge_y, mode="lines+markers",
                             name="Predicted AQI", line=dict(color="#e11d48", width=2.5, dash="dash"),
                             marker=dict(size=8)))

    for y_val, label, color in [(100, "Satisfactory", "#9acd32"), (200, "Moderate", "#f1c40f"),
                                (300, "Poor", "#e67e22"), (400, "Very Poor", "#e74c3c")]:
        fig.add_hline(y=y_val, line_dash="dot", line_color=color, annotation_text=label, annotation_position="top left")

    fig.update_layout(height=420, xaxis_title="Date", yaxis_title="Indian AQI", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        forecast_df[["day", "date", "pred_aqi", "pred_pm25", "category"]].rename(columns={
            "day": "Horizon", "date": "Forecast Date", "pred_aqi": "Predicted AQI",
            "pred_pm25": "Predicted PM2.5 (µg/m³)", "category": "CPCB Category",
        }),
        hide_index=True,
        width="stretch",
    )

# ---------------- TAB 2: HISTORICAL TRENDS ----------------
with tab2:
    metric_choice = st.radio("Select Metric", ["india_aqi", "pm2_5_mean", "pm10_mean"], horizontal=True)
    fig_hist = px.line(city_df, x="date", y=metric_choice, title=f"{selected_city} — Historical {metric_choice}")
    fig_hist.update_layout(height=380)
    st.plotly_chart(fig_hist, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        monthly = city_df.groupby("month", as_index=False)["india_aqi"].mean()
        fig_m = px.bar(monthly, x="month", y="india_aqi", title=f"{selected_city} — Avg AQI by Month",
                       color="india_aqi", color_continuous_scale="YlOrRd")
        st.plotly_chart(fig_m, width="stretch")
    with col_b:
        seasonal = city_df.groupby("season", as_index=False)["india_aqi"].mean()
        order = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
        seasonal["season"] = pd.Categorical(seasonal["season"], categories=order, ordered=True)
        seasonal = seasonal.sort_values("season")
        fig_s = px.bar(seasonal, x="season", y="india_aqi", title=f"{selected_city} — Avg AQI by Season",
                       color="india_aqi", color_continuous_scale="OrRd")
        st.plotly_chart(fig_s, width="stretch")

    severe_days = int((city_df["india_aqi"] > 300).sum())
    very_severe_days = int((city_df["india_aqi"] > 400).sum())
    st.info(f"**{selected_city} Pollution Summary:** {severe_days} days with AQI > 300 (Very Poor/Severe), including {very_severe_days} days with AQI > 400 (Severe).")

# ---------------- TAB 3: CITY COMPARISON ----------------
with tab3:
    if not compare_cities:
        st.warning("Select at least one city in the sidebar to compare.")
    else:
        comp_df = df[df["city"].isin(compare_cities)]
        summary = comp_df.groupby("city", as_index=False).agg(
            Avg_AQI=("india_aqi", "mean"),
            Avg_PM25=("pm2_5_mean", "mean"),
            Severe_Days=("india_aqi", lambda s: (s > 300).sum()),
        ).sort_values("Avg_AQI", ascending=False)

        col1, col2 = st.columns(2)
        with col1:
            fig_c1 = px.bar(summary, x="city", y="Avg_AQI", color="Avg_AQI",
                            color_continuous_scale="YlOrRd", title="Average Indian AQI")
            st.plotly_chart(fig_c1, width="stretch")
        with col2:
            fig_c2 = px.bar(summary, x="city", y="Severe_Days", color="Severe_Days",
                            color_continuous_scale="Reds", title="Days with AQI > 300")
            st.plotly_chart(fig_c2, width="stretch")

        st.dataframe(summary.round(1), hide_index=True, width="stretch")

# ---------------- TAB 4: MODEL PERFORMANCE ----------------
with tab4:
    st.caption(f"Chronological Test Split: data from **{metrics['split_date']}** onward (no random shuffling)")

    st.subheader("Day-1 (Next-Day AQI) Model Comparison")
    comp_models = pd.DataFrame(metrics["day1_comparison"]).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(comp_models, hide_index=True, width="stretch")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.subheader("Forecast Accuracy by Horizon (AQI)")
        h_df = pd.DataFrame(metrics["horizon_aqi"]).T.reset_index().rename(columns={"index": "Horizon"})
        fig_h = px.line(h_df, x="Horizon", y=["MAE", "RMSE"], markers=True, title="AQI Error by Forecast Day")
        st.plotly_chart(fig_h, width="stretch")
        st.dataframe(h_df, hide_index=True, width="stretch")

    with col_p2:
        st.subheader("Day-1 Performance by Season")
        s_df = pd.DataFrame(metrics["seasonal_day1"]).T.reset_index().rename(columns={"index": "Season"})
        fig_se = px.bar(s_df, x="Season", y="MAE", color="MAE", color_continuous_scale="OrRd", title="MAE by Season")
        st.plotly_chart(fig_se, width="stretch")
        st.dataframe(s_df, hide_index=True, width="stretch")
