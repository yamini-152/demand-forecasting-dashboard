import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from forecast import train_and_forecast
from sklearn.metrics import mean_absolute_error

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Demand Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.big-title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: gray;
}
.kpi-card {
    background: linear-gradient(135deg, #ffffff, #f3f4f6);
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
    color: #111111;
}
.kpi-title {
    font-size: 16px;
    color: #555555;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 28px;
    font-weight: 700;
}
.footer {
    text-align: center;
    font-size: 14px;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown('<div class="big-title">📈 Demand Forecasting Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered demand prediction using Facebook Prophet</div>', unsafe_allow_html=True)
st.markdown("---")

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/sales_data.csv")
    df["ds"] = pd.to_datetime(df["ds"])
    return df

data = load_data()

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙ Forecast Controls")

forecast_days = st.sidebar.slider("Forecast Horizon (Days)", 30, 180, 90)
changepoint = st.sidebar.slider("Trend Flexibility", 0.01, 0.5, 0.05)

st.sidebar.markdown("""
**Trend Flexibility Guide**  
Low → Smooth long-term trend  
High → Reacts quickly to sudden changes
""")

# ---------------- TRAIN MODEL ----------------
model, forecast = train_and_forecast(data, forecast_days, changepoint)

# ---------------- KPI CALCULATIONS ----------------
actual = data["y"].values
predicted = forecast["yhat"][:len(data)].values
mae = mean_absolute_error(actual, predicted)

latest_actual = actual[-1]
latest_forecast_raw = forecast["yhat"].iloc[-1]

# Prevent negative forecast display
latest_forecast = max(0, latest_forecast_raw)

growth_raw = ((latest_forecast - latest_actual) / latest_actual) * 100

# Business-safe growth display
if growth_raw < -50:
    growth_display = "Declining Trend"
elif growth_raw > 200:
    growth_display = "Rapid Growth"
else:
    growth_display = f"{growth_raw:.2f}%"


# ---------------- KPI DISPLAY ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Latest Actual Sales</div>
        <div class="kpi-value">{latest_actual:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Forecasted Sales</div>
        <div class="kpi-value">{latest_forecast:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Projected Growth</div>
       <div class="kpi-value">{growth_display}</div>

    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ---------------- HISTORICAL DATA ----------------
st.subheader("📊 Historical Sales Trend")

fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(
    x=data["ds"],
    y=data["y"],
    mode="lines+markers",
    line=dict(color="#2E86C1", width=3),
    name="Historical Sales"
))
fig_hist.update_layout(template="plotly_white")
st.plotly_chart(fig_hist, width="stretch")

st.markdown("---")

# ---------------- FORECAST ----------------
st.subheader("🔮 Future Demand Forecast")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=forecast["ds"],
    y=forecast["yhat"],
    mode="lines",
    name="Forecast",
    line=dict(color="#1ABC9C", width=4)
))

fig.add_trace(go.Scatter(
    x=forecast["ds"],
    y=forecast["yhat_upper"],
    mode="lines",
    line=dict(width=0),
    showlegend=False
))

fig.add_trace(go.Scatter(
    x=forecast["ds"],
    y=forecast["yhat_lower"],
    mode="lines",
    fill="tonexty",
    fillcolor="rgba(26,188,156,0.2)",
    line=dict(width=0),
    name="Uncertainty Interval"
))

fig.update_layout(
    template="plotly_white",
    hovermode="x unified",
    xaxis_title="Date",
    yaxis_title="Sales"
)

st.plotly_chart(fig, width="stretch")

st.markdown("---")

# ---------------- TREND & SEASONALITY ----------------
st.subheader("📉 Trend & Seasonality Analysis")
st.pyplot(model.plot_components(forecast))

st.markdown("---")

# ---------------- MODEL PERFORMANCE ----------------
st.subheader("📌 Model Performance")
st.metric("Mean Absolute Error (MAE)", f"{mae:.2f}")

# ---------------- FOOTER ----------------
st.markdown('<div class="footer">Built with Streamlit • Prophet • Plotly</div>', unsafe_allow_html=True)
