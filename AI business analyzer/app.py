import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="AI Business Dashboard", layout="wide")

# ---------- CUSTOM UI ----------
st.markdown("""
<style>
body {
    background-color: #0E1117;
}
.metric-card {
    background: linear-gradient(135deg, #1f2937, #111827);
    padding: 20px;
    border-radius: 15px;
    color: white;
    text-align: center;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.3);
}
h1, h2, h3 {
    color: #E5E7EB;
}
</style>
""", unsafe_allow_html=True)

st.title("🚀 AI Business Analytics Dashboard")

# ---------- SIDEBAR ----------
st.sidebar.title("📊 Dashboard Menu")

section = st.sidebar.radio(
    "Navigate",
    ["Overview", "Region Analysis", "Prediction"]
)

# ---------- FILE UPLOAD ----------
file = st.file_uploader("Upload Business Data", type=["csv"])

if file:
    try:
        df = pd.read_csv(file)
        st.success("✅ File loaded successfully")
    except:
        st.error("❌ Error loading file")
        st.stop()

    # ---------- CLEAN DATA ----------
    df.columns = df.columns.str.strip()

    if "Date" not in df.columns or "Sales" not in df.columns:
        st.error("❌ Dataset must contain 'Date' and 'Sales'")
        st.stop()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")

    if "Profit" in df.columns:
        df["Profit"] = pd.to_numeric(df["Profit"], errors="coerce")

    df = df.dropna()

    # ---------- KPI ----------
    total_sales = df["Sales"].sum()
    total_profit = df["Profit"].sum() if "Profit" in df.columns else 0

    col1, col2 = st.columns(2)

    col1.markdown(f"""
    <div class="metric-card">
    <h3>Total Sales</h3>
    <h1>${round(total_sales,2)}</h1>
    </div>
    """, unsafe_allow_html=True)

    col2.markdown(f"""
    <div class="metric-card">
    <h3>Total Profit</h3>
    <h1>${round(total_profit,2)}</h1>
    </div>
    """, unsafe_allow_html=True)

    # ---------- OVERVIEW ----------
    if section == "Overview":

        st.subheader("📈 Sales Trend")

        trend = df.groupby("Date")["Sales"].sum().reset_index()

        fig = px.line(trend, x="Date", y="Sales", markers=True)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("🤖 Insights")

        best_day = df.loc[df["Sales"].idxmax()]
        worst_day = df.loc[df["Sales"].idxmin()]

        st.success(f"📈 Highest sales on {best_day['Date'].date()} = ${best_day['Sales']}")
        st.error(f"📉 Lowest sales on {worst_day['Date'].date()} = ${worst_day['Sales']}")

    # ---------- REGION ----------
    elif section == "Region Analysis":

        if "Region" in df.columns:
            st.subheader("🌍 Region Performance")

            region_data = df.groupby("Region")["Sales"].sum().reset_index()

            fig2 = px.bar(region_data, x="Region", y="Sales", color="Region")
            st.plotly_chart(fig2, use_container_width=True)

            top_region = df.groupby("Region")["Sales"].sum().idxmax()
            st.info(f"🏆 Top Region: {top_region}")
        else:
            st.warning("No Region column found")

    # ---------- PREDICTION ----------
    elif section == "Prediction":

        st.subheader("🔮 Sales Prediction")

        df = df.sort_values("Date")
        df["time_index"] = np.arange(len(df))

        X = df[["time_index"]]
        y = df["Sales"]

        model = LinearRegression()
        model.fit(X, y)

        future_index = np.arange(len(df), len(df) + 5).reshape(-1, 1)
        predictions = model.predict(future_index)

        future_dates = pd.date_range(start=df["Date"].max(), periods=5)

        pred_df = pd.DataFrame({
            "Date": future_dates,
            "Predicted Sales": predictions
        })

        fig3 = px.line(pred_df, x="Date", y="Predicted Sales", markers=True)
        st.plotly_chart(fig3, use_container_width=True)

    # ---------- DOWNLOAD ----------
    st.subheader("📥 Download Data")

    csv = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        "Download Report",
        csv,
        "report.csv",
        "text/csv"
    )

else:
    st.info("Upload your dataset to start")