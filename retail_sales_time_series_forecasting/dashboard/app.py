import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Retail Demand Observatory", page_icon="🌌", layout="wide")
ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(ROOT, "data", "retail_sales_data.csv")

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df["month"] = df.date.dt.to_period("M").dt.to_timestamp()
df["weekday"] = df.date.dt.day_name()
df["quarter"] = "Q" + df.date.dt.quarter.astype(str)
df["sales_band"] = pd.qcut(df.sales.rank(method="first"), 4, labels=["Calm", "Active", "Hot", "Supernova"])
df["revenue_per_unit"] = df.sales / df.units_sold.replace(0, np.nan)
THEME = ["#6C63FF", "#00D4FF", "#FF4B4B", "#21E6C1", "#FFD166", "#B5179E"]

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 10% 0%, #1b2350 0%, #0d1021 48%, #06070c 100%); color: #F8FAFC;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #111827 0%, #1F2937 100%); border-right: 1px solid #334155;}
div[data-testid="stMetric"] {background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.14); padding: 18px; border-radius: 18px; box-shadow: 0 10px 30px rgba(0,0,0,.25);}
.hero {padding: 22px 26px; border-radius: 24px; background: linear-gradient(135deg, rgba(0,212,255,.18), rgba(255,75,75,.12)); border: 1px solid rgba(255,255,255,.16); margin-bottom: 18px;}
.chip {display:inline-block; padding: 8px 12px; margin: 5px 6px 0 0; border-radius: 999px; background: rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.14);}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class='hero'>
<h1>🌌 Retail Sales Time-Series Forecasting Observatory</h1>
<p>Novel executive dashboard for demand forecasting, promotion lift, seasonality, category mix, and regional opportunity detection.</p>
<span class='chip'>Demand Weather Map</span><span class='chip'>Seasonality Spiral</span><span class='chip'>Promo Lift Lab</span><span class='chip'>Forecast Mission Control</span>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("🎛️ Filters")
    categories = st.multiselect("Category", sorted(df.category.unique()), default=sorted(df.category.unique()))
    regions = st.multiselect("Store region", sorted(df.store_region.unique()), default=sorted(df.store_region.unique()))
    promotions = st.multiselect("Promotion", ["No Promotion", "Promotion"], default=["No Promotion", "Promotion"])
    holidays = st.multiselect("Holiday flag", ["Non-Holiday", "Holiday"], default=["Non-Holiday", "Holiday"])
    quarters = st.multiselect("Quarter", sorted(df.quarter.unique()), default=sorted(df.quarter.unique()))
    weekdays = st.multiselect("Weekday", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], default=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    sales_bands = st.multiselect("Sales intensity", ["Calm", "Active", "Hot", "Supernova"], default=["Calm", "Active", "Hot", "Supernova"])
    min_date, max_date = df.date.min().date(), df.date.max().date()
    dr = st.date_input("Date range", (min_date, max_date))
    horizon = st.slider("Forecast horizon days", 30, 180, 90, 15)

promo_map = {"No Promotion": 0, "Promotion": 1}
holiday_map = {"Non-Holiday": 0, "Holiday": 1}
f = df[
    df.category.isin(categories)
    & df.store_region.isin(regions)
    & df.promotion.isin([promo_map[p] for p in promotions])
    & df.holiday_flag.isin([holiday_map[h] for h in holidays])
    & df.quarter.isin(quarters)
    & df.weekday.isin(weekdays)
    & df.sales_band.astype(str).isin(sales_bands)
].copy()
if len(dr) == 2:
    f = f[f.date.between(pd.Timestamp(dr[0]), pd.Timestamp(dr[1]))]

if f.empty:
    st.warning("No sales records match the selected filters. Select more options in the sidebar.")
    st.stop()

daily = f.groupby("date", as_index=False).agg(sales=("sales", "sum"), units=("units_sold", "sum"), promotion=("promotion", "mean"), holiday=("holiday_flag", "max"))
monthly = f.groupby("month", as_index=False).agg(sales=("sales", "sum"), units=("units_sold", "sum"))

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total sales", f"${f.sales.sum():,.0f}")
k2.metric("Units sold", f"{f.units_sold.sum():,}")
k3.metric("Avg daily sales", f"${daily.sales.mean():,.0f}")
k4.metric("Promo share", f"{f.promotion.mean()*100:.1f}%")
k5.metric("Revenue / unit", f"${f.revenue_per_unit.mean():,.2f}")

series = daily.set_index("date").asfreq("D")["sales"].fillna(0)
forecast_df = pd.DataFrame()
if len(series) > 60:
    model = ExponentialSmoothing(series, trend="add", seasonal="add", seasonal_periods=7).fit(optimized=True)
    forecast = model.forecast(horizon)
    resid = series - model.fittedvalues
    band = max(1.96 * resid.std(), 0)
    forecast_df = pd.DataFrame({"date": forecast.index, "forecast": forecast.values, "lower": forecast.values - band, "upper": forecast.values + band})

st.subheader("🚀 Forecast Mission Control")
fig = go.Figure()
fig.add_trace(go.Scatter(x=daily.date, y=daily.sales, mode="lines", name="Actual sales"))
if not forecast_df.empty:
    fig.add_trace(go.Scatter(x=forecast_df.date, y=forecast_df.forecast, mode="lines", name="Forecast"))
    fig.add_trace(go.Scatter(x=forecast_df.date, y=forecast_df.upper, mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=forecast_df.date, y=forecast_df.lower, mode="lines", fill="tonexty", name="Confidence zone", line=dict(width=0)))
fig.update_layout(height=540, xaxis_title="Date", yaxis_title="Sales", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.03)")
st.plotly_chart(fig, use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    st.subheader("🌀 Novel View 1: Seasonality Spiral")
    spiral = daily.copy()
    spiral["day_of_year"] = spiral.date.dt.dayofyear
    spiral["month_name"] = spiral.date.dt.month_name()
    fig = px.scatter_polar(
        spiral,
        r="sales",
        theta=spiral["day_of_year"] * 360 / 366,
        color="month_name",
        size="units",
        title="Calendar demand spiral: angle = day of year, radius = sales",
        color_discrete_sequence=THEME,
    )
    fig.update_layout(height=480, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    st.subheader("🌦️ Novel View 2: Demand Weather Map")
    weather = f.groupby(["store_region", "category"], as_index=False).agg(sales=("sales", "sum"), promo=("promotion", "mean"), units=("units_sold", "sum"))
    fig = px.scatter(
        weather,
        x="promo",
        y="sales",
        size="units",
        color="category",
        facet_col="store_region",
        facet_col_wrap=2,
        title="Regional demand weather: promo intensity vs sales storms",
        labels={"promo": "Promotion intensity", "sales": "Sales"},
        color_discrete_sequence=THEME,
    )
    fig.update_layout(height=480, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    st.subheader("🔥 Weekday × Category Heatmap")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    heat = f.pivot_table(index="category", columns="weekday", values="sales", aggfunc="mean").reindex(columns=order)
    fig = px.imshow(heat, text_auto=".0f", aspect="auto", title="Average sales intensity", labels=dict(color="Avg sales"), color_continuous_scale="Turbo")
    fig.update_layout(height=430, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
with c4:
    st.subheader("🧪 Promo Lift Lab")
    promo = f.groupby(["category", "promotion"], as_index=False)["sales"].mean()
    promo["promotion"] = promo["promotion"].map({0: "No Promotion", 1: "Promotion"})
    fig = px.bar(promo, x="category", y="sales", color="promotion", barmode="group", text="sales", title="Average sales with and without promotion", color_discrete_sequence=THEME)
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(height=430, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

c5, c6 = st.columns(2)
with c5:
    st.subheader("🌞 Category Mix Sunburst")
    fig = px.sunburst(f, path=["store_region", "category", "sales_band"], values="sales", color="units_sold", color_continuous_scale="Viridis", title="Revenue hierarchy by region, category, intensity")
    fig.update_layout(height=440, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
with c6:
    st.subheader("📈 Monthly Momentum Waterfall")
    mom = monthly.sort_values("month").tail(12).copy()
    mom["change"] = mom.sales.diff().fillna(mom.sales.iloc[0])
    fig = go.Figure(go.Waterfall(x=mom.month.dt.strftime("%b %Y"), y=mom.change, measure=["relative"] * len(mom), text=[f"${v:,.0f}" for v in mom.change]))
    fig.update_layout(title="Last 12 months revenue movement", height=440, yaxis_title="Sales change", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("📋 Forecast & Sales Control Table")
if not forecast_df.empty:
    out = forecast_df.copy()
    out["date"] = out["date"].dt.date
    st.dataframe(out.head(30), use_container_width=True, hide_index=True)
else:
    st.dataframe(monthly.tail(18), use_container_width=True, hide_index=True)
