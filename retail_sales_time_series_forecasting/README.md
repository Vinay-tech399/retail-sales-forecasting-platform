
# Retail Sales Time-Series Forecasting

A complete retail analytics and forecasting portfolio project with synthetic daily transaction data, SQL analysis, time-series model training, and a professional Streamlit dashboard.

## Business Goal
Analyze historical sales performance, understand category and promotion trends, and forecast future demand for inventory and revenue planning.

## Project Structure
```text
retail_sales_time_series_forecasting/
├── data/retail_sales_data.csv
├── src/forecast_sales.py
├── src/retail_sales_queries.sql
├── dashboard/app.py
├── models/
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python src/forecast_sales.py
streamlit run dashboard/app.py
```

## Dashboard Pages / Visuals
- Executive KPI cards: total sales, units sold, average daily sales, promotion share
- Actual sales trend with 90-day forecast and confidence interval
- Category revenue treemap
- Sales by region and category
- Average sales by day of week
- Promotion impact chart
- Monthly revenue table

## Forecasting
The model uses Holt-Winters Exponential Smoothing with weekly seasonality. It exports a 120-day forecast and holdout MAPE under `models/`.
