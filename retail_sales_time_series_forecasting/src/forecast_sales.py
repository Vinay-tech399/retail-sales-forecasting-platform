
import os
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(ROOT, "data", "retail_sales_data.csv")
OUT_PATH = os.path.join(ROOT, "models", "forecast_output.csv")
METRICS_PATH = os.path.join(ROOT, "models", "forecast_metrics.txt")

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    daily = df.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    daily = daily.set_index("date").asfreq("D")
    train = daily.iloc[:-90]
    test = daily.iloc[-90:]
    model = ExponentialSmoothing(train["sales"], trend="add", seasonal="add", seasonal_periods=7).fit()
    pred = model.forecast(90)
    mape = mean_absolute_percentage_error(test["sales"], pred)
    future = model.forecast(120)
    forecast = pd.DataFrame({"date": future.index, "forecast_sales": future.values})
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    forecast.to_csv(OUT_PATH, index=False)
    with open(METRICS_PATH, "w") as f:
        f.write(f"Holdout MAPE: {mape:.3%}
Model: Holt-Winters Exponential Smoothing with weekly seasonality
")
    print(f"Saved 120-day forecast. Holdout MAPE={mape:.3%}")

if __name__ == "__main__":
    main()
