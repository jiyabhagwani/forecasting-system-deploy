import pandas as pd
import numpy as np
import joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Load processed data
df = pd.read_csv("data/processed_sales.csv")

# Convert date
df["Date"] = pd.to_datetime(df["Date"])

# Aggregate total weekly sales
ts = df.groupby("Date")["Total"].sum()

# Train-validation split
train_size = int(len(ts) * 0.8)

train = ts.iloc[:train_size]
valid = ts.iloc[train_size:]

# SARIMA model
model = SARIMAX(
    train,
    order=(1,1,1),
    seasonal_order=(1,1,1,52),
    enforce_stationarity=False,
    enforce_invertibility=False
)

# Fit
results = model.fit(disp=False)

# Forecast
preds = results.forecast(steps=len(valid))

# Metrics
rmse = np.sqrt(mean_squared_error(valid, preds))
mae = mean_absolute_error(valid, preds)
mape = np.mean(np.abs((valid - preds) / valid)) * 100

# Save
joblib.dump(results, "models/arima_model.pkl")

print("ARIMA/SARIMA Training Complete")
print("RMSE:", rmse)
print("MAE:", mae)
print("MAPE:", mape)