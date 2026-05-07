import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import joblib

# Load processed data
df = pd.read_csv("data/processed_sales.csv")

# Convert date
df["Date"] = pd.to_datetime(df["Date"])

# Aggregate total sales weekly
prophet_df = df.groupby("Date")["Total"].sum().reset_index()

# Prophet format
prophet_df.columns = ["ds", "y"]

# Train-validation split
train_size = int(len(prophet_df) * 0.8)

train_df = prophet_df.iloc[:train_size]
valid_df = prophet_df.iloc[train_size:]

# Model
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False
)

# Train
model.fit(train_df)

# Predict validation
future = valid_df[["ds"]]
forecast = model.predict(future)

preds = forecast["yhat"].values
actuals = valid_df["y"].values

# Metrics
rmse = np.sqrt(mean_squared_error(actuals, preds))
mae = mean_absolute_error(actuals, preds)
mape = np.mean(np.abs((actuals - preds) / actuals)) * 100

# Save model
joblib.dump(model, "models/prophet_model.pkl")

print("Prophet Training Complete")
print("RMSE:", rmse)
print("MAE:", mae)
print("MAPE:", mape)