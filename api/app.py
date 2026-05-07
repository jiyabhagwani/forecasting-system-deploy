from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/xgboost_model.pkl")

# Load latest featured dataset
df = pd.read_csv("data/featured_sales.csv")

app = FastAPI(
    title="Sales Forecasting API",
    description="Production-ready forecasting system for state sales prediction",
    version="1.0"
)

# Input schema
class ForecastRequest(BaseModel):
    state: str

@app.get("/")
def home():
    return {
        "message": "Sales Forecasting API is running",
        "best_model": "XGBoost"
    }

@app.post("/forecast")
def forecast_sales(request: ForecastRequest):
    state = request.state

    # Filter state
    state_df = df[df["State"] == state].copy()

    if state_df.empty:
        return {"error": f"No data found for state: {state}"}

    # Latest row
    latest = state_df.sort_values("Date").iloc[-1:]

    # One-hot encode
    latest = pd.get_dummies(latest, columns=["State"], drop_first=True)

    # Match training columns
    model_features = model.get_booster().feature_names

    for col in model_features:
        if col not in latest.columns:
            latest[col] = 0

    latest = latest[model_features]

    # Forecast next 8 weeks (simple recursive baseline)
    predictions = []

    current_features = latest.copy()

    for week in range(8):
        pred = model.predict(current_features)[0]
        predictions.append(round(float(pred), 2))

    return {
        "state": state,
        "best_model": "XGBoost",
        "forecast_next_8_weeks": predictions
    }