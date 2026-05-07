import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

# Load data
train_df = pd.read_csv("data/train_data.csv")
valid_df = pd.read_csv("data/valid_data.csv")

# Features
feature_cols = [
    "lag_1",
    "lag_7",
    "lag_30",
    "rolling_mean_4",
    "rolling_std_4",
    "month",
    "week_of_year",
    "day_of_week",
    "is_holiday_week"
]

# Encode state
train_df = pd.get_dummies(train_df, columns=["State"], drop_first=True)
valid_df = pd.get_dummies(valid_df, columns=["State"], drop_first=True)

# Align columns
train_df, valid_df = train_df.align(valid_df, join="left", axis=1, fill_value=0)

# Add state dummy columns
all_features = [col for col in train_df.columns if col.startswith("State_")]
feature_cols.extend(all_features)

# X / y
X_train = train_df[feature_cols]
y_train = train_df["Total"]

X_valid = valid_df[feature_cols]
y_valid = valid_df["Total"]

# Model
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
preds = model.predict(X_valid)

# Metrics
rmse = np.sqrt(mean_squared_error(y_valid, preds))
mae = mean_absolute_error(y_valid, preds)
mape = np.mean(np.abs((y_valid - preds) / y_valid)) * 100

# Save model
joblib.dump(model, "models/xgboost_model.pkl")

print("XGBoost Training Complete")
print("RMSE:", rmse)
print("MAE:", mae)
print("MAPE:", mape)