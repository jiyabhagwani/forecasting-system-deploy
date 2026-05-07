import pandas as pd
import holidays

# Load processed data
df = pd.read_csv("data/processed_sales.csv")

# Convert date
df["Date"] = pd.to_datetime(df["Date"])

# US holidays
us_holidays = holidays.US()

# Sort properly
df = df.sort_values(["State", "Date"])

feature_data = []

# State-wise feature engineering
for state in df["State"].unique():
    state_df = df[df["State"] == state].copy()

    # Lag features
    state_df["lag_1"] = state_df["Total"].shift(1)
    state_df["lag_7"] = state_df["Total"].shift(7)
    state_df["lag_30"] = state_df["Total"].shift(30)

    # Rolling stats
    state_df["rolling_mean_4"] = state_df["Total"].rolling(window=4).mean()
    state_df["rolling_std_4"] = state_df["Total"].rolling(window=4).std()

    # Date features
    state_df["month"] = state_df["Date"].dt.month
    state_df["week_of_year"] = state_df["Date"].dt.isocalendar().week.astype(int)
    state_df["day_of_week"] = state_df["Date"].dt.dayofweek

    # Holiday flag
    state_df["is_holiday_week"] = state_df["Date"].apply(
        lambda x: 1 if x in us_holidays else 0
    )

    feature_data.append(state_df)

# Combine
final_features = pd.concat(feature_data, ignore_index=True)

# Drop rows with lag nulls
final_features = final_features.dropna()

# Time-series split (no leakage)
train_size = int(len(final_features) * 0.8)

train_df = final_features.iloc[:train_size]
valid_df = final_features.iloc[train_size:]

# Save
train_df.to_csv("data/train_data.csv", index=False)
valid_df.to_csv("data/valid_data.csv", index=False)
final_features.to_csv("data/featured_sales.csv", index=False)

print("Feature engineering complete.")
print("Train Shape:", train_df.shape)
print("Validation Shape:", valid_df.shape)
print("Features:", final_features.columns.tolist())