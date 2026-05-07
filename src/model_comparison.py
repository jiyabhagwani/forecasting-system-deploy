import pandas as pd

# Model metrics
results = [
    {
        "Model": "XGBoost",
        "RMSE": 31544551.86672298,
        "MAE": 10118235.525793629,
        "MAPE": 4.2788842322948275
    },
    {
        "Model": "Prophet",
        "RMSE": 4434976297.7851095,
        "MAE": 2970331218.2278066,
        "MAPE": 26.111966499773985
    },
    {
        "Model": "ARIMA/SARIMA",
        "RMSE": 4153548700.750248,
        "MAE": 2672330023.6463704,
        "MAPE": 23.91592131087648
    },
    {
        "Model": "LSTM",
        "RMSE": 1590756809.12138,
        "MAE": 708413815.0050277,
        "MAPE": 7.185483699670744
    }
]

# Create DataFrame
df = pd.DataFrame(results)

# Sort by best MAPE
df = df.sort_values("MAPE")

# Save
df.to_csv("outputs/model_comparison.csv", index=False)

# Best model
best_model = df.iloc[0]

print("Model Comparison Complete")
print(df)

print("\nBest Model Selected Automatically:")
print(best_model)