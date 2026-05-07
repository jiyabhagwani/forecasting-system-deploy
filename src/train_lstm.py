import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# Load processed data
df = pd.read_csv("data/processed_sales.csv")

# Aggregate weekly total sales
ts = df.groupby("Date")["Total"].sum().values.reshape(-1, 1)

# Scale data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(ts)

# Sequence length
sequence_length = 8

X = []
y = []

# Create sequences
for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

# Train-validation split
train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_valid = X[train_size:]

y_train = y[:train_size]
y_valid = y[train_size:]

# Build model
model = Sequential()
model.add(LSTM(64, activation="relu", input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dense(1))

# Compile
model.compile(optimizer="adam", loss="mse")

# Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# Train
model.fit(
    X_train,
    y_train,
    validation_data=(X_valid, y_valid),
    epochs=30,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# Predict
preds = model.predict(X_valid)

# Reverse scaling
preds = scaler.inverse_transform(preds)
y_valid_actual = scaler.inverse_transform(y_valid)

# Metrics
rmse = np.sqrt(mean_squared_error(y_valid_actual, preds))
mae = mean_absolute_error(y_valid_actual, preds)
mape = np.mean(np.abs((y_valid_actual - preds) / y_valid_actual)) * 100

# Save model
model.save("models/lstm_model.h5")

print("LSTM Training Complete")
print("RMSE:", rmse)
print("MAE:", mae)
print("MAPE:", mape)