import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import joblib

# 1. Load dataset
df = pd.read_csv("TCS_Stock.csv")   # Your TCS stock data file

# Use only Close Price
data = df["Close"].values.reshape(-1, 1)

# 2. Scale data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# 3. Create training sequences
X = []
y = []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

# 4. Build LSTM model
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(60, 1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

# 5. Train model
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split],y[split:]
model.fit(X_train, y_train, epochs=10, batch_size=32)
predicted_prices = model.predict(X_test)
actual_prices = y_test


# Create dataset for dashboard
output_df = pd.DataFrame()
output_df["Date"] = df["Date"].iloc[-len(actual_prices):]
output_df["Actual Price"] = actual_prices.flatten()
output_df["Predicted Price"] = predicted_prices.flatten()

# Save CSV
output_df.to_csv("tcs_actual_vs_predicted.csv", index=False)
print("📌 Dataset saved successfully: tcs_actual_vs_predicted.csv")

# 6. Save model + scaler
model.save("tcs_lstm_model.h5")
joblib.dump(scaler, "tcs_scaler.pkl")
np.save("last_60_days.npy",scaled_data[-60:])

print("Model trained and saved successfully!")
