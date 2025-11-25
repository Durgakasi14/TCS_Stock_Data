import tensorflow as tf
from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model and scaler
model = load_model("tcs_lstm_model.h5",compile=False)
scaler = joblib.load("tcs_scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get user input
        today_price = float(request.form["today_price"])
        last_60=np.load("last_60_days.npy")
        new_scaled=scaler.transform([[today_price]])
        last_60=list(last_60)
        last_60.append(new_scaled[0])
        last_60=last_60[-60:]
        data_input=np.array(last_60).reshape(1,60,1)
        # Scale today price
        
        # Reshape for LSTM (1 sample, 1 timestep, 1 feature)
        

        # Predict next day (scaled)
        predicted_scaled = model.predict(data_input)

        # Inverse transform to actual price
        predicted_price = scaler.inverse_transform(predicted_scaled)[0][0]

        # Calculate change
        change_amount = predicted_price - today_price
        percent_change = (change_amount / today_price) * 100

        # Trend
        trend = "UP" if change_amount > 0 else "DOWN" if change_amount < 0 else "NO CHANGE"

        return render_template(
            "index.html",
            today=today_price,
            predicted=round(predicted_price, 2),
            change=round(change_amount, 2),
            percent=round(percent_change, 2),
            trend=trend
        )

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)

