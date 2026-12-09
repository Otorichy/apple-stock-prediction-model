
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="OTOTECH Apple Stock Predictor", layout="wide")

st.title("Apple Stock Price Prediction")
st.write("A machine learning application built by OTOTECH.")

# Load datasets
stock_price_df = pd.read_csv("stock.csv")
stock_vol_df = pd.read_csv("stock_volume.csv")

# Prepare Apple stock data
data = pd.DataFrame({
    "date": stock_price_df["Date"],
    "close": stock_price_df["AAPL"],
    "vol": stock_vol_df["AAPL"]
})

data["Target"] = data["close"].shift(-1)
data.dropna(inplace=True)

# Features and target
X = data[["close", "vol"]].values
y = data[["Target"]].values

# Chronological split
split_index = int(len(data) * 0.65)

X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# Scale using training data only
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train_scaled)

# Predict
predictions_scaled = model.predict(X_test_scaled)
predictions = scaler_y.inverse_transform(predictions_scaled)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{mae:.2f}")
col2.metric("RMSE", f"{rmse:.2f}")
col3.metric("R² Score", f"{r2:.4f}")

# Historical price chart
st.subheader("Apple Historical Closing Prices")

chart_data = data.copy()
chart_data["date"] = pd.to_datetime(chart_data["date"])
st.line_chart(chart_data.set_index("date")["close"])

# Actual vs predicted
st.subheader("Actual vs Predicted Prices")

comparison = pd.DataFrame({
    "Actual Price": y_test.flatten(),
    "Predicted Price": predictions.flatten()
})

st.line_chart(comparison)

# User prediction
st.subheader("Predict the Next Closing Price")

latest_close = float(data["close"].iloc[-1])
latest_volume = float(data["vol"].iloc[-1])

close_input = st.number_input(
    "Current closing price",
    min_value=0.0,
    value=latest_close
)

volume_input = st.number_input(
    "Trading volume",
    min_value=0.0,
    value=latest_volume
)

if st.button("Predict Next Closing Price"):
    new_data = np.array([[close_input, volume_input]])
    new_data_scaled = scaler_X.transform(new_data)
    result_scaled = model.predict(new_data_scaled)
    result = scaler_y.inverse_transform(result_scaled)

    st.success(f"Predicted next closing price: ${result[0][0]:.2f}")

st.caption(
    "Built with Python, Pandas, Scikit-learn and Streamlit | OTOTECH"
)
