# robust_streamlit_with_csv_fallback.py
import io
import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime

st.set_page_config(page_title="Stock Predictor — Robust CSV / YF", layout="wide")

DEFAULT_MODEL_PATH = r"C:\Users\roy_t\OneDrive\Desktop\New folder (2)\Stock Predictions Model.keras"
DEFAULT_SYMBOL = "GOOG"
DEFAULT_START = "2012-01-01"
DEFAULT_END = "2022-12-31"
DEFAULT_LOOKBACK = 100

def safe_load_model(path_or_bytes):
    """
    Load a Keras model from a filesystem path or raw bytes (uploaded file).
    Returns (model, error_message_or_None).
    """
    try:
        if path_or_bytes is None:
            return None, "No model input provided."
        if isinstance(path_or_bytes, (bytes, bytearray)):
            buf = io.BytesIO(path_or_bytes)
            model = load_model(buf)
        else:
            model = load_model(path_or_bytes)
        return model, None
    except Exception as e:
        return None, str(e)

@st.cache_data
def download_data_yf(symbol: str, start: str, end: str) -> pd.DataFrame:
    try:
        df = yf.download(symbol, start=start, end=end, progress=False)
        if not df.empty:
            df = df.sort_index()
        return df
    except Exception:
        return pd.DataFrame()

def detect_price_column(df: pd.DataFrame) -> str:
    """
    Return column name to use as 'Close' price:
    - Prefer 'Close' if present
    - Else pick the numeric column with the most non-null values
    """
    if "Close" in df.columns:
        return "Close"
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return None
    counts = {c: df[c].notna().sum() for c in numeric_cols}
    best = max(counts, key=counts.get)
    return best

def load_csv(path_or_bytes):
    """
    Load CSV from a path or raw bytes. Tries a default read, then a parse_dates retry.
    """
    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            df = pd.read_csv(io.BytesIO(path_or_bytes))
        else:
            df = pd.read_csv(path_or_bytes)
        return df
    except Exception:
        try:
            if isinstance(path_or_bytes, (bytes, bytearray)):
                df = pd.read_csv(io.BytesIO(path_or_bytes), parse_dates=True)
            else:
                df = pd.read_csv(path_or_bytes, parse_dates=True)
            return df
        except Exception as e:
            raise e

# --- UI ---
st.title("📈 Stock Predictor — Robust CSV / Yahoo")

col1, col2 = st.columns([2, 1])
with col1:
    symbol = st.text_input("Stock symbol (for yfinance)", DEFAULT_SYMBOL)
    start_str = st.text_input("Start date (YYYY-MM-DD)", DEFAULT_START)
    end_str = st.text_input("End date (YYYY-MM-DD)", DEFAULT_END)
    lookback = st.number_input("Lookback (timesteps)", min_value=2, max_value=1000, value=DEFAULT_LOOKBACK)
    st.markdown("---")
    st.write("Model input")
    upload_model = st.file_uploader("Upload Keras model (.keras/.h5). If left empty the default path will be used.", type=["keras","h5","hdf5"])
    model_path_text = st.text_input("Or model path (leave blank to use uploaded file)", value=DEFAULT_MODEL_PATH)
    st.markdown("---")
    st.write("Data input options")
    csv_upload = st.file_uploader("Upload a CSV of historical prices (optional). If provided it takes precedence over yfinance.", type=["csv"])
    local_csv_path = st.text_input("Or local CSV path (optional)", value="")
    st.markdown("---")
    st.write("Visualization")
    show_ma = st.checkbox("Show moving averages (MA100 & MA200)", value=True)
    # If user wants to wait for a run they press Run
    run_button = st.button("Run")

with col2:
    st.write("Quick checks:")
    st.write("- CSV with column named 'Close' will be used automatically.")
    st.write("- If there's no 'Close', the app will pick the best numeric column.")
    st.write("- Date column will be parsed if present.")
    st.write("- You can also download from yfinance directly using the symbol + dates.")

if not run_button:
    st.info("Configure inputs and press **Run**.")
    st.stop()

# --- Validate dates ---
try:
    start_parsed = datetime.strptime(start_str.strip(), "%Y-%m-%d")
    end_parsed = datetime.strptime(end_str.strip(), "%Y-%m-%d")
except Exception:
    st.error("Invalid date format. Please use YYYY-MM-DD.")
    st.stop()
if start_parsed >= end_parsed:
    st.error("Start date must be before end date.")
    st.stop()

# --- Load model ---
model = None
if upload_model is not None:
    try:
        model_bytes = upload_model.read()
    except Exception as e:
        st.error(f"Failed to read uploaded model: {e}")
        st.stop()
    model, err = safe_load_model(model_bytes)
elif model_path_text:
    model, err = safe_load_model(model_path_text)
else:
    model, err = None, "No model provided."

if model is None:
    st.error(f"Failed to load model: {err}")
    st.stop()
st.success("Model loaded.")

# --- Load data: csv_upload > local_csv_path > yfinance ---
data = pd.DataFrame()
source = None
try:
    if csv_upload is not None:
        data = load_csv(csv_upload.read())
        source = "uploaded csv"
    elif local_csv_path and local_csv_path.strip():
        data = load_csv(local_csv_path.strip())
        source = f"local csv ({local_csv_path.strip()})"
    else:
        data = download_data_yf(symbol.strip().upper(), start_parsed.strftime("%Y-%m-%d"), end_parsed.strftime("%Y-%m-%d"))
        source = "yfinance"
except Exception as e:
    st.error(f"Failed to read CSV: {e}")
    st.stop()

if data.empty:
    st.error(f"Data is empty from {source}.")
    st.stop()

st.write(f"Data source: {source}")
st.write("Raw data sample:")
st.dataframe(data.head(10))

# --- Ensure datetime index if possible ---
if "Date" in data.columns:
    try:
        data["Date"] = pd.to_datetime(data["Date"])
        data = data.set_index("Date").sort_index()
    except Exception:
        try:
            data["Date"] = pd.to_datetime(data["Date"], infer_datetime_format=True, errors="coerce")
            data = data.set_index("Date").sort_index()
        except Exception:
            pass
# If yfinance returned a DatetimeIndex already, that's fine.

# --- Detect price column and normalize to 'Close' ---
price_col = detect_price_column(data)
if price_col is None:
    st.error("No numeric price column found in uploaded CSV. Expect columns like 'Close' or a numeric column with prices.")
    st.stop()

data = data[[price_col]].dropna().rename(columns={price_col: "Close"})
if data.empty:
    st.error("After selecting price column and dropping NaNs, no data remains.")
    st.stop()

n_rows = len(data)
st.success(f"Using column '{price_col}' as Close — {n_rows} rows available.")

# --- Moving averages (for visualization only) ---
# Use min_periods=1 so short datasets still show an MA line — change if you'd like to require full window.
data["MA100"] = data["Close"].rolling(window=100, min_periods=1).mean()
data["MA200"] = data["Close"].rolling(window=200, min_periods=1).mean()
if n_rows < 100:
    st.warning(f"Only {n_rows} rows available — MA100/MA200 may be short/noisy.")

# --- Auto adjust lookback if necessary ---
if n_rows <= lookback + 1:
    new_lookback = max(2, n_rows - 1)
    st.warning(f"Not enough data for lookback={lookback}. Auto-adjusting lookback -> {new_lookback}")
    lookback = new_lookback

# --- Train/test split ---
split_idx = int(n_rows * 0.8)
if split_idx < 1:
    st.error("Not enough data to make a train/test split.")
    st.stop()

data_train = pd.DataFrame(data.Close[:split_idx])
data_test = pd.DataFrame(data.Close[split_idx:])
if data_train.shape[0] < 1:
    st.error("Training set is empty.")
    st.stop()

# --- Scaling ---
scaler = MinMaxScaler(feature_range=(0, 1))
try:
    scaler.fit(data_train.values.reshape(-1, 1))
except Exception as e:
    st.error(f"Scaler fit failed: {e}")
    st.stop()

# --- Prepare test data with padding from train tail ---
past_n = data_train.tail(lookback).values
data_test_full = np.vstack([past_n, data_test.values])
if data_test_full.shape[0] <= lookback:
    st.error("Not enough points to build test sequences after padding.")
    st.stop()

data_test_scaled = scaler.transform(data_test_full.reshape(-1, 1))

# --- Build sequences for testing ---
x_test, y_test = [], []
for i in range(lookback, data_test_scaled.shape[0]):
    x_test.append(data_test_scaled[i - lookback:i, 0])
    y_test.append(data_test_scaled[i, 0])
x_test = np.array(x_test)
y_test = np.array(y_test)
if x_test.size == 0:
    st.error("No test sequences were created.")
    st.stop()
if x_test.ndim == 2:
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

# --- Predict ---
try:
    preds = model.predict(x_test)
except Exception as e:
    st.error(f"Model prediction failed: {e}")
    st.stop()
if preds.ndim == 2 and preds.shape[1] == 1:
    preds = preds[:, 0]

# --- Inverse transform predictions and ground truth ---
try:
    preds_inv = scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
except Exception:
    # fallback if scaler doesn't expose scale_ as expected
    scale_factor = 1.0 / getattr(scaler, "scale_", np.array([1.0]))[0]
    preds_inv = preds * scale_factor
    y_test_inv = y_test * scale_factor

# --- Visualization: Close + MA100 + MA200 ---
st.subheader("Price sample (tail)")
st.dataframe(data.tail(10))

if show_ma:
    plot_rows = min(500, n_rows)
    plot_df = data.tail(plot_rows)

    st.subheader("Close with MA100 & MA200 (tail)")
    fig_ma = plt.figure(figsize=(12, 5))
    plt.plot(plot_df.index, plot_df["Close"], label="Close", linewidth=1)
    plt.plot(plot_df.index, plot_df["MA100"], label="MA100", linestyle="--")
    plt.plot(plot_df.index, plot_df["MA200"], label="MA200", linestyle=":")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.title(f"{symbol.strip().upper()} — Close with MA100 & MA200 (last {plot_rows} rows)")
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig_ma)

# --- Original vs Predicted plot (test) ---
st.subheader("Original vs Predicted (test)")
fig = plt.figure(figsize=(10, 5))
plt.plot(y_test_inv, label="Original")
plt.plot(preds_inv, label="Predicted", linestyle="--")
plt.legend()
plt.xlabel("Test timestep")
plt.ylabel("Price")
plt.tight_layout()
st.pyplot(fig)

# --- Metrics ---
rmse = np.sqrt(np.mean((preds_inv - y_test_inv) ** 2))
mae = np.mean(np.abs(preds_inv - y_test_inv))
st.write(f"RMSE: {rmse:.4f}   MAE: {mae:.4f}")

# --- Output CSV (optionally include MA aligned to test samples) ---
out_df = pd.DataFrame({"original": y_test_inv, "predicted": preds_inv})

# Try to align MA values to the test timestamps if index info exists
try:
    # Build dates for test predictions from data_test_full index
    # Determine the index or integer positions corresponding to test predictions
    # data_test_full consists of last `lookback` points from train + test points
    # The test prediction timestamps correspond to data_test_full indices from `lookback` onward.
    if hasattr(data, "index") and isinstance(data.index, pd.DatetimeIndex):
        # Build a datetime index corresponding to data_test_full by taking the tail of original data
        combined_index = list(data.tail(data_test_full.shape[0]).index)
        test_index = combined_index[lookback:]
        out_df["date"] = pd.to_datetime(test_index).strftime("%Y-%m-%d")
        # attach MA values by taking the same dates from `data`
        ma_series = data.loc[test_index, ["MA100", "MA200"]]
        out_df = pd.concat([out_df.reset_index(drop=True), ma_series.reset_index(drop=True)], axis=1)
    else:
        # No datetime index available; skip MA alignment
        pass
except Exception:
    # If any alignment fails, simply continue without MA columns in out_df
    pass

csv = out_df.to_csv(index=False).encode("utf-8")
st.download_button("Download predictions (CSV)", data=csv, file_name="predictions.csv")
