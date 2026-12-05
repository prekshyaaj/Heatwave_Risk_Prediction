import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

from data import load_data, get_scaler, FEATURES, WINDOW, MODEL_DIR, BASE_DIR
from model import build_model

st.set_page_config(page_title="Heatwave Early Warning", layout="wide")

MODEL_NAMES = {"LSTM": "lstm", "GRU": "gru", "CNN-LSTM": "cnn_lstm"}

ADVICE = {
    "heatwave": "Heatwave expected. Avoid going out between 12 PM and 4 PM, drink plenty of water, "
                "and check on elderly people, children and outdoor workers.",
    "hot": "Very hot day expected. Limit time in the sun and stay hydrated.",
    "normal": "No heatwave expected. Normal precautions are enough.",
}


@st.cache_data
def get_data():
    df = load_data()
    mean, std = get_scaler(df)
    return df, mean, std


@st.cache_resource
def get_model(run_name):
    path = os.path.join(MODEL_DIR, f"{run_name}.pth")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, weights_only=False)
    model = build_model(ckpt["model"], len(FEATURES))
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model


st.title("Heatwave Early Warning System")
st.write("Next-day maximum temperature and heatwave forecast using deep learning on IMD gridded data.")

df, mean, std = get_data()

st.sidebar.header("Settings")
city = st.sidebar.selectbox("City", sorted(df["city"].unique()))
model_label = st.sidebar.selectbox("Model", list(MODEL_NAMES))

city_df = df[df["city"] == city]
test_dates = city_df[city_df["split"] == "test"]["date"]
day = st.sidebar.date_input(
    "Forecast made on",
    value=test_dates.max().date(),
    min_value=test_dates.min().date(),
    max_value=test_dates.max().date(),
)

history = city_df[city_df["date"] <= pd.Timestamp(day)].tail(30)
today = history.iloc[-1]

c1, c2, c3 = st.columns(3)
c1.metric("Today's max temp", f"{today['max_temp']:.1f} °C")
c2.metric("Normal for this day", f"{today['normal_temp']:.1f} °C")
c3.metric("Departure from normal", f"{today['anomaly']:+.1f} °C")

st.subheader(f"Forecast for {(pd.Timestamp(day) + pd.Timedelta(days=1)).date()}")
model = get_model(MODEL_NAMES[model_label])

if model is None:
    st.info("No trained model found. Run train.py first.")
else:
    window = history.tail(WINDOW)
    x = (window[FEATURES].values - mean) / std
    with torch.no_grad():
        temp, hw = model(torch.tensor(x[np.newaxis], dtype=torch.float32))
    pred_temp = temp.item() * std[0] + mean[0]
    prob = torch.sigmoid(hw).item()

    c1, c2 = st.columns(2)
    c1.metric("Predicted max temp", f"{pred_temp:.1f} °C")
    c2.metric("Heatwave probability", f"{prob * 100:.0f} %")

    if prob >= 0.5:
        st.error(ADVICE["heatwave"])
    elif pred_temp >= 40:
        st.warning(ADVICE["hot"])
    else:
        st.success(ADVICE["normal"])

st.subheader(f"Last 30 days in {city}")
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(history["date"], history["max_temp"], marker="o", label="Max temp", color="#e67e22")
ax.plot(history["date"], history["normal_temp"], linestyle="--", label="Normal", color="gray")
ax.axhline(40, linestyle=":", color="red", label="40 °C")
ax.set_ylabel("°C")
ax.grid(alpha=0.3)
ax.legend()
fig.autofmt_xdate()
st.pyplot(fig)

results_path = os.path.join(BASE_DIR, "results.csv")
if os.path.exists(results_path):
    st.subheader("Model comparison on test years")
    st.dataframe(pd.read_csv(results_path, index_col=0))
