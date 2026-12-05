import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import load_data, get_scaler, make_sequences, FEATURES, MODEL_DIR, PLOT_DIR, BASE_DIR
from model import build_model
from train import RUNS

NAMES = {
    "persistence": "Baseline (today = tomorrow)",
    "lstm": "LSTM",
    "gru": "GRU",
    "cnn_lstm": "CNN-LSTM",
    "lstm_no_weight": "LSTM (no weighted loss)",
}


def scores(true_temp, pred_temp, true_hw, pred_hw):
    tp = np.sum((pred_hw == 1) & (true_hw == 1))
    fp = np.sum((pred_hw == 1) & (true_hw == 0))
    fn = np.sum((pred_hw == 0) & (true_hw == 1))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "MAE": np.mean(np.abs(pred_temp - true_temp)),
        "RMSE": np.sqrt(np.mean((pred_temp - true_temp) ** 2)),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def predict(run_name, X, mean, std):
    ckpt = torch.load(os.path.join(MODEL_DIR, f"{run_name}.pth"), weights_only=False)
    model = build_model(ckpt["model"], len(FEATURES))
    model.load_state_dict(ckpt["state"])
    model.eval()
    with torch.no_grad():
        temp, hw = model(torch.tensor(X))
    temp = temp.numpy() * std[0] + mean[0]
    prob = torch.sigmoid(hw).numpy()
    return temp, prob


def plot_curves():
    with open(os.path.join(MODEL_DIR, "history.json")) as f:
        history = json.load(f)
    plt.figure(figsize=(8, 5))
    for run_name, h in history.items():
        plt.plot(h["val"], label=NAMES[run_name])
    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("Training curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "training_curves.png"), dpi=150)
    plt.close()


def plot_comparison(results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = [NAMES[r] for r in results.index]
    ax1.barh(labels, results["MAE"], color="#e67e22")
    ax1.set_title("Temperature error (MAE, °C) - lower is better")
    ax2.barh(labels, results["F1"], color="#c0392b")
    ax2.set_title("Heatwave detection (F1) - higher is better")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "model_comparison.png"), dpi=150)
    plt.close()


def plot_forecast(info, y_temp, y_hw, preds, best):
    city = "Delhi" if "Delhi" in info["city"].values else info["city"].iloc[0]
    year = info["date"].dt.year.max()
    mask = (info["city"] == city) & (info["date"].dt.year == year) & (info["date"].dt.month.between(3, 6))
    mask = mask.values
    dates = info["date"][mask]

    plt.figure(figsize=(12, 5))
    plt.plot(dates, y_temp[mask], label="Actual", color="black", linewidth=2)
    plt.plot(dates, preds[best][0][mask], label=f"{NAMES[best]} forecast", color="#c0392b", linestyle="--")
    plt.scatter(dates[y_hw[mask] == 1], y_temp[mask][y_hw[mask] == 1], color="red", s=30, zorder=3, label="Actual heatwave day")
    plt.axhline(40, color="gray", linestyle=":", label="40°C")
    plt.title(f"Next-day max temperature forecast - {city}, Mar-Jun {year}")
    plt.ylabel("Max temperature (°C)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "forecast_example.png"), dpi=150)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = load_data()
    mean, std = get_scaler(df)
    X, y_temp, y_hw, info = make_sequences(df, mean, std, "test")
    print(f"Test samples: {len(X)} | Heatwave days: {int(y_hw.sum())}")

    results = {"persistence": scores(y_temp, info["today_temp"].values, y_hw, info["today_heatwave"].values)}
    preds = {}
    for run_name, _, _ in RUNS:
        temp, prob = predict(run_name, X, mean, std)
        preds[run_name] = (temp, prob)
        results[run_name] = scores(y_temp, temp, y_hw, (prob >= 0.5).astype(int))

    results = pd.DataFrame(results).T.round(3)
    print("\n", results.rename(index=NAMES).to_string())
    results.rename(index=NAMES).to_csv(os.path.join(BASE_DIR, "results.csv"))

    best = results.drop("persistence")["F1"].idxmax()
    plot_curves()
    plot_comparison(results)
    plot_forecast(info, y_temp, y_hw, preds, best)
    print(f"\nBest model by F1: {NAMES[best]}")
    print("Saved results.csv and plots in", PLOT_DIR)


if __name__ == "__main__":
    main()
