import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "heatwave_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "plots")

WINDOW = 7
FEATURES = ["max_temp", "min_temp", "anomaly", "doy_sin", "doy_cos"]


def load_data():
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    df["year"] = df["date"].dt.year
    df["doy"] = df["date"].dt.dayofyear

    years = sorted(df["year"].unique())
    df["split"] = "train"
    df.loc[df["year"].isin(years[-4:-2]), "split"] = "val"
    df.loc[df["year"].isin(years[-2:]), "split"] = "test"

    normal = df[df["split"] == "train"].groupby(["city", "doy"])["max_temp"].mean()
    normal = normal.groupby(level=0).transform(lambda s: s.rolling(15, center=True, min_periods=1).mean())
    df = df.join(normal.rename("normal_temp"), on=["city", "doy"])

    df["anomaly"] = df["max_temp"] - df["normal_temp"]
    df["heatwave"] = (((df["max_temp"] >= 40) & (df["anomaly"] >= 4.5)) | (df["max_temp"] >= 45)).astype(int)
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365)
    return df


def get_scaler(df):
    train = df[df["split"] == "train"]
    return train[FEATURES].mean().values, train[FEATURES].std().values


def make_sequences(df, mean, std, split):
    X, y_temp, y_hw, info = [], [], [], []

    for city, g in df.groupby("city"):
        feats = (g[FEATURES].values - mean) / std
        temps = g["max_temp"].values
        hws = g["heatwave"].values
        dates = g["date"].values
        splits = g["split"].values

        for i in range(WINDOW, len(g)):
            if splits[i] != split:
                continue
            if dates[i] - dates[i - WINDOW] != np.timedelta64(WINDOW, "D"):
                continue
            X.append(feats[i - WINDOW:i])
            y_temp.append(temps[i])
            y_hw.append(hws[i])
            info.append((dates[i], city, temps[i - 1], hws[i - 1]))

    info = pd.DataFrame(info, columns=["date", "city", "today_temp", "today_heatwave"])
    return (
        np.array(X, dtype=np.float32),
        np.array(y_temp, dtype=np.float32),
        np.array(y_hw, dtype=np.float32),
        info,
    )
