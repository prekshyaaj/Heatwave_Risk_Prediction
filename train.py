import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from data import load_data, get_scaler, make_sequences, FEATURES, MODEL_DIR
from model import build_model

EPOCHS = 30
BATCH_SIZE = 64
LR = 0.001

RUNS = [
    ("lstm", "lstm", True),
    ("gru", "gru", True),
    ("cnn_lstm", "cnn_lstm", True),
    ("lstm_no_weight", "lstm", False),
]


def make_loader(X, y_temp, y_hw, mean, std, shuffle):
    y_temp = (y_temp - mean[0]) / std[0]
    ds = TensorDataset(
        torch.tensor(X),
        torch.tensor(y_temp, dtype=torch.float32),
        torch.tensor(y_hw, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def run_epoch(model, loader, temp_loss_fn, hw_loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0

    with torch.set_grad_enabled(training):
        for x, y_temp, y_hw in loader:
            pred_temp, pred_hw = model(x)
            loss = temp_loss_fn(pred_temp, y_temp) + hw_loss_fn(pred_hw, y_hw)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x)

    return total / len(loader.dataset)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_data()
    mean, std = get_scaler(df)

    X_train, t_train, h_train, _ = make_sequences(df, mean, std, "train")
    X_val, t_val, h_val, _ = make_sequences(df, mean, std, "val")
    print(f"Train samples: {len(X_train)} | Val samples: {len(X_val)}")
    print(f"Heatwave days in train: {int(h_train.sum())} ({h_train.mean() * 100:.1f}%)")

    train_loader = make_loader(X_train, t_train, h_train, mean, std, True)
    val_loader = make_loader(X_val, t_val, h_val, mean, std, False)

    pos = h_train.sum()
    pos_weight = torch.tensor(float((len(h_train) - pos) / pos))

    history = {}
    for run_name, model_name, weighted in RUNS:
        print(f"\nTraining {run_name}")
        torch.manual_seed(42)
        np.random.seed(42)

        model = build_model(model_name, len(FEATURES))
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        temp_loss_fn = nn.MSELoss()
        hw_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight if weighted else None)

        best = float("inf")
        history[run_name] = {"train": [], "val": []}

        for epoch in range(1, EPOCHS + 1):
            train_loss = run_epoch(model, train_loader, temp_loss_fn, hw_loss_fn, optimizer)
            val_loss = run_epoch(model, val_loader, temp_loss_fn, hw_loss_fn)
            history[run_name]["train"].append(train_loss)
            history[run_name]["val"].append(val_loss)

            if val_loss < best:
                best = val_loss
                torch.save({"model": model_name, "state": model.state_dict()}, os.path.join(MODEL_DIR, f"{run_name}.pth"))

            if epoch == 1 or epoch % 5 == 0:
                print(f"Epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")

    with open(os.path.join(MODEL_DIR, "history.json"), "w") as f:
        json.dump(history, f)
    print("\nAll models saved in", MODEL_DIR)


if __name__ == "__main__":
    main()
