import torch.nn as nn


class Head(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(0.2))
        self.temp = nn.Linear(32, 1)
        self.heatwave = nn.Linear(32, 1)

    def forward(self, h):
        h = self.fc(h)
        return self.temp(h).squeeze(1), self.heatwave(h).squeeze(1)


class LSTMModel(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.rnn = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = Head(hidden)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class GRUModel(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = Head(hidden)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class CNNLSTMModel(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_features, 32, kernel_size=3, padding=1), nn.ReLU())
        self.rnn = nn.LSTM(32, hidden, batch_first=True)
        self.head = Head(hidden)

    def forward(self, x):
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


MODELS = {"lstm": LSTMModel, "gru": GRUModel, "cnn_lstm": CNNLSTMModel}


def build_model(name, n_features):
    return MODELS[name](n_features)
