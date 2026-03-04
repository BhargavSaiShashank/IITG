from arch import arch_model
from sklearn.linear_model import LogisticRegression
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class GARCHModel:
    def __init__(self, p=1, q=1):
        self.p = p
        self.q = q
        self.model = None

    def fit(self, returns):
        """Fits GARCH(p,q) model to returns."""
        self.model = arch_model(returns, vol='Garch', p=self.p, q=self.q)
        self.res = self.model.fit(disp='off')
        return self.res

    def predict_volatility(self, horizon=1):
        """Forecasts conditional volatility."""
        forecasts = self.res.forecast(horizon=horizon)
        return np.sqrt(forecasts.variance.values[-1, :])

class LogRegModel:
    def __init__(self):
        self.model = LogisticRegression(class_weight='balanced', max_iter=1000)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)
        
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

class PyTorchLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super(PyTorchLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :]) # Take last time step
        out = self.fc(out)
        return out

class VanillaLSTMModel:
    def __init__(self, input_dim, pos_weight=1.0):
        self.model = PyTorchLSTM(input_dim=input_dim)
        pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def fit(self, X, y, epochs=10, batch_size=32):
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        for epoch in range(epochs):
            for batch_X, batch_y in loader:
                self.optimizer.zero_grad()
                logits = self.model(batch_X)
                loss = self.criterion(logits, batch_y)
                loss.backward()
                self.optimizer.step()

    def predict(self, X):
        probs = self.predict_proba(X)
        return (probs > 0.5).astype(int)

    def predict_proba(self, X):
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(X_tensor)
            probs = torch.sigmoid(logits)
        return probs.numpy().flatten()

if __name__ == "__main__":
    print("Baseline models (GARCH, LogReg, Vanilla PyTorch LSTM) initialized.")
