import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import xgboost as xgb
import numpy as np
import os

class PyTorchLSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, embedding_dim=16):
        super(PyTorchLSTMEncoder, self).__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.dropout1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.dropout2 = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_dim, embedding_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        # Take the last time step for embedding
        out = self.dropout2(out[:, -1, :])
        embedding = self.relu(self.fc(out))
        return embedding

class HybridModel:
    def __init__(self, market_input_shape=(30, 15), macro_input_dim=10, scale_pos_weight=1.0, pos_weight=1.0):
        self.market_input_shape = market_input_shape
        self.macro_input_dim = macro_input_dim
        
        self.lstm_encoder = PyTorchLSTMEncoder(input_dim=market_input_shape[1])
        # We add a dummy regression layer on top of the encoder just to pre-train it
        self.dummy_regressor = nn.Linear(16, 1)
        
        pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        
        self.optimizer = optim.Adam(
            list(self.lstm_encoder.parameters()) + list(self.dummy_regressor.parameters()), 
            lr=0.001
        )
            
        self.xgb_model = xgb.XGBClassifier(
            max_depth=6, 
            learning_rate=0.05, 
            n_estimators=100, 
            objective='binary:logistic',
            scale_pos_weight=scale_pos_weight
        )

    def train_stage_1(self, X_market, y_target, epochs=10, batch_size=32):
        print("Training Stage 1 (PyTorch LSTM Encoder)...")
        X_tensor = torch.tensor(X_market, dtype=torch.float32)
        
        # y_target represents continuous volatilities or similar proxies for unsupervised/pre-training
        # If it's classification labels, we'll cast to float
        y_tensor = torch.tensor(y_target, dtype=torch.float32).view(-1, 1) 
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        self.lstm_encoder.train()
        self.dummy_regressor.train()
        for epoch in range(epochs):
            for batch_X, batch_y in loader:
                self.optimizer.zero_grad()
                embeds = self.lstm_encoder(batch_X)
                outputs = self.dummy_regressor(embeds)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()

    def extract_embeddings(self, X_market):
        self.lstm_encoder.eval()
        X_tensor = torch.tensor(X_market, dtype=torch.float32)
        with torch.no_grad():
            embeddings = self.lstm_encoder(X_tensor).numpy()
        return embeddings

    def train_stage_2(self, X_market, X_macro, y_binary):
        print("Training Stage 2 (XGBoost Integrator)...")
        embeddings = self.extract_embeddings(X_market)
        fused_features = np.concatenate([embeddings, X_macro], axis=1)
        self.xgb_model.fit(fused_features, y_binary)
        print("Hybrid model training complete.")

    def predict(self, X_market, X_macro):
        embeddings = self.extract_embeddings(X_market)
        fused_features = np.concatenate([embeddings, X_macro], axis=1)
        return self.xgb_model.predict(fused_features)

    def predict_proba(self, X_market, X_macro):
        embeddings = self.extract_embeddings(X_market)
        fused_features = np.concatenate([embeddings, X_macro], axis=1)
        return self.xgb_model.predict_proba(fused_features)[:, 1]

    def save_model(self, path="outputs/models"):
        os.makedirs(path, exist_ok=True)
        torch.save(self.lstm_encoder.state_dict(), os.path.join(path, "lstm_encoder.pth"))
        self.xgb_model.save_model(os.path.join(path, "xgb_integrator.json"))

if __name__ == "__main__":
    print("Hybrid LSTM-XGBoost (PyTorch backend) initialized.")
