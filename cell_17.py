import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import copy

# Load and preprocess data
def load_data(file_path):
    data = pd.read_csv(file_path, compression='gzip', header=None)
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    return data_scaled

# Prepare sequences for training and testing
def create_sequences(data, seq_length, pred_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length - pred_length + 1):
        x = data[i:(i + seq_length)]
        y = data[i + seq_length:i + seq_length + pred_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src):
        src2 = self.norm1(src)
        src = src + self.self_attn(src2, src2, src2)[0]
        src2 = self.norm2(src)
        src2 = self.linear1(src2)
        src2 = self.dropout(self.linear2(self.dropout(torch.relu(src2))))
        src = src + src2
        return src

class TransformerModel(nn.Module):
    def __init__(self, feature_size, num_layers, num_heads, d_model, dim_feedforward, dropout):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(feature_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.encoder_layer = TransformerEncoderLayer(d_model, num_heads, dim_feedforward, dropout)
        self.transformer_encoder = nn.Sequential(*[copy.deepcopy(self.encoder_layer) for _ in range(num_layers)])
        self.decoder = nn.Linear(d_model, 1)

    def forward(self, src):
        src = self.embedding(src)  # [batch, seq_len, feature] -> [batch, seq_len, d_model]
        src = src.permute(1, 0, 2)  # Transformer expects [seq_len, batch, feature]
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = output.permute(1, 0, 2)  # Back to [batch, seq_len, d_model]
        output = output[:, -1, :]  # Get last time step
        output = self.decoder(output)  # [batch, 1]
        return output

# Load the data
data_path ='/content/drive/MyDrive/machine learning - bouns peoject/exchange_rate.txt.gz'
data_scaled = load_data(data_path)

# Define sequence and prediction length
seq_length = 100
pred_length = 336  #Horizon [96, 192, 336, 720]

# Create sequences
X, y = create_sequences(data_scaled, seq_length, pred_length)
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y[:, 0, 0], dtype=torch.float32)

# K-fold cross-validation setup
kf = KFold(n_splits=5, shuffle=True)
results = []

for fold, (train_idx, test_idx) in enumerate(kf.split(X_tensor)):
    # Calculate the number of training examples for 20% training data
    train_20_pct_idx = train_idx[:len(train_idx) // 5]  # Use 20% of train_idx for training

    X_train, X_test = X_tensor[train_20_pct_idx], X_tensor[test_idx]
    y_train, y_test = y_tensor[train_20_pct_idx], y_tensor[test_idx]

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Initialize the model
    model = TransformerModel(feature_size=X.shape[2], num_layers=2, num_heads=4, d_model=64, dim_feedforward=256, dropout=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()

    # Training loop
    for epoch in range(40):  # You can adjust epochs
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        test_loss = 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                outputs = model(inputs)
                loss = criterion(outputs.squeeze(), targets)
                test_loss += loss.item()

        print(f'Fold {fold+1}, Epoch {epoch+1}: Loss = {test_loss/len(test_loader):.4f}')

    # Evaluate the model
    model.eval()
    predictions, actuals = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            predictions.extend(outputs.numpy().squeeze())
            actuals.extend(targets.numpy())

    r2 = r2_score(actuals, predictions)
    results.append(r2)
    print(f'Fold {fold+1} R^2: {r2:.4f}')

# Report average performance
average_r2 = np.mean(results)
print(f'Average R^2 across folds: {average_r2:.4f}')
