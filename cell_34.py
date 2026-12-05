import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# ---------------------------------------------------
# 🔹 Prepare and Scale Data with Horizon
# ---------------------------------------------------
def prepare_and_scale_data(data, lookback, horizon):
    scaler_X = MinMaxScaler()
    data_scaled = scaler_X.fit_transform(data)

    sequences = []
    targets = []

    for i in range(lookback, len(data_scaled) - horizon):
        sequences.append(data_scaled[i - lookback:i])
        targets.append(data_scaled[i:i + horizon])  # Predicting multiple time steps

    train_size = int(0.8 * len(sequences))
    X_train, X_test = sequences[:train_size], sequences[train_size:]
    y_train, y_test = targets[:train_size], targets[train_size:]

    return np.array(X_train), np.array(X_test), np.array(y_train), np.array(y_test), scaler_X

# Load and preprocess dataset
# file_path = '/mnt/data/exchange_rate.txt.gz'
df = pd.read_csv(file_path, compression='gzip', header=None)

# Define Lookback and Horizon
LOOKBACK = 10  # Past time steps
HORIZON = 720  # Future time steps

X_train, X_test, y_train, y_test, scaler_X = prepare_and_scale_data(df.values, LOOKBACK, HORIZON)

# Convert to PyTorch tensors
train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ---------------------------------------------------
# 🔹 Scaled Dot-Product Attention Without nn.MultiheadAttention
# ---------------------------------------------------
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dim_head):
        super().__init__()
        self.scale = dim_head ** -0.5

    def forward(self, Q, K, V):
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_probs = torch.softmax(attn_scores, dim=-1)
        return torch.matmul(attn_probs, V)

# ---------------------------------------------------
# 🔹 Multi-Head Self-Attention With Horizon
# ---------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.dim_head = dim // heads

        self.to_Q = nn.Linear(dim, dim, bias=False)
        self.to_K = nn.Linear(dim, dim, bias=False)
        self.to_V = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

        self.attention = ScaledDotProductAttention(self.dim_head)

    def forward(self, x):
        batch, seq_len, dim = x.shape

        Q = self.to_Q(x).view(batch, seq_len, self.heads, self.dim_head).transpose(1, 2)
        K = self.to_K(x).view(batch, seq_len, self.heads, self.dim_head).transpose(1, 2)
        V = self.to_V(x).view(batch, seq_len, self.heads, self.dim_head).transpose(1, 2)

        out = self.attention(Q, K, V)
        out = out.transpose(1, 2).reshape(batch, seq_len, dim)

        return self.to_out(out)

# ---------------------------------------------------
# 🔹 Feedforward Network (FFN)
# ---------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, dim, expansion=4, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expansion, dim)
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------------------------------
# 🔹 Transformer Encoder Layer With Horizon
# ---------------------------------------------------
class TransformerEncoderLayer(nn.Module):
    def __init__(self, dim, heads, expansion=4, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(dim, heads)
        self.ffn = FeedForward(dim, expansion, dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        x = self.norm2(x + self.ffn(x))
        return x

# ---------------------------------------------------
# 🔹 Stacked Transformer Encoder Model With Horizon
# ---------------------------------------------------
class iTransformer(nn.Module):
    def __init__(self, num_layers, dim, heads, horizon, expansion=4, dropout=0.1):
        super().__init__()
        self.horizon = horizon
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(dim, heads, expansion, dropout) for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(dim, dim * horizon)  # Predicting multiple future steps

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.fc_out(x[:, -1, :])  # Last time step
        return x.view(x.shape[0], self.horizon, -1)  # Reshape for Horizon output

# ---------------------------------------------------
# 🔹 Train the Transformer Model With Horizon
# ---------------------------------------------------
model = iTransformer(num_layers=4, dim=8, heads=2, horizon=HORIZON)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

def train_and_evaluate(model, train_loader, test_loader, criterion, optimizer, num_epochs):
    train_losses, test_losses = [], []

    for epoch in range(num_epochs):
        total_train_loss = 0
        model.train()
        for data, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for data, targets in test_loader:
                outputs = model(data)
                loss = criterion(outputs, targets)
                total_test_loss += loss.item()

        avg_test_loss = total_test_loss / len(test_loader)
        test_losses.append(avg_test_loss)

        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Test Loss = {avg_test_loss:.4f}")

    return train_losses, test_losses

train_losses, test_losses = train_and_evaluate(model, train_loader, test_loader, criterion, optimizer, num_epochs=70)

# ---------------------------------------------------
# 🔹 Plot Training and Test Losses
# ---------------------------------------------------
def plot_losses(train_losses, test_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Test Loss over Epochs Horizon 720')
    plt.legend()
    plt.grid(True)
    plt.show()

plot_losses(train_losses, test_losses)
