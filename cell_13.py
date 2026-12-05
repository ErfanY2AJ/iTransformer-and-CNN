import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import math

# Load data
data = pd.read_csv('/content/drive/MyDrive/machine learning - bouns peoject/exchange_rate.txt.gz', header=None)

def create_sequences(data, N, pred_length):
    X, y = [], []
    for feature_index in range(data.shape[1]):
        feature_data = data.iloc[:, feature_index].values
        for i in range(len(feature_data) - N - pred_length + 1):
            X.append(feature_data[i:i+N])
            y.append(feature_data[i+N:i+N+pred_length])
    X = np.array(X).reshape(-1, N, 1)
    y = np.array(y).reshape(-1, pred_length)
    return X, y

N = 96
pred_length = 96
X, y = create_sequences(data, N, pred_length)

# Define the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Positional Encoding Module
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        self.pe[:, 0::2] = torch.sin(position * div_term)
        self.pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = self.pe.unsqueeze(0).transpose(0, 1).to(device)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_q = nn.Linear(d_model, d_model)
        self.softmax = nn.Softmax(dim=-1)
        self.output_layer = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        # Transform Q, K, V
        q = self.linear_q(q).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.linear_k(k).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.linear_v(v).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention score calculation
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention = self.softmax(scores)

        # Attention application on V
        context = torch.matmul(attention, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # Final output layer
        output = self.output_layer(context)
        return output


# Custom Embedding Layer
class DataEmbedding_inverted(nn.Module):
    def __init__(self, time_steps, d_model, dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(time_steps, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = x.squeeze(-1)
        x = self.value_embedding(x)
        x = x.unsqueeze(1)
        return self.dropout(x)

# Transformer Layer
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src):
        src2 = self.attention(src, src, src)
        src = self.norm1(src + src2)
        src2 = self.ff(src)
        src = self.norm2(src + src2)
        return src


class Transformer(nn.Module):
    def __init__(self, feature_size, d_model, num_layers, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # Initialize the embedding module using DataEmbedding_inverted
        self.embedding = DataEmbedding_inverted(feature_size, d_model, dropout=dropout)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([TransformerEncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, pred_length)

    def forward(self, src):
        # Apply embedding to the source data
        src = self.embedding(src)
        # Apply positional encoding to the embedded data
        src = self.pos_encoder(src)
        for layer in self.layers:
            src = layer(src)
        src = self.norm(src)
        # The output layer to predict the sequence
        output = self.output_layer(src[:, 0, :])  # Adjust to take the output of the first time step only
        return output

# K-Fold Cross-Validation
def cross_validate(X, y, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    all_train_losses = []
    all_test_losses = []

    for fold, (train_index, test_index) in enumerate(kf.split(X), 1):
        print(f"Starting Fold {fold}")
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        # Convert to tensors
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(device)

        # DataLoader
        train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=32, shuffle=True)
        test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=32, shuffle=False)

        # Initialize model
        model = ITransformer(N, 64, 1, 2, 256).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

        epoch_train_losses = []
        epoch_test_losses = []

        # Training and validation
        for epoch in range (40):
            model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)
            epoch_train_losses.append(train_loss)

            model.eval()
            test_loss = 0
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    outputs = model(X_batch)
                    loss = criterion(outputs, y_batch)
                    test_loss += loss.item()
            test_loss /= len(test_loader)
            epoch_test_losses.append(test_loss)

            print(f"Epoch {epoch + 1}: Train Loss = {train_loss:.4f}, Test Loss = {test_loss:.4f}")

            scheduler.step()

        all_train_losses.append(epoch_train_losses)
        all_test_losses.append(epoch_test_losses)

    return all_train_losses, all_test_losses

# Run cross-validation
all_train_losses, all_test_losses = cross_validate(X, y)

# Calculate the average of the last epoch losses across all folds for final plotting
average_train_losses = np.mean(all_train_losses, axis=0)
average_test_losses = np.mean(all_test_losses, axis=0)

# Plot the losses for each epoch of the last fold
plt.figure(figsize=(10, 5))
plt.plot(average_train_losses, label='Average Train Loss')
plt.plot(average_test_losses, label='Average Test Loss')
plt.title('Average Training and Testing Losses Per Epoch Across All Folds')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()



