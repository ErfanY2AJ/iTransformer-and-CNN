import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import MinMaxScaler
import gzip
import matplotlib.pyplot as plt

# Custom Dataset Class
class TimeSeriesDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence, label = self.sequences[index]
        return sequence, label

# Create Sequences for Training
def create_sequences(data, input_length=96, horizon=96):
    sequences = []
    data_size = len(data)
    for i in range(data_size - input_length - horizon):
        input_seq = torch.tensor(data[i:i+input_length], dtype=torch.float32)
        target_seq = torch.tensor(data[i+input_length:i+input_length+horizon], dtype=torch.float32)
        sequences.append((input_seq, target_seq))
    return sequences

# Load and Preprocess the Data
def load_and_preprocess_data(file_path):
    with gzip.open(file_path, 'rt') as file:
        df = pd.read_csv(file)
    df = df.ffill()
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df)
    return data_scaled, scaler

# Scaled Dot Product Attention
class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.scale = 1.0 / np.sqrt(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        output = torch.matmul(attention, value)
        return output

# Multi-head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        assert self.head_dim * nhead == self.d_model, "d_model must be divisible by nhead"

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(self.head_dim, dropout)

    def forward(self, query, key, value):
        batch_size = query.size(0)
        query = self.query(query).view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
        key = self.key(key).view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
        value = self.value(value).view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)

        # Apply attention
        attention = self.attention(query, key, value)
        attention = attention.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        output = self.fc(attention)
        return output

# Feed Forward Network
class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model, dim_feedforward, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, x):
        x = torch.relu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)
        return x

# Transformer Block (Encoder)
class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, nhead, dropout)
        self.feed_forward = FeedForwardNetwork(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # Multi-head attention part
        att_output = self.attention(src, src, src)
        src = self.norm1(src + self.dropout(att_output))
        # Feedforward part
        ff_output = self.feed_forward(src)
        src = self.norm2(src + self.dropout(ff_output))
        return src

# Transformer Model using custom blocks
class TransformerModel(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_layers, horizon, dropout=0.1):
        super().__init__()
        self.input_emb = nn.Linear(input_size, d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(1, d_model))
        self.layers = nn.ModuleList([TransformerBlock(d_model, nhead, d_model * 2, dropout) for _ in range(num_layers)])
        self.fc_out = nn.Linear(d_model, input_size * horizon)
        self.horizon = horizon
        self.input_size = input_size

    def forward(self, src):
        src = self.input_emb(src) + self.positional_encoding
        for layer in self.layers:
            src = layer(src)
        output = self.fc_out(src[:, -1, :])
        output = output.view(src.size(0), self.horizon, self.input_size)
        return output

# Training and Evaluation Function
def train_and_evaluate_model(model, train_loader, test_loader, epochs, optimizer, criterion, device, horizon, scaler, plot_length=20000):
    model.train()
    train_losses = []
    test_losses = []
    for epoch in range(epochs):
        total_loss = 0
        for sequences, labels in train_loader:
            sequences, labels = sequences.to(device).float(), labels.to(device).float()
            optimizer.zero_grad()
            output = model(sequences)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        epoch_loss = total_loss / len(train_loader)
        train_losses.append(epoch_loss)
        print(f"Horizon {horizon} - Epoch {epoch+1}, Training Loss: {epoch_loss}")

        # Evaluate on the test set
        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for sequences, labels in test_loader:
                sequences, labels = sequences.to(device).float(), labels.to(device).float()
                output = model(sequences)
                test_loss = criterion(output, labels)
                total_test_loss += test_loss.item()
        test_epoch_loss = total_test_loss / len(test_loader)
        test_losses.append(test_epoch_loss)

    # Plot the training and test losses
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), train_losses, label='Training Loss')
    plt.plot(range(1, epochs + 1), test_losses, label='Test Loss', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title(f'Training and Test Loss for Horizon {horizon}')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot a subset of Actual vs. Predicted values for the last epoch of train and test sets
    model.eval()
    with torch.no_grad():
        # For Train Set
        actuals, predictions = [], []
        for sequences, labels in train_loader:
            sequences, labels = sequences.to(device).float(), labels.to(device).float()
            output = model(sequences)
            actuals.extend(labels.cpu().numpy())
            predictions.extend(output.cpu().numpy())
        plt.figure(figsize=(10, 6))
        actual_index = max(0, len(actuals) - plot_length)
        plt.plot(np.array(actuals)[actual_index:].flatten(), label='Actual')
        plt.plot(np.array(predictions)[actual_index:].flatten(), label='Predicted', linestyle='--')
        plt.title(f'Actual vs Predicted - Train Set for Horizon {horizon}')
        plt.legend()
        plt.grid(True)
        plt.show()

        # For Test Set
        actuals, predictions = [], []
        for sequences, labels in test_loader:
            sequences, labels = sequences.to(device).float(), labels.to(device).float()
            output = model(sequences)
            actuals.extend(labels.cpu().numpy())
            predictions.extend(output.cpu().numpy())
        plt.figure(figsize=(10, 6))
        actual_index = max(0, len(actuals) - plot_length)
        plt.plot(np.array(actuals)[actual_index:].flatten(), label='Actual')
        plt.plot(np.array(predictions)[actual_index:].flatten(), label='Predicted', linestyle='--')
        plt.title(f'Actual vs Predicted - Test Set for Horizon {horizon}')
        plt.legend()
        plt.grid(True)
        plt.show()

    return test_epoch_loss


# Main Script for Multiple Horizons
if __name__ == "__main__":
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load and preprocess data
    file_path = '/content/drive/MyDrive/machine learning - bouns peoject/exchange_rate.txt.gz'
    data_scaled, scaler = load_and_preprocess_data(file_path)

    # Define horizons
    horizons = [96, 192, 336, 720]
    test_results = {}

    for horizon in horizons:
        print(f"\nTraining for Horizon: {horizon}")

        # Create sequences with input length 96 and the current horizon
        sequences = create_sequences(data_scaled, input_length=96, horizon=horizon)
        train_size = int(len(sequences) * 0.7)
        train_sequences, test_sequences = sequences[:train_size], sequences[train_size:]

        # Create DataLoaders
        train_dataset = TimeSeriesDataset(train_sequences)
        test_dataset = TimeSeriesDataset(test_sequences)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

        # Initialize model, optimizer, and loss function
        model = TransformerModel(input_size=data_scaled.shape[1], d_model=64, nhead=4, num_layers=4, horizon=horizon).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.0001)
        criterion = nn.MSELoss()

        # Train and evaluate the model
        test_loss = train_and_evaluate_model(
            model, train_loader, test_loader, epochs=40,
            optimizer=optimizer, criterion=criterion, device=device, horizon=horizon, scaler=scaler
        )
        test_results[horizon] = {"Test Loss (MSE)": test_loss}

    # Print test results
    print("\nFinal Test Results:")
    for horizon, metrics in test_results.items():
        print(f"Horizon {horizon}: Test Loss (MSE) = {metrics['Test Loss (MSE)']:.6f}")
