import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Assuming FlashAttention is custom and needs definition
class FlashAttention(nn.Module):
    def __init__(self, mask_flag=True, scale=None, attention_dropout=0.1, output_attention=False):
        super(FlashAttention, self).__init__()
        self.scale = scale or 1.0
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(attention_dropout)
        self.output_attention = output_attention

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.matmul(queries, keys.transpose(-2, -1)) * scale

        if attn_mask is not None and self.mask_flag:
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))

        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        output = torch.matmul(attention, values)

        if self.output_attention:
            return output, attention
        return output, None

# Placeholder for the data loading and preprocessing
# Load the dataset
file_path = '/content/drive/MyDrive/machine learning - bouns peoject/exchange_rate.txt.gz'
data = pd.read_csv(file_path, compression='gzip')

# Preprocessing: Scale the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Split data into training and testing sets
train_size = int(len(scaled_data) * 0.7)
train_scaled = scaled_data[:train_size]
test_scaled = scaled_data[train_size:]

# Function to create time series windows
def create_time_series_windows(data, seq_len, pred_len):
    x_enc = []
    x_dec = []
    for i in range(len(data) - seq_len - pred_len + 1):
        x_enc.append(data[i:i+seq_len])  # Input sequence
        x_dec.append(data[i+seq_len:i+seq_len+pred_len])
    return np.array(x_enc), np.array(x_dec)

# Create time series windows
seq_len = 500
pred_len = 192
train_x, train_y = create_time_series_windows(train_scaled, seq_len, pred_len)
test_x, test_y = create_time_series_windows(test_scaled, seq_len, pred_len)

# Convert to tensors
train_x = torch.tensor(train_x, dtype=torch.float32)
train_y = torch.tensor(train_y, dtype=torch.float32)
test_x = torch.tensor(test_x, dtype=torch.float32)
test_y = torch.tensor(test_y, dtype=torch.float32)

# Custom Transformer Components including FlashAttention
class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super(AttentionLayer, self).__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner_attention(queries, keys, values, attn_mask)
        out = out.view(B, L, -1)
        return self.out_projection(out), attn

# Main Model with FlashAttention
class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.encoder = Encoder([EncoderLayer(AttentionLayer(FlashAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention), configs.d_model, configs.n_heads), configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation) for _ in range(configs.e_layers)], norm_layer=torch.nn.LayerNorm(configs.d_model))
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]

# Configuration and model instantiation
configs = Configs()
model = Model(configs)

# Define the training loop and evaluation
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()
train_losses = []
test_losses = []

for epoch in range(100):  # Number of epochs
    model.train()
    optimizer.zero_grad()
    output_train = model(train_x, None, train_x, None)
    train_loss = criterion(output_train, train_y)
    train_losses.append(train_loss.item())
    train_loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        output_test = model(test_x, None, test_x, None)
        test_loss = criterion(output_test, test_y)
        test_losses.append(test_loss.item())

    if (epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/100], Train Loss: {train_loss.item():.4f}, Test Loss: {test_loss.item():.4f}')

plt.plot(range(1, 101), train_losses, label="Train Loss")
plt.plot(range(1, 101), test_losses, label="Test Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.title("Training and Testing Loss")
plt.show()
