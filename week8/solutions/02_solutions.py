"""Week 8 · 02 solutions. Look only after a real attempt."""
import numpy as np
import torch
import torch.nn as nn


def clip_by_global_norm(grads, max_norm):              # booklet 17.5: one length over ALL parameters
    total = np.sqrt(sum((g ** 2).sum() for g in grads))
    return [g * min(1.0, max_norm / (total + 1e-6)) for g in grads]


def lstm_step(x, h, c, W_ih, W_hh, b):                 # PyTorch's gate order: i, f, g, o
    z = x @ W_ih.T + h @ W_hh.T + b                    # (N, 4h): all four pre-activations
    i, f, g, o = z.chunk(4, dim=1)
    c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    h = torch.sigmoid(o) * torch.tanh(c)
    return h, c


def gru_step(x, h, W_ih, W_hh, b_ih, b_hh):            # PyTorch's gate order: r, z, n
    a_r, a_z, a_n = (x @ W_ih.T + b_ih).chunk(3, dim=1)
    u_r, u_z, u_n = (h @ W_hh.T + b_hh).chunk(3, dim=1)
    r, z = torch.sigmoid(a_r + u_r), torch.sigmoid(a_z + u_z)
    n = torch.tanh(a_n + r * u_n)                      # r gates the OLD memory's contribution
    return (1 - z) * n + z * h


class LSTMForecaster(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=h, batch_first=True)
        self.head = nn.Linear(h, 1)

    def forward(self, x):                              # x: (N, T)
        out, (h_n, c_n) = self.lstm(x.unsqueeze(-1))   # out: (N, T, h)
        return self.head(out[:, -1]).squeeze(-1)
