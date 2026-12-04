"""Week 8 · 01 solutions. Look only after a real attempt."""
import numpy as np
import torch
import torch.nn as nn


def logistic_gd(X, y, lr, steps):                      # booklet 2.5
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))             # p_i = sigma(w . x_i + b)
        w = w - lr * X.T @ (p - y) / n                 # dL/dw = (1/n) sum (p_i - y_i) x_i
        b = b - lr * np.mean(p - y)
    return w, b


def make_windows(y, T):                                # X[i] = y[i : i+T], t[i] = y[i+T]
    X = np.stack([y[i:i + T] for i in range(len(y) - T)])
    return X, y[T:]


def rnn_forward(X, W_ih, W_hh, b_ih, b_hh):            # X: (N, T, d) -> H: (N, T, h)
    N, T, _ = X.shape
    h = torch.zeros(N, W_hh.shape[0])                  # h_0 = 0
    H = []
    for t in range(T):
        h = torch.tanh(X[:, t] @ W_ih.T + b_ih + h @ W_hh.T + b_hh)
        H.append(h)
    return torch.stack(H, dim=1)                       # T tensors (N, h) -> (N, T, h)


class RNNForecaster(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.rnn = nn.RNN(input_size=1, hidden_size=h, batch_first=True)
        self.head = nn.Linear(h, 1)

    def forward(self, x):                              # x: (N, T)
        out, h_n = self.rnn(x.unsqueeze(-1))           # out: (N, T, h)
        return self.head(out[:, -1]).squeeze(-1)       # (N,)
