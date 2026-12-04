"""Week 8 · 07 Part C solutions."""
import math
import numpy as np
import torch


def make_windows(y, T):                                # 01
    X = np.stack([y[i:i + T] for i in range(len(y) - T)])
    return X, y[T:]


def lstm_step(x, h, c, W_ih, W_hh, b):                 # 02: gate order i, f, g, o
    i, f, g, o = (x @ W_ih.T + h @ W_hh.T + b).chunk(4, dim=1)
    c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    return torch.sigmoid(o) * torch.tanh(c), c


def attention(Q, K, V, mask=None):                     # 03
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ V, weights


def sinusoidal_pe(T, d):                               # 04
    pos = torch.arange(T, dtype=torch.float32)[:, None]
    angle = pos / 10000 ** (torch.arange(0, d, 2, dtype=torch.float32)[None] / d)
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
    return pe


def patchify(x, p):                                    # 05
    N, C, H, W = x.shape
    x = x.reshape(N, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(N, (H // p) * (W // p), C * p * p)
