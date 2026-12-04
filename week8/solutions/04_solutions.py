"""Week 8 · 04 solutions. Look only after a real attempt."""
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):                        # booklet 17.4: out = x + F(x)
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(x)))


def sinusoidal_pe(T, d):                               # PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(...)
    pos = torch.arange(T, dtype=torch.float32)[:, None]            # (T, 1)
    i2 = torch.arange(0, d, 2, dtype=torch.float32)[None]          # (1, d/2): the even indices 2i
    angle = pos / 10000 ** (i2 / d)                                 # (T, d/2) by broadcasting
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
    return pe


def split_heads(x, h):                                 # (N, T, d) -> (N, h, T, d/h)
    N, T, d = x.shape
    return x.view(N, T, h, d // h).transpose(1, 2)


class Block(nn.Module):                                # pre-norm Transformer encoder block
    def __init__(self, d, heads, d_ff):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Linear(d_ff, d))

    def forward(self, x):                              # x: (N, T, d)
        h = self.ln1(x)
        z = x + self.attn(h, h, h)[0]                  # each token reads the others
        return z + self.mlp(self.ln2(z))               # each token thinks alone
