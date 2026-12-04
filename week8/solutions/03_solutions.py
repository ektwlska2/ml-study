"""Week 8 · 03 solutions. Look only after a real attempt."""
import math
import numpy as np
import torch
import torch.nn as nn


def adam(w, g, st, lr, b1=0.9, b2=0.999, eps=1e-8):    # booklet 14: st keeps t, m, s between steps
    st["t"] = st.get("t", 0) + 1
    st["m"] = b1 * st.get("m", 0) + (1 - b1) * g       # direction
    st["s"] = b2 * st.get("s", 0) + (1 - b2) * g ** 2  # scale
    m_hat, s_hat = st["m"] / (1 - b1 ** st["t"]), st["s"] / (1 - b2 ** st["t"])
    return w - lr * m_hat / (np.sqrt(s_hat) + eps)


def attention(Q, K, V, mask=None):                     # Q, K: (N, T, d_k), V: (N, T, d_v)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])     # (N, T, T)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))           # True = not allowed
    weights = torch.softmax(scores, dim=-1)                       # each row adds to 1
    return weights @ V, weights


def causal_mask(T):                                    # True above the diagonal: the future
    return torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)


class SelfAttention(nn.Module):                        # one head
    def __init__(self, d):
        super().__init__()
        self.Wq, self.Wk, self.Wv = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.Wo = nn.Linear(d, d)

    def forward(self, x, mask=None):                   # x: (N, T, d)
        out, w = attention(self.Wq(x), self.Wk(x), self.Wv(x), mask)
        return self.Wo(out), w
