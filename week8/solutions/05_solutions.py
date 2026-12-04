"""Week 8 · 05 solutions. Look only after a real attempt."""
import numpy as np
import torch
import torch.nn as nn


def ridge_fit(X, y, lam):                              # booklet 1.8: (X^T X + lam P)^-1 X^T y, intercept not penalized
    n, d = X.shape
    X1 = np.column_stack([np.ones(n), X])
    P = np.eye(d + 1)
    P[0, 0] = 0
    return np.linalg.solve(X1.T @ X1 + lam * P, X1.T @ y)


def patchify(x, p):                                    # (N, C, H, W) -> (N, (H/p)(W/p), C p p)
    N, C, H, W = x.shape
    x = x.reshape(N, C, H // p, p, W // p, p)          # (N, C, row block, row in, col block, col in)
    x = x.permute(0, 2, 4, 1, 3, 5)                    # (N, row block, col block, C, row in, col in)
    return x.reshape(N, (H // p) * (W // p), C * p * p)


def add_cls_and_pos(tokens, cls, pos):                 # tokens (N, n, d), cls (1, 1, d), pos (1, n+1, d)
    return torch.cat([cls.expand(len(tokens), -1, -1), tokens], dim=1) + pos


class ViT(nn.Module):
    def __init__(self, p=7, d=64, heads=4, layers=2, n_classes=10, img=28):
        super().__init__()
        n = (img // p) ** 2
        self.embed = nn.Conv2d(1, d, kernel_size=p, stride=p)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        z = self.embed(x).flatten(2).transpose(1, 2)
        z = torch.cat([self.cls.expand(len(x), -1, -1), z], dim=1) + self.pos
        return self.head(self.norm(self.encoder(z)[:, 0]))
