"""Week 8 · 06 Part II solutions. Look only after marking yourself."""
import numpy as np
from sklearn.tree import DecisionTreeRegressor


def gboost(X, y, n_trees, lr):                         # booklet 5.3: gradient boosting, squared loss
    F = np.full(len(y), y.mean())                      # F_0 = mean of y
    trees = []
    for _ in range(n_trees):
        tree = DecisionTreeRegressor(max_depth=3).fit(X, y - F)   # fit the residuals
        F = F + lr * tree.predict(X)
        trees.append(tree)
    return y.mean(), trees


def batchnorm(X, gamma, beta, eps=1e-5):               # booklet 17.2: each COLUMN over the batch
    mu, var = X.mean(axis=0), X.var(axis=0)
    return gamma * (X - mu) / np.sqrt(var + eps) + beta


def rnn_states(x, Wx, Wh, b):                          # x: (T, d) one sequence -> (T, h)
    h, H = np.zeros(Wh.shape[0]), []
    for x_t in x:
        h = np.tanh(Wx @ x_t + Wh @ h + b)
        H.append(h)
    return np.array(H)


def attention_np(Q, K, V, causal=False):               # Q, K: (T, d_k), V: (T, d_v)
    S = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        S = np.where(np.triu(np.ones_like(S), k=1) == 1, -np.inf, S)
    A = np.exp(S - S.max(axis=1, keepdims=True))       # subtract the row max: no overflow, same softmax
    A = A / A.sum(axis=1, keepdims=True)
    return A @ V


def patchify_np(img, p):                               # (H, W) -> (patches, p*p)
    H, W = img.shape
    return img.reshape(H // p, p, W // p, p).transpose(0, 2, 1, 3).reshape(-1, p * p)
