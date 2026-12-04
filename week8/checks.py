"""Exercise checkers for Week 8. Each notebook's setup cell runs `checks.load(globals(), "02")`, which defines `check(n)`.

The tests build random data every run and compare your function with a reference. Reading this file spoils the exercises."""

SUITES = {
"00": r'''
import torch
import torch.nn as nn
_rng = np.random.default_rng()

def _need(x):
    if x is None:
        raise TypeError("'NoneType' returned")
    return x

def _t1():
    m = _need(conv_ae())
    convs = [l for l in m if isinstance(l, nn.Conv2d)]
    ups = [l for l in m if isinstance(l, nn.ConvTranspose2d)]
    if len(convs) != 2 or len(ups) != 2 or not isinstance(list(m)[-1], nn.Sigmoid):
        return False
    if any(l.stride != (2, 2) for l in convs + ups):
        return False
    N = int(_rng.integers(1, 5))
    with torch.no_grad():
        mid = nn.Sequential(*list(m)[:4])(torch.rand(N, 1, 28, 28))
        out = m(torch.rand(N, 1, 28, 28))
    return tuple(mid.shape[2:]) == (7, 7) and tuple(out.shape) == (N, 1, 28, 28) and bool((out > 0).all() and (out < 1).all())

TESTS = {1: _t1}
''',
"01": r'''
import torch
import torch.nn as nn
_rng = np.random.default_rng()

def _need(x):
    if x is None:
        raise TypeError("'NoneType' returned")
    return x

def _t1():
    n, d = int(_rng.integers(20, 60)), int(_rng.integers(1, 5))
    X = _rng.normal(size=(n, d)); y = (_rng.random(n) < 0.5).astype(float); lr, steps = 0.3, int(_rng.integers(5, 40))
    w, b = np.zeros(d), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w = w - lr * X.T @ (p - y) / n
        b = b - lr * np.mean(p - y)
    w2, b2 = _need(logistic_gd(X, y, lr, steps))
    return np.allclose(w2, w) and np.isclose(float(b2), b)

def _t2():
    n, T = int(_rng.integers(8, 40)), int(_rng.integers(1, 7))
    y = _rng.normal(size=n)
    X, t = _need(make_windows(y, T))
    X, t = np.asarray(X), np.asarray(t)
    return X.shape == (n - T, T) and t.shape == (n - T,) and all(np.allclose(X[i], y[i:i + T]) and np.isclose(t[i], y[i + T]) for i in range(n - T))

def _t3():
    N, T, d, h = int(_rng.integers(1, 5)), int(_rng.integers(1, 6)), int(_rng.integers(1, 4)), int(_rng.integers(2, 6))
    rnn = nn.RNN(d, h, batch_first=True); X = torch.randn(N, T, d)
    with torch.no_grad():
        ref, _ = rnn(X)
        H = _need(rnn_forward(X, rnn.weight_ih_l0, rnn.weight_hh_l0, rnn.bias_ih_l0, rnn.bias_hh_l0))
    return tuple(H.shape) == (N, T, h) and torch.allclose(H, ref, atol=1e-5)

def _t4():
    h = int(_rng.integers(2, 10)); m = _need(RNNForecaster(h))
    want = [(h, 1), (h, h), (h,), (h,), (1, h), (1,)]
    if [tuple(p.shape) for p in m.parameters()] != want:
        return False
    x = torch.randn(int(_rng.integers(1, 6)), int(_rng.integers(2, 9)))
    with torch.no_grad():
        out = m(x)
        ref = m.head(m.rnn(x.unsqueeze(-1))[0][:, -1]).squeeze(-1)
    return tuple(out.shape) == (len(x),) and torch.allclose(out, ref, atol=1e-6)

TESTS = {i: globals()[f"_t{i}"] for i in range(1, 5)}
''',
"02": r'''
import torch
import torch.nn as nn
_rng = np.random.default_rng()

def _need(x):
    if x is None:
        raise TypeError("'NoneType' returned")
    return x

def _t1():
    grads = [_rng.normal(size=tuple(int(v) for v in _rng.integers(1, 4, int(_rng.integers(1, 3))))) for _ in range(int(_rng.integers(1, 4)))]
    m = float(_rng.uniform(0.1, 5))
    total = np.sqrt(sum((g ** 2).sum() for g in grads))
    ref = [g * min(1.0, m / (total + 1e-6)) for g in grads]
    out = _need(clip_by_global_norm(grads, m))
    return len(out) == len(ref) and all(np.allclose(a, b) for a, b in zip(out, ref))

def _t2():
    N, d, h = int(_rng.integers(1, 5)), int(_rng.integers(1, 4)), int(_rng.integers(1, 6))
    cell = nn.LSTMCell(d, h); x, h0, c0 = torch.randn(N, d), torch.randn(N, h), torch.randn(N, h)
    with torch.no_grad():
        h_ref, c_ref = cell(x, (h0, c0))
        h1, c1 = _need(lstm_step(x, h0, c0, cell.weight_ih, cell.weight_hh, cell.bias_ih + cell.bias_hh))
    return torch.allclose(h1, h_ref, atol=1e-5) and torch.allclose(c1, c_ref, atol=1e-5)

def _t3():
    N, d, h = int(_rng.integers(1, 5)), int(_rng.integers(1, 4)), int(_rng.integers(1, 6))
    cell = nn.GRUCell(d, h); x, h0 = torch.randn(N, d), torch.randn(N, h)
    with torch.no_grad():
        ref = cell(x, h0)
        out = _need(gru_step(x, h0, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh))
    return torch.allclose(out, ref, atol=1e-5)

def _t4():
    h = int(_rng.integers(2, 10)); m = _need(LSTMForecaster(h))
    want = [(4 * h, 1), (4 * h, h), (4 * h,), (4 * h,), (1, h), (1,)]
    if [tuple(p.shape) for p in m.parameters()] != want:
        return False
    x = torch.randn(int(_rng.integers(1, 6)), int(_rng.integers(2, 9)))
    with torch.no_grad():
        out = m(x)
        ref = m.head(m.lstm(x.unsqueeze(-1))[0][:, -1]).squeeze(-1)
    return tuple(out.shape) == (len(x),) and torch.allclose(out, ref, atol=1e-6)

TESTS = {i: globals()[f"_t{i}"] for i in range(1, 5)}
''',
"03": r'''
import math
import torch
import torch.nn as nn
_rng = np.random.default_rng()

def _need(x):
    if x is None:
        raise TypeError("'NoneType' returned")
    return x

def _t1():
    w0 = _rng.normal(size=int(_rng.integers(1, 5))); lr = float(_rng.uniform(0.01, 0.3))
    gs = [_rng.normal(size=w0.shape) for _ in range(int(_rng.integers(1, 6)))]
    w, st = w0.copy(), {}
    w_ref, m, s = w0.copy(), 0, 0
    for t, g in enumerate(gs, 1):
        w = _need(adam(w, g, st, lr))
        m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g ** 2
        w_ref = w_ref - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
    return np.allclose(w, w_ref)

def _ref_att(Q, K, V, mask=None):
    S = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    if mask is not None:
        S = S.masked_fill(mask, float("-inf"))
    A = torch.softmax(S, dim=-1)
    return A @ V, A

def _t2():
    N, T, dk, dv = int(_rng.integers(1, 4)), int(_rng.integers(1, 6)), int(_rng.integers(1, 5)), int(_rng.integers(1, 5))
    Q, K, V = torch.randn(N, T, dk), torch.randn(N, T, dk), torch.randn(N, T, dv)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1) if _rng.random() < 0.5 else None
    out = _need(attention(Q, K, V, mask))
    o, a = out
    ro, ra = _ref_att(Q, K, V, mask)
    return torch.allclose(o, ro, atol=1e-5) and torch.allclose(a, ra, atol=1e-6)

def _t3():
    T = int(_rng.integers(1, 8))
    m = _need(causal_mask(T))
    return m.dtype == torch.bool and tuple(m.shape) == (T, T) and torch.equal(m, torch.triu(torch.ones(T, T, dtype=torch.bool), 1))

def _t4():
    d = int(_rng.integers(2, 9)); sa = _need(SelfAttention(d))
    for nm in ("Wq", "Wk", "Wv", "Wo"):
        if not isinstance(getattr(sa, nm, None), nn.Linear):
            return False
    x = torch.randn(int(_rng.integers(1, 4)), int(_rng.integers(1, 6)), d)
    T = x.shape[1]; mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    with torch.no_grad():
        out, w = sa(x, mask)
        o, a = _ref_att(sa.Wq(x), sa.Wk(x), sa.Wv(x), mask)
    return torch.allclose(out, sa.Wo(o), atol=1e-5) and torch.allclose(w, a, atol=1e-6)

TESTS = {i: globals()[f"_t{i}"] for i in range(1, 5)}
''',
"04": r'''
import math
import torch
import torch.nn as nn
_rng = np.random.default_rng()

def _need(x):
    if x is None:
        raise TypeError("'NoneType' returned")
    return x

def _t1():
    d = int(_rng.integers(2, 9)); b = _need(ResidualBlock(d))
    if not (isinstance(getattr(b, "fc1", None), nn.Linear) and isinstance(getattr(b, "fc2", None), nn.Linear)):
        return False
    x = torch.randn(int(_rng.integers(1, 5)), d)
    with torch.no_grad():
        return torch.allclose(b(x), x + b.fc2(torch.relu(b.fc1(x))), atol=1e-6)

def _t2():
    T, d = int(_rng.integers(1, 30)), 2 * int(_rng.integers(1, 9))
    pe = _need(sinusoidal_pe(T, d))
    pos = torch.arange(T, dtype=torch.float32)[:, None]; i2 = torch.arange(0, d, 2, dtype=torch.float32)[None]
    ang = pos / 10000 ** (i2 / d); ref = torch.zeros(T, d); ref[:, 0::2], ref[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return tuple(pe.shape) == (T, d) and torch.allclose(pe, ref, atol=1e-5)

def _t3():
    N, T, h, dh = int(_rng.integers(1, 4)), int(_rng.integers(1, 6)), int(_rng.integers(1, 5)), int(_rng.integers(1, 5))
    x = torch.randn(N, T, h * dh)
    out = _need(split_heads(x, h))
    return tuple(out.shape) == (N, h, T, dh) and all(torch.equal(out[:, k], x[:, :, k * dh:(k + 1) * dh]) for k in range(h))

def _t4():
    heads = int(_rng.integers(1, 4)); d = heads * int(_rng.integers(1, 5)); dff = int(_rng.integers(2, 20))
    blk = _need(Block(d, heads, dff))
    n = sum(p.numel() for p in blk.parameters())
    if n != 4 * d * d + 4 * d + 2 * d * dff + dff + d + 4 * d:
        return False
    x = torch.randn(int(_rng.integers(1, 4)), int(_rng.integers(1, 6)), d)
    with torch.no_grad():
        h = blk.ln1(x); z = x + blk.attn(h, h, h)[0]
        ref = z + blk.mlp(blk.ln2(z))
        return torch.allclose(blk(x), ref, atol=1e-5)

TESTS = {i: globals()[f"_t{i}"] for i in range(1, 5)}
''',
"05": r'''
import torch
import torch.nn as nn
_rng = np.random.default_rng()

def _need(x):
    if x is None:
        raise TypeError("'NoneType' returned")
    return x

def _t1():
    n, d = int(_rng.integers(8, 30)), int(_rng.integers(1, 5))
    X = _rng.normal(size=(n, d)); y = _rng.normal(size=n); lam = float(_rng.uniform(0.1, 20))
    X1 = np.column_stack([np.ones(n), X]); P = np.eye(d + 1); P[0, 0] = 0
    ref = np.linalg.solve(X1.T @ X1 + lam * P, X1.T @ y)
    return np.allclose(np.asarray(_need(ridge_fit(X, y, lam))), ref)

def _t2():
    N, C, p = int(_rng.integers(1, 4)), int(_rng.integers(1, 4)), int(_rng.integers(1, 5))
    H, W = p * int(_rng.integers(1, 5)), p * int(_rng.integers(1, 5))
    x = torch.randn(N, C, H, W)
    out = _need(patchify(x, p))
    if tuple(out.shape) != (N, (H // p) * (W // p), C * p * p):
        return False
    k = 0
    for r in range(H // p):
        for c in range(W // p):
            if not torch.equal(out[:, k], x[:, :, r * p:(r + 1) * p, c * p:(c + 1) * p].reshape(N, -1)):
                return False
            k += 1
    return True

def _t3():
    N, n, d = int(_rng.integers(1, 4)), int(_rng.integers(1, 6)), int(_rng.integers(1, 6))
    tok, cls, pos = torch.randn(N, n, d), torch.randn(1, 1, d), torch.randn(1, n + 1, d)
    out = _need(add_cls_and_pos(tok, cls, pos))
    return tuple(out.shape) == (N, n + 1, d) and torch.allclose(out[:, 0], (cls[0, 0] + pos[0, 0]).expand(N, d)) and torch.allclose(out[:, 1:], tok + pos[:, 1:])

def _t4():
    m = _need(ViT())
    shapes = {k: tuple(v.shape) for k, v in m.state_dict().items()}
    want = {"embed.weight": (64, 1, 7, 7), "cls": (1, 1, 64), "pos": (1, 17, 64), "head.weight": (10, 64)}
    if any(shapes.get(k) != v for k, v in want.items()):
        return False
    if sum(p.numel() for p in m.parameters()) != 72074:
        return False
    x = torch.rand(int(_rng.integers(1, 4)), 1, 28, 28)
    with torch.no_grad():
        z = m.embed(x).flatten(2).transpose(1, 2)
        z = torch.cat([m.cls.expand(len(x), -1, -1), z], dim=1) + m.pos
        ref = m.head(m.norm(m.encoder(z)[:, 0]))
        return torch.allclose(m(x), ref, atol=1e-5)

TESTS = {i: globals()[f"_t{i}"] for i in range(1, 5)}
''',
"06": r'''
import torch
from sklearn.tree import DecisionTreeRegressor
_rng = np.random.default_rng()

def _need(x):
    if x is None:
        raise TypeError("'NoneType' returned")
    return x

def _t1():
    n, d = int(_rng.integers(30, 80)), int(_rng.integers(1, 4))
    X = _rng.normal(size=(n, d)); y = np.sin(X[:, 0]) + 0.1 * _rng.normal(size=n)
    m, lr = int(_rng.integers(2, 8)), float(_rng.uniform(0.05, 0.5))
    F = np.full(n, y.mean())
    for _ in range(m):
        F = F + lr * DecisionTreeRegressor(max_depth=3).fit(X, y - F).predict(X)
    F0, trees = _need(gboost(X, y, m, lr))
    return len(trees) == m and np.allclose(F0 + lr * sum(t.predict(X) for t in trees), F)

def _t2():
    X = _rng.normal(size=(int(_rng.integers(2, 9)), int(_rng.integers(1, 5)))) * 3 + 1
    g, b = _rng.normal(size=X.shape[1]), _rng.normal(size=X.shape[1])
    ref = g * (X - X.mean(axis=0)) / np.sqrt(X.var(axis=0) + 1e-5) + b
    return np.allclose(_need(batchnorm(X, g, b)), ref)

def _t3():
    T, d, h = int(_rng.integers(1, 7)), int(_rng.integers(1, 4)), int(_rng.integers(1, 5))
    x, Wx, Wh, b = _rng.normal(size=(T, d)), _rng.normal(size=(h, d)), _rng.normal(size=(h, h)), _rng.normal(size=h)
    hs, H = np.zeros(h), []
    for t in range(T):
        hs = np.tanh(Wx @ x[t] + Wh @ hs + b); H.append(hs)
    out = np.asarray(_need(rnn_states(x, Wx, Wh, b)))
    return out.shape == (T, h) and np.allclose(out, np.array(H))

def _t4():
    T, dk, dv = int(_rng.integers(1, 7)), int(_rng.integers(1, 5)), int(_rng.integers(1, 5))
    Q, K, V = _rng.normal(size=(T, dk)), _rng.normal(size=(T, dk)), _rng.normal(size=(T, dv))
    causal = bool(_rng.random() < 0.5)
    S = Q @ K.T / np.sqrt(dk)
    if causal:
        S = np.where(np.triu(np.ones((T, T)), 1) == 1, -np.inf, S)
    A = np.exp(S - S.max(axis=1, keepdims=True)); A = A / A.sum(axis=1, keepdims=True)
    return np.allclose(_need(attention_np(Q, K, V, causal)), A @ V)

def _t5():
    p = int(_rng.integers(1, 5)); H, W = p * int(_rng.integers(1, 5)), p * int(_rng.integers(1, 5))
    img = _rng.normal(size=(H, W))
    out = np.asarray(_need(patchify_np(img, p)))
    ref = np.array([img[r * p:(r + 1) * p, c * p:(c + 1) * p].ravel() for r in range(H // p) for c in range(W // p)])
    return out.shape == ref.shape and np.allclose(out, ref)

TESTS = {i: globals()[f"_t{i}"] for i in range(1, 6)}
''',
"07": r'''
import math
import torch
import torch.nn as nn
_rng = np.random.default_rng()

def _need(x):
    if x is None:
        raise TypeError("'NoneType' returned")
    return x

def _t1():
    n, T = int(_rng.integers(8, 40)), int(_rng.integers(1, 7))
    y = _rng.normal(size=n)
    X, t = _need(make_windows(y, T)); X, t = np.asarray(X), np.asarray(t)
    return X.shape == (n - T, T) and t.shape == (n - T,) and all(np.allclose(X[i], y[i:i + T]) and np.isclose(t[i], y[i + T]) for i in range(n - T))

def _t2():
    N, d, h = int(_rng.integers(1, 5)), int(_rng.integers(1, 4)), int(_rng.integers(1, 6))
    cell = nn.LSTMCell(d, h); x, h0, c0 = torch.randn(N, d), torch.randn(N, h), torch.randn(N, h)
    with torch.no_grad():
        h_ref, c_ref = cell(x, (h0, c0))
        h1, c1 = _need(lstm_step(x, h0, c0, cell.weight_ih, cell.weight_hh, cell.bias_ih + cell.bias_hh))
    return torch.allclose(h1, h_ref, atol=1e-5) and torch.allclose(c1, c_ref, atol=1e-5)

def _t3():
    N, T, dk, dv = int(_rng.integers(1, 4)), int(_rng.integers(1, 6)), int(_rng.integers(1, 5)), int(_rng.integers(1, 5))
    Q, K, V = torch.randn(N, T, dk), torch.randn(N, T, dk), torch.randn(N, T, dv)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1) if _rng.random() < 0.5 else None
    S = Q @ K.transpose(-2, -1) / math.sqrt(dk)
    if mask is not None:
        S = S.masked_fill(mask, float("-inf"))
    A = torch.softmax(S, dim=-1)
    o, a = _need(attention(Q, K, V, mask))
    return torch.allclose(o, A @ V, atol=1e-5) and torch.allclose(a, A, atol=1e-6)

def _t4():
    T, d = int(_rng.integers(1, 30)), 2 * int(_rng.integers(1, 9))
    pe = _need(sinusoidal_pe(T, d))
    pos = torch.arange(T, dtype=torch.float32)[:, None]; i2 = torch.arange(0, d, 2, dtype=torch.float32)[None]
    ang = pos / 10000 ** (i2 / d); ref = torch.zeros(T, d); ref[:, 0::2], ref[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return tuple(pe.shape) == (T, d) and torch.allclose(pe, ref, atol=1e-5)

def _t5():
    N, C, p = int(_rng.integers(1, 4)), int(_rng.integers(1, 4)), int(_rng.integers(1, 5))
    H, W = p * int(_rng.integers(1, 5)), p * int(_rng.integers(1, 5))
    x = torch.randn(N, C, H, W)
    out = _need(patchify(x, p))
    ref = torch.stack([x[:, :, r * p:(r + 1) * p, c * p:(c + 1) * p].reshape(N, -1) for r in range(H // p) for c in range(W // p)], dim=1)
    return tuple(out.shape) == tuple(ref.shape) and torch.equal(out, ref)

TESTS = {i: globals()[f"_t{i}"] for i in range(1, 6)}
''',
}

CHECK_HELPER = r'''
def check(n):
    """Run the hidden tests for exercise n and say whether they pass."""
    try:
        ok = bool(TESTS[n]())
        print(f"Exercise {n}: " + ("PASS" if ok else "not right yet. A test case gives the wrong answer (re-read the description and try the edge cases)"))
    except NameError as e:
        print(f"Exercise {n}: run the cell with your code first ({e})")
    except TypeError as e:
        if "NoneType" in str(e):
            print(f"Exercise {n}: something returned None. Not written yet, or a missing `return`?")
        elif "takes no arguments" in str(e):
            print(f"Exercise {n}: your class has no __init__ yet, or its __init__ doesn't take these inputs ({e})")
        else:
            print(f"Exercise {n}: your code raised TypeError: {e}")
    except AttributeError as e:
        if "'NoneType'" in str(e):
            print(f"Exercise {n}: something returned None. Not written yet, or a missing `return`?")
        else:
            print(f"Exercise {n}: a method or attribute is missing: {e}. Check the spelling, `self.`, and super().__init__()")
    except Exception as e:
        print(f"Exercise {n}: your code raised {type(e).__name__}: {e}")
'''


def load(g, notebook):
    exec("import numpy as np", g)
    exec(SUITES[notebook], g)
    exec(CHECK_HELPER, g)
