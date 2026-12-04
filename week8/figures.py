"""Picture helpers and shared models for Week 8. Each fig_ function draws one figure from the lessons.

You don't need to read this file to follow the lessons. Shared tools (colours, the formula-code picture, flow maps) are in fig_common.py.
The models the lessons load (rnn.pt, lstm.pt, gru.pt, tf.pt, vit.pt) are made by the train_* functions below,
with exactly the code shown in the notebooks, so the numbers match.
"""
import json
import os
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle
from fig_common import *  # noqa: F401,F403
from fig_common import _arrow, _canvas, _table, _draw_run  # noqa: F401

warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")
PALE = ["#d7e6f6", "#fde2c8", "#dcefe3", "#ebe0f3", "#f6d5d5", "#e4e4e4"]
RED = "#c0392b"
INK = "#1b2430"
SUB = "#3d4652"
YEL = "#fff1a8"
# one colour per role, all week: blue = the input sequence, orange = learned weights, green = hidden state / memory,
# purple = attention weights, red = gradients and errors, yellow = the query (the token asking)
IN_FC, W_FC, H_FC, ATT_FC = PALE[0], PALE[1], PALE[2], PALE[3]
MNIST_ROOT = "../week5/data"          # MNIST was downloaded in Week 5; nothing is downloaded twice
FORECAST_JSON = "forecast_results.json"


def _f(v, d=3):
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _box(ax, x, y, text, fc, w=1.5, h=0.75, fs=10, ec="#33404d", bold=False, lw=1.2, color=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4, fontweight="bold" if bold else "normal", color=color)


def _arr(ax, a, b, color="#5b6675", lw=1.5, text=None, fs=9, rad=0.0, style="-|>", ls="-", tcolor=None, toff=(0, 0.12), zorder=2):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0,
                                                    connectionstyle=f"arc3,rad={rad}"), zorder=zorder)
    if text:
        ax.text((a[0] + b[0]) / 2 + toff[0], (a[1] + b[1]) / 2 + toff[1], text, ha="center", va="bottom", fontsize=fs, color=tcolor or color)


def _img(ax, im, title=None, fs=9, cmap="gray_r", vmin=0, vmax=1):
    ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#c0c6cc")
    if title:
        ax.set_title(title, fontsize=fs)


def _off(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.axis("off")


def _grid(ax, ox, oy, M, cell, fcs=None, ecs=None, fs=11, bold=False, digits=2, lw=1.0, fmt=None):
    """Draw matrix M with its top-left corner at (ox, oy); y grows upward, rows go down."""
    M = np.atleast_2d(M)
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            fc = fcs[r][c] if isinstance(fcs, list) else (fcs or "white")
            ec = ecs[r][c] if isinstance(ecs, list) else (ecs or "#9aa3ad")
            ax.add_patch(Rectangle((ox + c * cell, oy - (r + 1) * cell), cell, cell, fc=fc, ec=ec, lw=lw, zorder=2))
            v = M[r, c]
            s = fmt(v) if fmt else (v if isinstance(v, str) else _f(v, digits))
            if s != "":
                ax.text(ox + c * cell + cell / 2, oy - r * cell - cell / 2, s, ha="center", va="center", fontsize=fs,
                        fontweight="bold" if bold else "normal", zorder=3, color=INK)


# ================================================================== data: an hourly power-load series
def load_series(days=120, seed=0):
    """A factory's hourly electricity use (kW) over 120 days: a daytime peak on weekdays, a smaller one at weekends, a slow upward trend, noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(days * 24)
    hour, weekday = t % 24, (t // 24) % 7
    work = ((hour >= 8) & (hour < 18)).astype(float)
    daily = 20 * np.exp(-((hour - 13) / 4.0) ** 2) + 8 * work
    week = np.where(weekday >= 5, 0.45, 1.0)
    y = 40 + week * daily + 0.03 * t / 24 + rng.normal(0, 2.0, len(t))
    return y.astype(np.float32)


def make_windows(y, T):
    """Every run of T consecutive values, and the value right after it: X (n - T, T), t (n - T,)."""
    X = np.stack([y[i:i + T] for i in range(len(y) - T)])
    return X, y[T:]


SPLIT = 100 * 24                       # the first 100 days train, the last 20 days test


def load_data(T=24):
    """Standardized windows. Returns X_tr, t_tr, X_te, t_te as float32 tensors, and (mu, sd) to turn predictions back into kW."""
    import torch
    y = load_series()
    mu, sd = float(y[:SPLIT].mean()), float(y[:SPLIT].std())
    X, t = make_windows((y - mu) / sd, T)
    n_tr = SPLIT - T                                     # windows whose target lies in the first 100 days
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    return f(X[:n_tr]), f(t[:n_tr]), f(X[n_tr:]), f(t[n_tr:]), (mu, sd)


# ================================================================== models
def make_forecaster(kind, h=32):
    import torch.nn as nn

    class Forecaster(nn.Module):
        def __init__(self):
            super().__init__()
            cell = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
            self.rnn = cell(input_size=1, hidden_size=h, batch_first=True)
            self.head = nn.Linear(h, 1)

        def forward(self, x):                            # x: (N, T) hours
            out, _ = self.rnn(x.unsqueeze(-1))           # (N, T, 1) -> out (N, T, h)
            return self.head(out[:, -1]).squeeze(-1)     # the last hidden state -> one number
    return Forecaster()


def train_forecaster(model, X, t, epochs=30, lr=1e-2):
    """The training loop of 01 §5 (seed the RNG BEFORE building the model, as the notebook does)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    loader = DataLoader(TensorDataset(X, t), batch_size=64, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for xb, tb in loader:
            loss = nn.functional.mse_loss(model(xb), tb)
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def sinusoidal_pe(T, d):
    """The Transformer paper's position code: PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(same)."""
    import torch
    pos = torch.arange(T, dtype=torch.float32)[:, None]
    i2 = torch.arange(0, d, 2, dtype=torch.float32)[None]
    angle = pos / 10000 ** (i2 / d)
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
    return pe


def make_tf_forecaster(T=24, d=32, heads=4):
    import torch.nn as nn

    class TFForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(1, d)                 # one hour's load -> d numbers
            self.register_buffer("pe", sinusoidal_pe(T, d))
            self.block = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.head = nn.Linear(d, 1)

        def forward(self, x):                            # x: (N, T)
            z = self.embed(x.unsqueeze(-1)) + self.pe    # (N, T, d)
            z = self.block(z)
            return self.head(z[:, -1]).squeeze(-1)       # the last hour's output -> the next hour
    return TFForecaster()


def _path(name):
    return name


def load_forecaster(kind):
    import torch
    if not os.path.exists(_path(f"{kind}.pt")):
        X_tr, t_tr, _, _, _ = load_data()
        torch.manual_seed(0)                             # the seed-0 run of forecast_table()
        m = make_tf_forecaster() if kind == "tf" else make_forecaster(kind)
        torch.save(train_forecaster(m, X_tr, t_tr, lr=LR[kind]).state_dict(), _path(f"{kind}.pt"))
    m = make_tf_forecaster() if kind == "tf" else make_forecaster(kind)
    m.load_state_dict(torch.load(_path(f"{kind}.pt")))
    return m.eval()


def mae_kw(pred, t, sd):
    return float((pred - t).abs().mean()) * sd


SEEDS = range(5)
LR = {"rnn": 1e-2, "gru": 1e-2, "lstm": 1e-2, "tf": 3e-3}


def forecast_table():
    """Test-set mean absolute error (kW) of every forecaster in 01–04, each network trained with 5 seeds.
    Saves the seed-0 model of each kind as <kind>.pt. Cached in forecast_results.json."""
    if os.path.exists(FORECAST_JSON):
        return json.load(open(FORECAST_JSON))
    import torch
    from sklearn.linear_model import LinearRegression
    X_tr, t_tr, X_te, t_te, (mu, sd) = load_data()
    res = {"last hour": {"mean": mae_kw(X_te[:, -1], t_te, sd)}, "same hour yesterday": {"mean": mae_kw(X_te[:, 0], t_te, sd)}}
    lin = LinearRegression().fit(X_tr.numpy(), t_tr.numpy())
    res["linear (24 lags)"] = {"mean": mae_kw(torch.tensor(lin.predict(X_te.numpy())), t_te, sd)}
    for kind, name in [("rnn", "RNN"), ("gru", "GRU"), ("lstm", "LSTM"), ("tf", "Transformer")]:
        runs = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = make_tf_forecaster() if kind == "tf" else make_forecaster(kind)
            train_forecaster(m, X_tr, t_tr, lr=LR[kind])
            if seed == 0:
                torch.save(m.state_dict(), _path(f"{kind}.pt"))
            with torch.no_grad():
                runs.append(mae_kw(m(X_te), t_te, sd))
        res[name] = {"mean": float(np.mean(runs)), "std": float(np.std(runs)), "runs": [round(r, 2) for r in runs]}
    for v in res.values():
        v["mean"] = round(v["mean"], 2)
        if "std" in v:
            v["std"] = round(v["std"], 2)
    json.dump(res, open(FORECAST_JSON, "w"), indent=1)
    return res


def mnist_images():
    """MNIST as images: X_tr (60000, 1, 28, 28), y_tr, X_te (10000, 1, 28, 28), y_te. Pixels in [0, 1]."""
    from torchvision import datasets
    tr = datasets.MNIST(root=MNIST_ROOT, train=True, download=True)
    te = datasets.MNIST(root=MNIST_ROOT, train=False, download=True)
    f = lambda d: d.data.float().div(255).unsqueeze(1)
    return f(tr), tr.targets.clone(), f(te), te.targets.clone()


def make_vit(p=7, d=64, heads=4, layers=2, n_classes=10, img=28):
    import torch
    import torch.nn as nn

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            n = (img // p) ** 2                                          # 16 patches
            self.embed = nn.Conv2d(1, d, kernel_size=p, stride=p)        # = one Linear(p*p, d) applied to every patch
            self.cls = nn.Parameter(torch.zeros(1, 1, d))                # the [CLS] token
            self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)     # one learned vector per position
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, n_classes)

        def forward(self, x):                                            # x: (N, 1, 28, 28)
            z = self.embed(x).flatten(2).transpose(1, 2)                 # (N, d, 4, 4) -> (N, 16, d)
            z = torch.cat([self.cls.expand(len(x), -1, -1), z], dim=1) + self.pos   # (N, 17, d)
            z = self.encoder(z)
            return self.head(self.norm(z[:, 0]))                         # read the answer off [CLS]
    return ViT()


def train_vit(epochs=10, seed=0):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    X_tr, y_tr, _, _ = mnist_images()
    torch.manual_seed(seed)
    model = make_vit()
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=128, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for xb, yb in loader:
            loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def load_vit():
    import torch
    if not os.path.exists("vit.pt"):
        torch.save(train_vit().state_dict(), "vit.pt")
    m = make_vit()
    m.load_state_dict(torch.load("vit.pt"))
    return m.eval()


def vit_cls_attention(model, x):
    """Attention weights of [CLS] over the 16 patches in the LAST encoder layer, averaged over heads: (N, 16)."""
    import torch
    with torch.no_grad():
        z = model.embed(x).flatten(2).transpose(1, 2)
        z = torch.cat([model.cls.expand(len(x), -1, -1), z], dim=1) + model.pos
        layers = model.encoder.layers
        for layer in layers[:-1]:
            z = layer(z)
        last = layers[-1]
        q = last.norm1(z)
        _, w = last.self_attn(q, q, q, need_weights=True, average_attn_weights=True)
    return w[:, 0, 1:]


# ================================================================== 00 · review
def fig_week8_map():
    flow({"A": (14, 72, "this week", "sequences → attention → ViT", "grey"),
          "B": (42, 72, "01 RNN", "a memory h passed along", "blue"),
          "C": (70, 72, "02 LSTM / GRU", "gates keep the memory alive", "blue"),
          "D": (70, 30, "03 attention", "look back at every step", "purple"),
          "E": (42, 30, "04 Transformer", "attention + MLP, stacked", "orange"),
          "F": (14, 30, "05 ViT", "an image as 16 tokens", "green")},
         [("A", "B", ""), ("B", "C", "memory fades"), ("C", "D", "still one step at a time"), ("D", "E", "build a block"), ("E", "F", "patches as tokens")],
         size=(12, 4.6), title="Week 8: from reading a sequence one step at a time to looking at all of it at once")


def fig_convT_stamps():
    """ConvTranspose2d(1, 1, 3, stride=2) on a 2 × 2 input, kernel of 1s: each input value stamps value × kernel; overlaps add."""
    import torch
    import torch.nn.functional as F
    x = np.array([[1.0, 2.0], [3.0, 4.0]]); K = np.ones((3, 3))
    full = F.conv_transpose2d(torch.tensor(x)[None, None], torch.tensor(K)[None, None], stride=2)[0, 0].numpy()
    cols = [[PALE[0], PALE[1]], [PALE[2], PALE[3]]]; eds = [[C0, C1], [C2, C3]]
    fig, ax = plt.subplots(figsize=(15.5, 5.8)); ax.set_xlim(0, 15.5); ax.set_ylim(-1.6, 4.0); _off(ax)
    _grid(ax, 0.2, 3.1, x, 0.6, cols, eds, fs=12, bold=True, lw=1.6); ax.text(0.8, 3.25, "input x (2, 2)", ha="center", va="bottom", fontsize=10, fontweight="bold")
    _grid(ax, 0.35, 1.3, K, 0.3, fs=8); ax.text(0.8, 1.45, "kernel (3, 3), all 1", ha="center", fontsize=9)
    c = 0.34
    for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        ox = 2.0 + k * 2.55
        M = np.full((5, 5), "", dtype=object); fc = [["white"] * 5 for _ in range(5)]; ec = [["#d5d9de"] * 5 for _ in range(5)]
        for r in range(3):
            for q in range(3):
                M[2 * i + r, 2 * j + q] = _f(x[i, j]); fc[2 * i + r][2 * j + q] = cols[i][j]; ec[2 * i + r][2 * j + q] = eds[i][j]
        _grid(ax, ox, 3.1, M, c, fc, ec, fs=9)
        ax.text(ox + 2.5 * c, 3.25, f"x[{i},{j}] = {_f(x[i, j])}\nrows {2 * i}–{2 * i + 2}, cols {2 * j}–{2 * j + 2}", ha="center", va="bottom", fontsize=9, color=eds[i][j], fontweight="bold")
        ax.text(ox + 2.5 * c + 1.27, 3.1 - 2.5 * c, "+" if k < 3 else "=", ha="center", va="center", fontsize=18, color=SUB)
    ox = 12.3; cnt = np.zeros((5, 5))
    for i in range(2):
        for j in range(2):
            cnt[2 * i:2 * i + 3, 2 * j:2 * j + 3] += 1
    shade = {1: "white", 2: "#eef0f3", 4: "#d9dde3"}
    _grid(ax, ox, 3.1, full, 0.5, [[shade[int(cnt[r, q])] for q in range(5)] for r in range(5)], fs=11, bold=True)
    ax.text(ox + 1.25, 3.3, "output (5, 5)\n= the four stamps added", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(ox + 1.25, 0.2, "centre cell: 1 + 2 + 3 + 4 = 10\n(all four stamps cover it)", ha="center", va="top", fontsize=9.5, color=SUB)
    ax.text(6.9, 0.95, "neighbouring input values are placed s = 2 cells apart, so their 3-wide stamps overlap on one row or column",
            ha="center", fontsize=10, color=SUB)
    ax.text(7.7, -0.3, "size along one side  =  (n − 1)·s + k  =  (2 − 1)·2 + 3  =  5", ha="center", fontsize=12.5, fontweight="bold", color=INK)
    ax.text(7.7, -1.05, "(n − 1)·s: where the last stamp starts        + k: the last stamp's own width", ha="center", fontsize=10, color=SUB)
    ax.set_title("ConvTranspose2d(1, 1, kernel_size=3, stride=2): every input value stamps a scaled copy of the kernel, and overlapping stamps add up",
                 fontsize=11, fontweight="bold")
    plt.show()


def fig_convT_size(n=7, k=3, s=2, p=1, op=1):
    """The output size (n − 1)s − 2p + k + output_padding along one side, drawn as a strip of cells."""
    full = (n - 1) * s + k
    out = full - 2 * p + op
    fig, ax = plt.subplots(figsize=(15, 5.4)); ax.set_xlim(-0.6, full + op + 1.5); ax.set_ylim(-4.2, n * 0.0 + 4.6); _off(ax)
    cw = 1.0
    for j in range(n):                                   # the stamps, one row each would be too tall: two staggered rows
        y0 = 3.2 if j % 2 == 0 else 2.4
        ax.add_patch(Rectangle((j * s, y0), k, 0.6, fc=PALE[j % 2], ec=C0 if j % 2 == 0 else C1, lw=1.3))
        ax.text(j * s + k / 2, y0 + 0.3, f"stamp of input {j}", ha="center", va="center", fontsize=8)
    ax.text(-0.5, 3.5, "stamps", ha="right", va="center", fontsize=10, fontweight="bold")
    for i in range(full):                               # the full output strip: every cell a stamp reaches
        cut_start = i < p
        cut_end = i >= full - p
        given_back = cut_end and i < full - p + op
        fc = YEL if given_back else ("#eceff2" if (cut_start or cut_end) else H_FC)
        ax.add_patch(Rectangle((i, 0.6), cw, 0.9, fc=fc, ec="#9aa3ad", lw=1))
        ax.text(i + 0.5, 1.05, str(i), ha="center", va="center", fontsize=9, color=SUB if fc == "#eceff2" else INK)
    ax.text(-0.5, 1.05, "output", ha="right", va="center", fontsize=10, fontweight="bold")
    def brace(x0, x1, y, text, color):
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="<->", color=color, lw=1.3))
        ax.text((x0 + x1) / 2, y - 0.15, text, ha="center", va="top", fontsize=10, color=color, fontweight="bold")
    brace(0, (n - 1) * s, 0.2, f"(n − 1)·s = ({n} − 1)·{s} = {(n - 1) * s}\nwhere the last stamp starts", C0)
    brace((n - 1) * s, full, 0.2, f"+ k = {k}", C1)
    brace(0, full, -1.35, f"full width (n − 1)·s + k = {full}", INK)
    ax.text(0.5, -2.35, f"padding = {p}: cut {p} cell from EACH end (cells 0 and {full - 1})  →  {full} − 2·{p} = {full - 2 * p}", ha="left", fontsize=10.5, color=SUB)
    ax.text(0.5, -2.95, f"output_padding = {op}: give {op} cell back at the END only (cell {full - 1}, yellow)  →  {full - 2 * p} + {op} = {out}", ha="left", fontsize=10.5, color="#8a6d00")
    ax.text(0.5, -3.75, f"(n − 1)·s − 2p + k + output_padding  =  {(n - 1) * s} − {2 * p} + {k} + {op}  =  {out}", ha="left", fontsize=13, fontweight="bold", color=INK)
    ax.set_title(f"I2 (a): ConvTranspose2d(64, 32, kernel_size={k}, stride={s}, padding={p}, output_padding={op}) on a side of {n}: cells 1 to {full - 1} remain ({out} cells)",
                 fontsize=11, fontweight="bold")
    plt.show()


def fig_mahal_ab():
    """I5: two points at the same Euclidean distance; one follows the correlation, one goes against it."""
    S = np.array([[1.0, 0.5], [0.5, 1.0]]); Si = np.linalg.inv(S)
    rng = np.random.default_rng(0); X = rng.multivariate_normal([0, 0], S, size=600)
    a, b = np.array([1.0, -1.0]), np.array([1.0, 1.0])
    dm = lambda v: float(np.sqrt(v @ Si @ v))
    g1, g2 = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-3, 3, 300))
    G = np.c_[g1.ravel(), g2.ravel()]
    D = np.sqrt(np.einsum("ij,jk,ik->i", G, Si, G)).reshape(g1.shape)
    w, V = np.linalg.eigh(S); W = V @ np.diag(1 / np.sqrt(w)) @ V.T          # S^(-1/2): makes the cloud round
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=7, color=C0, alpha=0.35)
    ax.contour(g1, g2, D, levels=[1, 2], colors=[GREY, RED], linewidths=[1.2, 1.6])
    ax.text(-1.45, -2.35, "ellipse d_M = 2", color=RED, fontsize=9.5, fontweight="bold")
    ax.text(-0.25, -1.25, "d_M = 1", color=GREY, fontsize=9.5, fontweight="bold")
    th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.sqrt(2) * np.cos(th), np.sqrt(2) * np.sin(th), ls="--", color="#7f8c8d", lw=1.2)
    ax.text(-2.15, 1.75, "dashed circle, radius √2:\nsame ordinary distance", fontsize=9, color="#5b6675", ha="center")
    for v, name, col in [(a, "a = (1, −1)", RED), (b, "b = (1, 1)", C2)]:
        ax.scatter(*v, s=110, color=col, ec="white", zorder=4, marker="X" if col == RED else "o")
        ax.text(v[0] + 0.12, v[1] + (0.12 if v[1] > 0 else -0.35), f"{name}\nd_M = {dm(v):.3f}", fontsize=10, fontweight="bold", color=col)
    ax.annotate("", xy=(2.2, 2.2), xytext=(-2.2, -2.2), arrowprops=dict(arrowstyle="<->", color=C2, lw=1.2, alpha=0.6))
    ax.text(2.05, 2.5, "the cloud's long axis:\nx₁, x₂ rise TOGETHER (corr 0.5)", fontsize=9, color=C2, ha="center")
    ax.set_aspect("equal"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
    ax.set_title("data with S = [[1, 0.5], [0.5, 1]]: b lies along the cloud, a across it", fontsize=10.5)
    ax = axes[1]
    Xw = X @ W.T; aw, bw = W @ a, W @ b
    ax.scatter(Xw[:, 0], Xw[:, 1], s=7, color=C0, alpha=0.35)
    for r, col in [(1, GREY), (2, RED)]:
        ax.plot(r * np.cos(th), r * np.sin(th), color=col, lw=1.4 if r == 2 else 1.1)
        ax.text(-r * 0.72 - 0.1, r * 0.72 + 0.05, f"{r}", color=col, fontsize=10, fontweight="bold", ha="right")
    for v, name, col in [(aw, "a", RED), (bw, "b", C2)]:
        ax.scatter(*v, s=110, color=col, ec="white", zorder=4, marker="X" if col == RED else "o")
        ax.plot([0, v[0]], [0, v[1]], color=col, lw=1.4)
        ax.text(v[0] + 0.15, v[1] + (0.1 if v[1] > 0 else -0.35), f"{name}: length {np.linalg.norm(v):.3f}", fontsize=10, fontweight="bold", color=col)
    ax.set_aspect("equal"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_xlabel("first whitened coordinate"); ax.set_ylabel("second whitened coordinate")
    ax.set_title("the same points after whitening (multiply by S^(-1/2)): the cloud is round,\nand the ordinary length IS the Mahalanobis distance", fontsize=10.5)
    fig.suptitle("I5: a and b are both √2 = 1.414 from the mean. a breaks the pattern (one up, one down), so it is 2 standard deviations out. b follows it: 1.155",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_mahal_code():
    formula_code(
        [("$d_M(x) = $", None), ("√(", "e"), ("$(x-\\mu)^\\top$", "c"), ("$S^{-1}$", "b"), ("$(x-\\mu)$", "d"), (")", "e")],
        [("$x-\\mu$", "D = X - mu", "(n, d): row i is x_i - mu", "a"),
         ("$S^{-1}$", "S_inv = np.linalg.inv(np.cov(X_train.T))", "(d, d)", "b"),
         ("$(x-\\mu)^\\top S^{-1}$", "D @ S_inv", "(n, d): row i is (x_i - mu)^T S^-1", "c"),
         ("$\\ldots\\,(x-\\mu)$", "np.sum(D @ S_inv * D, axis=1)", "(n,): multiply entries, add each row", "d"),
         ("√( )", "np.sqrt(...)", "(n,): one distance per row", "e")],
        [[("mu = X_train.mean(axis=0)", None)],
         [("S_inv = np.linalg.inv(np.cov(X_train.T))", "b")],
         [("D = X - mu", "a")],
         [("d = ", None), ("np.sqrt(", "e"), ("np.sum(", "d"), ("D @ S_inv", "c"), (" * D, axis=1)", "d"), (")", "e")]],
        title="The Mahalanobis line from Week 7 · 04, piece by piece: each colour is one piece of the formula and the code that computes it")


# ================================================================== 01 · RNN
RNN_EX = dict(Wx=np.array([[0.5], [-1.0]]), Wh=np.array([[0.5, -0.5], [0.5, 0.5]]), b=np.zeros(2), x=np.array([1.0, 0.5, -1.0]),
              wo=np.array([1.0, -1.0]), bo=0.0)


def rnn_example():
    """The hand example of 01 §2: a 2-unit RNN on three hours. Returns the list of hidden states h1, h2, h3 and the forecast."""
    e = RNN_EX; h = np.zeros(2); hs = []
    for xt in e["x"]:
        h = np.tanh(e["Wx"][:, 0] * xt + e["Wh"] @ h + e["b"])
        hs.append(h)
    return hs, float(e["wo"] @ hs[-1] + e["bo"])


def fig_rnn_map():
    flow({"E": (13, 70, "E. the end", "a trained RNN forecasts", "grey"),
          "1": (40, 70, "1. the data", "windows of 24 hours", "blue"),
          "2": (67, 70, "2. one step", "h_t from x_t and h_(t-1)", "green"),
          "3": (67, 28, "3. in PyTorch", "nn.RNN shapes", "orange"),
          "4": (40, 28, "4. training", "BPTT and its product", "purple"),
          "5": (13, 28, "5. In Python", "the whole block", "grey")},
         [("E", "1", ""), ("1", "2", ""), ("2", "3", ""), ("3", "4", ""), ("4", "5", "")],
         size=(12, 4.4), title="01 · Recurrent neural networks: one memory vector, updated hour by hour")


def fig_load_series():
    y = load_series()
    fig = plt.figure(figsize=(15, 6.4))
    ax = fig.add_axes([0.05, 0.42, 0.93, 0.5])
    hrs = np.arange(14 * 24)
    ax.plot(hrs, y[:14 * 24], color=C0, lw=1.1)
    for d in range(14):
        if d % 7 >= 5:
            ax.axvspan(d * 24, d * 24 + 24, color="#eceff2", zorder=0)
    ax.set_xticks(np.arange(0, 14 * 24 + 1, 24)); ax.set_xticklabels([f"day {d}" for d in range(15)], fontsize=8)
    ax.set_ylabel("load (kW)"); ax.set_xlim(0, 14 * 24)
    w0 = 9 * 24 + 4
    ax.axvspan(w0, w0 + 24, color=YEL, alpha=0.7, zorder=0)
    ax.scatter([w0 + 24], [y[w0 + 24]], s=70, color=RED, zorder=4)
    ax.annotate("the next hour: the target t", xy=(w0 + 24, y[w0 + 24]), xytext=(w0 + 34, y[w0 + 24] + 14), fontsize=9.5, color=RED,
                arrowprops=dict(arrowstyle="-|>", color=RED))
    ax.text(w0 + 12, 74, "one input window x:\n24 hours in a row", ha="center", fontsize=9.5, fontweight="bold", color="#8a6d00")
    ax.text(5 * 24 + 24, 33, "weekend (grey): a lower peak", ha="center", fontsize=9, color=SUB)
    ax.set_ylim(30, 82)
    ax.set_title("A factory's hourly electricity use: the first 14 of 120 days. Weekdays peak around 13:00, weekends peak lower", fontsize=10.5, fontweight="bold")
    ax2 = fig.add_axes([0.05, 0.08, 0.93, 0.2])
    ax2.plot(np.arange(len(y)) / 24, y, color=C0, lw=0.4)
    ax2.axvspan(0, 100, color=PALE[0], alpha=0.5, zorder=0); ax2.axvspan(100, 120, color=PALE[1], alpha=0.7, zorder=0)
    ax2.text(50, 76, "train: days 0–99 (2,376 windows)", ha="center", fontsize=9.5, fontweight="bold", color=C0)
    ax2.text(110, 76, "test: days 100–119", ha="center", fontsize=9.5, fontweight="bold", color=C1)
    ax2.set_xlim(0, 120); ax2.set_ylim(30, 85); ax2.set_xlabel("day"); ax2.set_yticks([])
    plt.show()


def fig_windows():
    """The sliding windows as a matrix: each row moves one hour later, so a value moves one cell left per row."""
    y = load_series(); mu, sd = float(y[:SPLIT].mean()), float(y[:SPLIT].std()); z = (y - mu) / sd
    fig, ax = plt.subplots(figsize=(15, 4.6)); ax.set_xlim(-1.6, 15.2); ax.set_ylim(-5.2, 1.3); _off(ax)
    cell = 0.52; show = list(range(6)) + [None] + [22, 23]
    for r in range(5):
        for k, j in enumerate(show):
            x0 = k * cell
            if j is None:
                ax.text(x0 + cell / 2, -r * 0.8 - 0.3, "…", ha="center", va="center", fontsize=12); continue
            v = z[r + j]; hit = (r + j) == 5
            ax.add_patch(Rectangle((x0, -r * 0.8 - 0.55), cell, 0.5, fc=YEL if hit else IN_FC, ec="#9aa3ad", lw=0.8))
            ax.text(x0 + cell / 2, -r * 0.8 - 0.3, f"{v:.2f}", ha="center", va="center", fontsize=7.8, fontweight="bold" if hit else "normal")
        tx = len(show) * cell + 0.5
        ax.add_patch(Rectangle((tx, -r * 0.8 - 0.55), cell * 1.2, 0.5, fc=PALE[4], ec=RED, lw=1))
        ax.text(tx + cell * 0.6, -r * 0.8 - 0.3, f"{z[r + 24]:.2f}", ha="center", va="center", fontsize=8)
        ax.text(-0.15, -r * 0.8 - 0.3, f"window {r}", ha="right", va="center", fontsize=8.5, color=SUB)
    for k, j in enumerate(show):
        if j is not None:
            ax.text(k * cell + cell / 2, 0.15, f"{j}", ha="center", fontsize=8, color=SUB)
    ax.text(-0.15, 0.15, "hour in the window:", ha="right", fontsize=8, color=SUB)
    ax.text(len(show) * cell + 0.5 + cell * 0.6, 0.15, "target", ha="center", fontsize=8, color=RED, fontweight="bold")
    ax.text(2.4, 0.75, "X: shape (2376, 24)", ha="center", fontsize=11, fontweight="bold", color=C0)
    ax.text(len(show) * cell + 0.5 + cell * 0.6, 0.75, "t: (2376,)", ha="center", fontsize=11, fontweight="bold", color=RED)
    ax.text(0.2, -4.55, "yellow: the same hour (hour 5 of the series) moves one cell LEFT in each new row, because each window starts one hour later",
            fontsize=9.5, color="#8a6d00")
    bx = 7.6
    ax.text(bx, 0.75, "what nn.RNN wants: (N, T, features)", fontsize=11, fontweight="bold", color=INK)
    for k in range(3):
        ax.add_patch(Rectangle((bx + k * 0.18, -2.6 + k * 0.18), 3.2, 2.2, fc=IN_FC, ec=C0, lw=1, alpha=0.9, zorder=2 + 3 - k))
    ax.text(bx + 1.6, -1.5, "N = 2376 windows\n× T = 24 hours\n× 1 feature (load)", ha="center", va="center", fontsize=10, zorder=10)
    ax.text(bx, -3.4, "X.unsqueeze(-1): (2376, 24) → (2376, 24, 1)\none hour = a vector of 1 number. With temperature too, it would be 2.", fontsize=9.5, color=SUB)
    ax.set_title("The data as the model sees it: standardized loads, one row per window, 24 hours each, and the hour after as the target", fontsize=10.5, fontweight="bold")
    plt.show()


def fig_rnn_unrolled():
    e = RNN_EX; hs, yhat = rnn_example()
    fig, ax = plt.subplots(figsize=(15, 5.8)); ax.set_xlim(0, 15); ax.set_ylim(-0.6, 6.0); _off(ax)
    xs = [3.0, 7.0, 11.0]
    _box(ax, 0.8, 3.0, "h₀ = (0, 0)", H_FC, w=1.3, h=0.7, fs=10)
    for t, (xp, h) in enumerate(zip(xs, hs), 1):
        _box(ax, xp, 0.6, f"x{t} = {_f(e['x'][t - 1])}", IN_FC, w=1.4, h=0.65, fs=10.5, bold=True)
        _box(ax, xp, 3.0, "tanh( Wₓ xₜ + Wₕ hₜ₋₁ + b )", W_FC, w=3.0, h=0.9, fs=9.5)
        _box(ax, xp, 5.1, f"h{t} = ({h[0]:.3f}, {h[1]:.3f})", H_FC, w=2.6, h=0.7, fs=10, bold=True)
        _arr(ax, (xp, 0.95), (xp, 2.52)); _arr(ax, (xp, 3.47), (xp, 4.72))
        if t < 3:
            _arr(ax, (xp + 1.32, 5.0), (xs[t] - 1.52, 3.15), color=C2, lw=2, rad=-0.15)
    _arr(ax, (1.45, 3.0), (xs[0] - 1.52, 3.0), color=C2, lw=2)
    _box(ax, 14.0, 5.1, f"ŷ = wₒ·h₃\n= {yhat:.3f}", PALE[4], w=1.6, h=0.9, fs=10, bold=True)
    _arr(ax, (12.32, 5.1), (13.18, 5.1), color=RED)
    ax.text(7.0, 1.6, "the SAME Wₓ, Wₕ, b at every step (orange): the cell is one function, applied 3 times", ha="center", fontsize=9.5, color="#b3561a")
    ax.text(7.0, 5.75, "green: the memory h, handed from each step to the next", ha="center", fontsize=9.5, color=C2, fontweight="bold")
    ax.set_title("The RNN unrolled over three hours, with the numbers of the hand example in §2", fontsize=11, fontweight="bold")
    plt.show()


def fig_rnn_shapes(N=64, h=32):
    """One step of nn.RNN as matrix blocks with their shapes."""
    fig, ax = plt.subplots(figsize=(15, 4.4)); ax.set_xlim(0, 15); ax.set_ylim(-0.4, 4.4); _off(ax)
    def blk(x, y, w, hgt, fc, ec, label, sub):
        ax.add_patch(Rectangle((x, y), w, hgt, fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + hgt / 2, label, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x + w / 2, y - 0.25, sub, ha="center", va="top", fontsize=9, color=SUB)
    blk(0.3, 1.2, 0.35, 2.4, IN_FC, C0, "xₜ", f"({N}, 1)")
    ax.text(0.95, 2.4, "@", fontsize=14, ha="center", va="center")
    blk(1.2, 3.25, 2.2, 0.35, W_FC, C1, "", "(1, 32)")
    ax.text(2.3, 3.75, "W_ihᵀ", ha="center", fontsize=11, fontweight="bold", color="#b3561a")
    ax.text(3.9, 2.4, "+", fontsize=16, ha="center", va="center")
    blk(4.3, 1.2, 2.2, 2.4, H_FC, C2, "hₜ₋₁", f"({N}, {h})")
    ax.text(6.85, 2.4, "@", fontsize=14, ha="center", va="center")
    blk(7.2, 1.2, 2.2, 2.2, W_FC, C1, "W_hhᵀ", f"({h}, {h})")
    ax.text(9.75, 2.4, "+ b", fontsize=14, ha="center", va="center")
    ax.text(10.55, 2.4, "→ tanh →", fontsize=12, ha="center", va="center")
    blk(11.5, 1.2, 2.2, 2.4, H_FC, C2, "hₜ", f"({N}, {h})")
    ax.text(7.5, 0.25, f"(N, 1) @ (1, h) = (N, h)        (N, h) @ (h, h) = (N, h)        same shape, so they add.   b: ({h},) is added to every row",
            ha="center", fontsize=10, color=INK)
    ax.set_title(f"One step for a whole batch: N = {N} windows at once, h = {h} hidden units. Rows are windows, columns are hidden units", fontsize=10.5, fontweight="bold")
    plt.show()


def fig_rnn_forecast(days=4):
    import torch
    X_tr, t_tr, X_te, t_te, (mu, sd) = load_data()
    m = load_forecaster("rnn")
    with torch.no_grad():
        p = m(X_te[:days * 24]).numpy() * sd + mu
    truth = t_te[:days * 24].numpy() * sd + mu; last = X_te[:days * 24, -1].numpy() * sd + mu
    fig, ax = plt.subplots(figsize=(15, 4.2))
    hrs = np.arange(days * 24)
    ax.plot(hrs, truth, color="#33404d", lw=2, label="what happened")
    ax.plot(hrs, last, color="#9aa3ad", lw=1.2, ls="--", label=f"'same as last hour' (MAE {np.abs(last - truth).mean():.2f} kW)")
    ax.plot(hrs, p, color=C2, lw=1.8, label=f"the RNN's forecast (MAE {np.abs(p - truth).mean():.2f} kW)")
    ax.set_xlabel("hour of the test period"); ax.set_ylabel("load (kW)"); ax.legend(fontsize=9, loc="upper right")
    ax.set_title("The trained RNN on the first 4 test days (it never saw them): each green point is a forecast made from the 24 hours before it", fontsize=10.5, fontweight="bold")
    plt.tight_layout(); plt.show()


def bptt_products(ws=(0.5, 1.0, 2.0), T=40, n=300, seed=0):
    """For a 1-unit RNN h_t = tanh(w h_(t-1) + x_t): the factor dh_T/dh_(T-k) = product of w·(1 - h²) over the last k steps (median over n random sequences)."""
    rng = np.random.default_rng(seed); out = {}
    for w in ws:
        prods = []
        for _ in range(n):
            x = rng.normal(0, 0.5, T); h = 0.0; d = []
            for t in range(T):
                h = np.tanh(w * h + x[t]); d.append(w * (1 - h ** 2))
            d = np.array(d[::-1])                          # the most recent step first
            prods.append(np.cumprod(np.abs(d)))
        out[w] = np.median(prods, axis=0)
    return out


def fig_bptt_product():
    P = bptt_products()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for (w, v), col in zip(P.items(), [C0, C2, RED]):
        ax.semilogy(np.arange(1, len(v) + 1), v, color=col, lw=2, label=f"w = {w}: after 24 steps {v[23]:.1e}")
    ax.axvline(24, color=GREY, ls=":", lw=1); ax.text(24.5, 2e-9, "24 hours back\n(same hour yesterday)", fontsize=9, color=GREY)
    ax.set_xlabel("k: how many steps back"); ax.set_ylabel("|∂h_T / ∂h_(T−k)|  (log scale)"); ax.legend(fontsize=9)
    ax.set_title("a 1-unit RNN hₜ = tanh(w hₜ₋₁ + xₜ): the product of k factors w·(1 − hₜ²)", fontsize=10)
    ax = axes[1]; _off(ax); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.text(0.2, 9.4, "each step back multiplies the gradient by", fontsize=11, color=INK)
    ax.text(0.6, 8.3, "∂hₜ / ∂hₜ₋₁  =  w · (1 − hₜ²)", fontsize=14, color="#a8322a", fontweight="bold")
    ax.text(0.2, 7.2, "(1 − hₜ²) is tanh's slope: 1 at h = 0, close to 0 when h is near ±1", fontsize=10.5, color=SUB, va="top")
    ax.text(0.2, 6.1, "w = 0.5:  every factor ≤ 0.5, so 24 factors ≤ 0.5²⁴ = 6 × 10⁻⁸\n"
                      "w = 1:    every factor < 1 as soon as h ≠ 0\n"
                      "w = 2:    h sits near ±1, so (1 − h²) ≈ 0: the fastest drop", fontsize=10.5, color=INK, va="top", family="monospace")
    ax.text(0.2, 3.3, "The gradient that reaches 24 hours back is close to 0, so the weights\nbarely learn from what happened then: the VANISHING gradient.\n"
                      "Without the squashing slope (e.g. a linear unit with w > 1) the\nproduct grows instead: the EXPLODING gradient (fix: clipping, 02 §5).",
            fontsize=10.5, color=INK, va="top")
    fig.suptitle("Backpropagation through time multiplies one factor per step, so the signal from far back dies out (measured on 300 random sequences)", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_rnn_code():
    formula_code(
        [("$h_t = $", None), ("tanh(", "c"), ("$W_x x_t$", "a"), (" + ", None), ("$W_h h_{t-1}$", "b"), (" + ", None), ("$b$", "d"), (")", "c")],
        [("$W_x x_t$", "x[:, t] @ W_ih.T", "(N, h): (N, 1) @ (1, h)", "a"),
         ("$W_h h_{t-1}$", "h @ W_hh.T", "(N, h): (N, h) @ (h, h)", "b"),
         ("$b$", "b_ih + b_hh", "(h,): added to every row", "d"),
         ("tanh( )", "torch.tanh(...)", "(N, h): entry by entry", "c")],
        [[("W_ih, W_hh = rnn.weight_ih_l0, rnn.weight_hh_l0        ", None), ("# (h, 1) and (h, h): PyTorch stores W, the code uses W.T", None)],
         [("h = torch.zeros(N, h_size)                              ", None), ("# h_0 = 0", None)],
         [("for t in range(T):", None)],
         [("    h = ", None), ("torch.tanh(", "c"), ("x[:, t] @ W_ih.T", "a"), (" + ", None), ("b_ih", "d"), (" + ", None), ("h @ W_hh.T", "b"), (" + ", None), ("b_hh", "d"), (")", "c")]],
        title="One RNN step: the formula (one window, column vectors) and the code (a batch, one window per row)")


# ================================================================== 02 · LSTM and GRU
LSTM_EX = dict(x=1.0, h=0.5, c=2.0)


def lstm_example():
    """A 1-unit LSTM step with hand-picked pre-activations: returns the gates and the new c, h."""
    sig = lambda v: 1 / (1 + np.exp(-v))
    pre = {"i": 0.0, "f": 2.0, "g": 1.0, "o": 1.0}       # W x + U h + b for each gate, picked so the numbers stay simple
    i, f, o = sig(pre["i"]), sig(pre["f"]), sig(pre["o"]); g = np.tanh(pre["g"])
    c = f * LSTM_EX["c"] + i * g
    h = o * np.tanh(c)
    return dict(pre=pre, i=i, f=f, g=g, o=o, c=c, h=h)


def fig_lstm_map():
    flow({"E": (13, 70, "E. the end", "RNN vs LSTM vs GRU", "grey"),
          "1": (40, 70, "1. the problem", "the RNN's memory fades", "purple"),
          "2": (67, 70, "2. the LSTM cell", "a conveyor belt c + 3 gates", "green"),
          "3": (67, 28, "3. why it helps", "the gradient multiplies by f", "orange"),
          "4": (40, 28, "4. the GRU", "2 gates, no separate c", "blue"),
          "5": (13, 28, "5. In Python", "nn.LSTM, clipping", "grey")},
         [("E", "1", ""), ("1", "2", ""), ("2", "3", ""), ("3", "4", ""), ("4", "5", "")],
         size=(12, 4.4), title="02 · LSTM and GRU: a memory the network can choose to keep")


def fig_lstm_cell():
    e = lstm_example()
    fig, ax = plt.subplots(figsize=(15, 6.6)); ax.set_xlim(0, 15); ax.set_ylim(-0.3, 7.0); _off(ax)
    ax.add_patch(Rectangle((1.6, 0.9), 11.4, 4.9, fc="#f6f7f9", ec="#c9ced5", lw=1.2, zorder=0))
    # the belt c
    ax.annotate("", xy=(14.3, 5.2), xytext=(0.3, 5.2), arrowprops=dict(arrowstyle="-|>", color=C2, lw=3.5), zorder=1)
    ax.text(0.3, 5.5, f"cₜ₋₁ = {_f(LSTM_EX['c'])}", fontsize=11, color=C2, fontweight="bold")
    ax.text(13.2, 5.5, f"cₜ = {e['c']:.3f}", fontsize=11, color=C2, fontweight="bold")
    _box(ax, 4.0, 5.2, "×", "white", w=0.6, h=0.6, fs=16, ec=C2, lw=2)
    _box(ax, 7.4, 5.2, "+", "white", w=0.6, h=0.6, fs=16, ec=C2, lw=2)
    # inputs
    ax.text(0.3, 1.2, f"hₜ₋₁ = {_f(LSTM_EX['h'])}\nxₜ = {_f(LSTM_EX['x'])}", fontsize=10.5, color=C0, fontweight="bold", va="center")
    ax.annotate("", xy=(11.0, 1.4), xytext=(1.7, 1.4), arrowprops=dict(arrowstyle="-", color=C0, lw=2))
    gates = [(4.0, "f", "forget gate", f"f = σ({_f(e['pre']['f'])}) = {e['f']:.3f}", "keep this share\nof the old memory"),
             (6.3, "i", "input gate", f"i = σ({_f(e['pre']['i'])}) = {e['i']:.3f}", "how much of g\nto write"),
             (8.4, "g", "candidate", f"g = tanh({_f(e['pre']['g'])}) = {e['g']:.3f}", "what to write"),
             (11.0, "o", "output gate", f"o = σ({_f(e['pre']['o'])}) = {e['o']:.3f}", "how much of the\nmemory to show")]
    for x, k, name, val, role in gates:
        _box(ax, x, 2.6, f"{name}\n{val}", W_FC if k != "g" else PALE[2], w=2.0, h=0.95, fs=9)
        ax.text(x, 1.75, role, ha="center", va="top", fontsize=8.3, color=SUB)
        ax.plot([x, x], [1.4, 2.12], color=C0, lw=1.2)
    _arr(ax, (4.0, 3.08), (4.0, 4.88), color="#b3561a")
    _box(ax, 7.4, 3.95, "×", "white", w=0.55, h=0.55, fs=14, ec="#b3561a")
    _arr(ax, (6.3, 3.08), (7.15, 3.75), color="#b3561a"); _arr(ax, (8.4, 3.08), (7.65, 3.75), color="#b3561a")
    _arr(ax, (7.4, 4.23), (7.4, 4.88), color="#b3561a")
    # output
    _box(ax, 11.0, 4.25, "tanh(cₜ)", PALE[2], w=1.2, h=0.5, fs=9.5)
    ax.plot([11.0, 11.0], [4.5, 5.2], color=C2, lw=1.5)
    _box(ax, 12.3, 3.4, "×", "white", w=0.55, h=0.55, fs=14, ec="#b3561a")
    _arr(ax, (11.0, 4.0), (12.05, 3.55), color=C2); _arr(ax, (11.0, 3.08), (12.03, 3.3), color="#b3561a")
    _arr(ax, (12.58, 3.4), (14.0, 3.4), color=C2, lw=2)
    ax.text(13.3, 3.0, f"hₜ = {e['h']:.3f}", fontsize=11, color=C2, fontweight="bold", ha="center")
    ax.text(7.5, 6.35, f"cₜ = f·cₜ₋₁ + i·g = {e['f']:.3f}·{_f(LSTM_EX['c'])} + {e['i']:.3f}·{e['g']:.3f} = {e['c']:.3f}          hₜ = o·tanh(cₜ) = {e['o']:.3f}·{np.tanh(e['c']):.3f} = {e['h']:.3f}",
            ha="center", fontsize=11.5, fontweight="bold", color=INK)
    ax.text(7.5, 0.25, "every gate is σ(W xₜ + U hₜ₋₁ + b) with its OWN W, U, b. σ gives a number between 0 (closed) and 1 (open)", ha="center", fontsize=9.5, color=SUB)
    ax.set_title("One LSTM step with the numbers of §2 (one unit). Green: the memory belt c, changed only by × f and + i·g", fontsize=11, fontweight="bold")
    plt.show()


def lstm_forget_gates(n=200):
    """The trained LSTM's forget gates f on n test windows: (n, 24, 32)."""
    import torch
    m = load_forecaster("lstm")
    X_te = load_data()[2][:n]
    W, U, b = m.rnn.weight_ih_l0, m.rnn.weight_hh_l0, m.rnn.bias_ih_l0 + m.rnn.bias_hh_l0
    H = W.shape[0] // 4
    with torch.no_grad():
        out, _ = m.rnn(X_te.unsqueeze(-1))                           # h_t for every hour
        hprev = torch.cat([torch.zeros(n, 1, H), out[:, :-1]], dim=1)
        pre = X_te.unsqueeze(-1) @ W.T + hprev @ U.T + b
        return torch.sigmoid(pre[..., H:2 * H]).numpy()              # PyTorch's gate order: i, f, g, o


def fig_lstm_gradient():
    fmean = lstm_forget_gates().mean(axis=(0, 1))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.9))
    ax = axes[0]
    k = np.arange(1, 25)
    for f, col in [(0.5, RED), (0.9, C1), (0.99, C2)]:
        ax.semilogy(k, f ** k, color=col, lw=2.2, label=f"f = {f} every hour:  {f}²⁴ = {f ** 24:.2g}")
    ax.set_xlabel("k: hours back"); ax.set_ylabel("gradient along the belt: f₁·f₂···f_k  (log)")
    ax.legend(fontsize=9.5, loc="lower left"); ax.set_ylim(1e-8, 2)
    ax.set_title("∂cₜ/∂cₜ₋₁ = fₜ: the belt multiplies by the forget gate, a number the NETWORK picks.\nA unit that must remember 24 hours keeps f ≈ 0.99, and 79% of the gradient survives", fontsize=10)
    ax = axes[1]
    ax.hist(fmean, bins=14, color=C2, alpha=0.75, ec="white")
    ax.set_xlabel("average forget gate of one unit (200 test windows × 24 hours)"); ax.set_ylabel("number of units (of 32)")
    ax.set_title(f"our trained LSTM: its gates lie between {fmean.min():.2f} and {fmean.max():.2f}. The next hour depends mostly\non the last few hours, so it keeps only short memories. With f near 1 it could keep long ones", fontsize=10)
    fig.suptitle("Compare the RNN: there the factor is w·(1 − h²), fixed by the weights and squeezed by tanh at every step. Here it is a gate, chosen hour by hour", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_gru_cell():
    fig, ax = plt.subplots(figsize=(15, 5.4)); ax.set_xlim(0, 15); ax.set_ylim(0, 6.1); _off(ax)
    _box(ax, 1.4, 2.6, "hₜ₋₁ and xₜ", IN_FC, w=1.9, h=0.8, fs=10.5, bold=True)
    _box(ax, 4.6, 4.0, "update gate z = σ(·)\nhow much to REPLACE", W_FC, w=2.8, h=0.9, fs=9.5)
    _box(ax, 4.6, 1.2, "reset gate r = σ(·)\nhow much old memory\nthe candidate may read", W_FC, w=2.8, h=1.1, fs=9.5)
    _box(ax, 8.4, 1.2, "candidate ñ = tanh(W xₜ + U (r ⊙ hₜ₋₁) + b)", PALE[2], w=4.6, h=0.8, fs=9.5)
    _box(ax, 12.2, 2.6, "hₜ = (1 − z) ⊙ ñ + z ⊙ hₜ₋₁", H_FC, w=4.0, h=0.9, fs=11, bold=True)
    _arr(ax, (2.35, 2.9), (3.2, 3.8)); _arr(ax, (2.35, 2.3), (3.2, 1.4)); _arr(ax, (6.0, 1.2), (6.1, 1.2))
    _arr(ax, (6.0, 4.0), (10.6, 3.0)); _arr(ax, (10.7, 1.4), (11.3, 2.15))
    _arr(ax, (1.4, 3.0), (12.2, 3.05), color=C2, lw=2, rad=-0.45)
    ax.text(7.9, 4.85, "z ⊙ hₜ₋₁: the old memory, copied straight through", ha="center", fontsize=9.5, color=C2, fontweight="bold")
    ax.text(13.3, 1.0, "z = 1: keep the old h exactly (gradient 1)\nz = 0: overwrite it with the candidate", ha="center", va="top", fontsize=9.5, color=SUB)
    ax.set_title("The GRU (2014): the LSTM's idea with 2 gates and no separate belt. z plays forget AND input at once: keep z, write 1 − z", fontsize=10.5, fontweight="bold")
    plt.show()


def fig_forecast_bars(names=None, title=None):
    res = forecast_table()
    names = names or ["last hour", "same hour yesterday", "linear (24 lags)", "RNN", "GRU", "LSTM"]
    fig, ax = plt.subplots(figsize=(13, 0.55 * len(names) + 1.6))
    for i, n in enumerate(names[::-1]):
        r = res[n]
        col = "#9aa3ad" if "std" not in r and n != "linear (24 lags)" else (C0 if n == "linear (24 lags)" else (C3 if n == "Transformer" else C2))
        ax.barh(i, r["mean"], color=col, alpha=0.85)
        if "runs" in r:
            ax.scatter(r["runs"], [i] * len(r["runs"]), color="k", s=14, zorder=3)
            ax.text(r["mean"] + r["std"] + 0.25, i, f"{r['mean']:.2f} ± {r['std']:.2f} kW", va="center", fontsize=10)
        else:
            ax.text(r["mean"] + 0.05, i, f"{r['mean']:.2f} kW", va="center", fontsize=10)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names[::-1])
    ax.axvline(1.6, color=RED, ls=":", lw=1.2); ax.text(1.62, len(names) - 0.55, "the noise alone: 1.6 kW", color=RED, fontsize=9)
    ax.set_xlabel("mean absolute error on the 20 test days (kW), lower is better. Black dots: 5 training runs with different seeds")
    ax.set_xlim(0, 4.0)
    ax.set_title(title or "One-hour-ahead forecasts from the previous 24 hours. Bars: the average over 5 runs", fontsize=10.5, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_lstm_code():
    formula_code(
        [("$c_t = $", None), ("$f_t \\odot c_{t-1}$", "c"), (" + ", None), ("$i_t \\odot g_t$", "b"), ("      $h_t = $", None), ("$o_t \\odot \\tanh(c_t)$", "d")],
        [("$W x_t + U h_{t-1} + b$ (×4)", "z = x_t @ W.T + h @ U.T + b", "(N, 4h): all four gates at once", "a"),
         ("$i_t, f_t, g_t, o_t$", "i, f, g, o = z.chunk(4, dim=1)", "4 × (N, h), PyTorch's order", "a"),
         ("$f_t \\odot c_{t-1}$", "torch.sigmoid(f) * c", "(N, h): keep part of the memory", "c"),
         ("$i_t \\odot g_t$", "torch.sigmoid(i) * torch.tanh(g)", "(N, h): what is written", "b"),
         ("$o_t \\odot \\tanh(c_t)$", "torch.sigmoid(o) * torch.tanh(c)", "(N, h): what is shown", "d")],
        [[("z = x_t @ W.T + h @ U.T + b", "a"), ("                    # W (4h, in), U (4h, h), b (4h,)", None)],
         [("i, f, g, o = z.chunk(4, dim=1)", "a")],
         [("c = ", None), ("torch.sigmoid(f) * c", "c"), (" + ", None), ("torch.sigmoid(i) * torch.tanh(g)", "b")],
         [("h = ", None), ("torch.sigmoid(o) * torch.tanh(c)", "d")]],
        title="One LSTM step: the two update lines are the whole cell")


# ================================================================== 03 · attention
ATT_EX = dict(q=np.array([1.0, 1.0]), K=np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]), V=np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]]))


def softmax(v, axis=-1):
    e = np.exp(v - v.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def attention_example():
    """03 §2's hand example: one query, three keys and values, d = 2."""
    e = ATT_EX; d = len(e["q"])
    dots = e["K"] @ e["q"]; s = dots / np.sqrt(d); a = softmax(s)
    return dict(dots=dots, scores=s, weights=a, out=a @ e["V"])


SA_EX = dict(X=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]),
             WQ=np.array([[1.0, 0.0], [1.0, 1.0]]), WK=np.array([[1.0, 1.0], [0.0, 1.0]]), WV=np.array([[1.0, 0.0], [0.0, 2.0]]))


def self_attention_example(causal=False):
    e = SA_EX
    Q, K, V = e["X"] @ e["WQ"], e["X"] @ e["WK"], e["X"] @ e["WV"]
    S = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:
        S = np.where(np.triu(np.ones_like(S), k=1) == 1, -np.inf, S)
    A = softmax(S, axis=1)
    return dict(Q=Q, K=K, V=V, S=S, A=A, O=A @ V)


def fig_attention_map():
    flow({"E": (13, 70, "E. the end", "a model looking back", "grey"),
          "1": (40, 70, "1. the bottleneck", "one vector for 24 hours", "purple"),
          "2": (67, 70, "2. a soft lookup", "query, keys, values", "purple"),
          "3": (67, 28, "3. matrices", "QKᵀ/√d, softmax, @V", "orange"),
          "4": (40, 28, "4. why √d, masks", "keep softmax soft", "blue"),
          "5": (13, 28, "5. In Python", "attention in 6 lines", "grey")},
         [("E", "1", ""), ("1", "2", ""), ("2", "3", ""), ("3", "4", ""), ("4", "5", "")],
         size=(12, 4.4), title="03 · Attention: every output looks at every input, weighted by relevance")


def fig_bottleneck():
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 5.4); _off(ax)
    ax = axes[0]
    for k in range(6):
        _box(ax, 0.8 + k * 1.45, 1.0, f"h{k + 1}" if k < 5 else "h24", H_FC, w=1.0, h=0.6, fs=10)
        if k < 5:
            _arr(ax, (1.3 + k * 1.45, 1.0), (1.75 + k * 1.45, 1.0), color=C2)
    ax.text(6.7, 1.55, "…", fontsize=14)
    _box(ax, 8.05, 3.4, "the decoder sees\nONLY h24", PALE[4], w=2.4, h=1.0, fs=10.5, bold=True)
    _arr(ax, (8.05, 1.32), (8.05, 2.88), color=RED, lw=2.2)
    ax.text(3.6, 2.3, "24 hours squeezed into ONE vector of h numbers:\nwhat happened at hour 3 must survive 21 updates", ha="center", fontsize=9.8, color=SUB)
    ax.set_title("an RNN encoder–decoder: everything passes through the last state", fontsize=10.5, fontweight="bold")
    ax = axes[1]
    w = np.array([0.05, 0.1, 0.45, 0.05, 0.1, 0.25])
    for k in range(6):
        _box(ax, 0.8 + k * 1.45, 1.0, f"h{k + 1}" if k < 5 else "h24", H_FC, w=1.0, h=0.6, fs=10)
        ax.annotate("", xy=(5.0, 3.0), xytext=(0.8 + k * 1.45, 1.32), arrowprops=dict(arrowstyle="-|>", color=C3, lw=0.8 + 9 * w[k], alpha=0.85))
        ax.text(0.8 + k * 1.45 + (0.25 if k < 3 else -0.25), 1.95, f"{w[k]:.2f}", fontsize=9, color=C3, fontweight="bold", ha="center")
    _box(ax, 5.0, 3.5, "output = Σ weightₜ · hₜ\nweights from softmax: they add to 1", ATT_FC, w=4.4, h=0.95, fs=10, bold=True)
    ax.set_title("attention: the decoder looks at EVERY state, with learned weights (purple)", fontsize=10.5, fontweight="bold")
    fig.suptitle("Bahdanau et al. (2015) added attention to translation; the Transformer (2017) kept the attention and dropped the RNN", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_attention_lookup():
    e = ATT_EX; r = attention_example()
    fig, ax = plt.subplots(figsize=(15, 6.0)); ax.set_xlim(0, 15); ax.set_ylim(-0.4, 6.4); _off(ax)
    _box(ax, 1.0, 5.4, f"query q = ({_f(e['q'][0])}, {_f(e['q'][1])})\nwhat am I looking for?", YEL, w=1.9, h=0.95, fs=9.5, bold=True)
    for j in range(3):
        y = 3.9 - j * 1.45
        _box(ax, 2.6, y, f"key k{j + 1} = ({_f(e['K'][j, 0])}, {_f(e['K'][j, 1])})", IN_FC, w=2.1, h=0.55, fs=9.5)
        _box(ax, 5.3, y, f"q·k{j + 1} = {_f(r['dots'][j])}", "white", w=1.6, h=0.55, fs=9.5)
        _box(ax, 7.5, y, f"÷ √2 = {r['scores'][j]:.3f}", "white", w=1.7, h=0.55, fs=9.5)
        _box(ax, 9.8, y, f"a{j + 1} = {r['weights'][j]:.3f}", ATT_FC, w=1.6, h=0.55, fs=10, bold=True)
        _box(ax, 12.3, y, f"value v{j + 1} = ({_f(e['V'][j, 0])}, {_f(e['V'][j, 1])})", W_FC, w=2.3, h=0.55, fs=9.5)
        _arr(ax, (3.65, y), (4.5, y)); _arr(ax, (6.1, y), (6.65, y)); _arr(ax, (8.35, y), (9.0, y), color=C3)
        ax.plot([10.6, 11.15], [y, y], color=C3, lw=1.2, ls=":")
    ax.annotate("", xy=(4.6, 4.05), xytext=(1.9, 4.95), arrowprops=dict(arrowstyle="-|>", color="#8a6d00", lw=1.4))
    ax.text(5.3, 4.55, "dot product: how well\neach key matches q", ha="center", fontsize=9, color=SUB)
    ax.text(9.8, 4.55, "softmax: positive,\nadd up to 1", ha="center", fontsize=9, color=C3, fontweight="bold")
    o = r["out"]
    _box(ax, 12.3, 0.0, f"output = a1·v1 + a2·v2 + a3·v3\n= ({o[0]:.2f}, {o[1]:.2f})", ATT_FC, w=3.6, h=0.85, fs=10.5, bold=True)
    _arr(ax, (12.3, 0.9), (12.3, 0.45), color=C3, lw=2)
    ax.text(5.5, -0.15, f"k3 matches q best (score {r['scores'][2]:.2f}), so v3 gets most of the weight ({r['weights'][2]:.2f}).\nThe output is a weighted AVERAGE of the values, pulled towards v3.",
            ha="center", fontsize=10, color=INK)
    ax.set_title("Attention as a soft dictionary lookup: one query, three key–value pairs, d = 2 (the numbers of §2)", fontsize=11, fontweight="bold")
    plt.show()


def fig_self_attention_matrices():
    e = SA_EX; r = self_attention_example()
    fig, ax = plt.subplots(figsize=(15.5, 6.4)); ax.set_xlim(0, 15.5); ax.set_ylim(-1.0, 6.2); _off(ax)
    c = 0.42
    def mat(ox, oy, M, title, fc, digits=2, fs=8.5, cc=c):
        _grid(ax, ox, oy, M, cc, fc, fs=fs, digits=digits)
        ax.text(ox + M.shape[1] * cc / 2, oy + 0.12, title, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    mat(0.2, 5.0, e["X"], "X (4, 2)", IN_FC)
    for k, (nm, M, W) in enumerate([("Q = X W_Q", r["Q"], e["WQ"]), ("K = X W_K", r["K"], e["WK"]), ("V = X W_V", r["V"], e["WV"])]):
        mat(1.6 + k * 1.75, 5.0, M, nm, [W_FC, W_FC, W_FC][k] if k < 2 else PALE[2])
    ax.text(1.4, 4.0, "→", fontsize=16, ha="center")
    mat(0.2, 2.2, r["S"], "S = QKᵀ / √2   (4, 4)", "white")
    ax.text(2.25, 2.55, "", fontsize=1)
    A = r["A"]; fcs = [[plt.cm.Purples(0.08 + 0.5 * A[i, j]) for j in range(4)] for i in range(4)]
    _grid(ax, 2.9, 2.2, A, c, fcs, fs=8.5)
    ax.text(2.9 + 2 * c, 2.32, "A = softmax(S) by ROW", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C3)
    for i in range(4):
        ax.text(2.9 + 4 * c + 0.08, 2.2 - i * c - c / 2, f"Σ = {A[i].sum():.0f}", fontsize=8, va="center", color=C3)
    mat(5.75, 2.2, r["V"], "V (4, 2)", PALE[2])
    ax.text(5.55, 1.4, "@", fontsize=13, ha="center")
    mat(7.0, 2.2, r["O"], "O = A V  (4, 2)", ATT_FC)
    ax.text(6.8, 1.4, "=", fontsize=13, ha="center")
    # the walk-through for row 3
    i = 2; q = r["Q"][i]
    tx = 8.9
    ax.text(tx, 5.3, f"token 3, step by step (row 3 everywhere)", fontsize=11, fontweight="bold", color=INK)
    lines = [f"q3 = ({_f(q[0])}, {_f(q[1])})",
             "scores: q3·kⱼ / √2 for j = 1..4",
             "  = (" + ", ".join(f"{v:.3f}" for v in r["S"][i]) + ")",
             "softmax: e^s / Σ e^s",
             "  = (" + ", ".join(f"{v:.3f}" for v in A[i]) + ")",
             "output: Σⱼ aⱼ vⱼ",
             f"  = ({r['O'][i, 0]:.3f}, {r['O'][i, 1]:.3f})"]
    for k, L in enumerate(lines):
        ax.text(tx, 4.7 - k * 0.5, L, fontsize=10.5, family="monospace", color=C3 if k in (3, 4) else INK)
    ax.text(tx, 0.85, "every row of A says how much that token reads from each token.\nAll 4 rows are computed at once: two matrix products and a softmax.", fontsize=10, color=SUB, va="top")
    ax.set_title("Self-attention for 4 tokens (d = 2): every token makes a query, a key and a value, then all rows go through softmax(QKᵀ/√d) V together",
                 fontsize=11, fontweight="bold")
    plt.show()


def fig_sqrt_d():
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    for d, col in [(4, C0), (64, C1), (512, RED)]:
        dots = (rng.normal(size=(5000, d)) * rng.normal(size=(5000, d))).sum(axis=1)
        ax.hist(dots, bins=60, density=True, alpha=0.5, color=col, label=f"d = {d}: spread (std) {dots.std():.1f}")
    ax.set_xlim(-70, 70); ax.legend(fontsize=9); ax.set_yticks([]); ax.set_xlabel("q·k, entries of q and k ~ N(0, 1)")
    ax.set_title("q·k = q₁k₁ + … + q_d k_d: d terms, so its variance is d", fontsize=10)
    s = np.random.default_rng(0).normal(size=5)                      # five scores with spread 1
    for ax, (scale, name) in zip(axes[1:], [(np.sqrt(512), "without ÷√d (d = 512)"), (1.0, "with ÷√d (d = 512)")]):
        a = softmax(s * scale)
        ax.bar(range(1, 6), a, color=C3)
        for j, v in enumerate(a):
            ax.text(j + 1, v + 0.02, f"{v:.3f}", ha="center", fontsize=9.5)
        ax.set_ylim(0, 1.1); ax.set_xticks(range(1, 6)); ax.set_xlabel("key")
        ax.set_title(f"{name}: scores with std {scale:.1f}", fontsize=10)
    axes[1].text(4.4, 0.6, "one weight ≈ 1, the rest ≈ 0:\nsoftmax is saturated, its gradient ≈ 0", ha="center", fontsize=9.5, color=RED)
    fig.suptitle("Why divide by √d: dividing q·k by √d brings its variance back to 1, so the softmax stays soft and trainable", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_causal_mask():
    r0 = self_attention_example(); r1 = self_attention_example(causal=True)
    fig, ax = plt.subplots(figsize=(15, 4.4)); ax.set_xlim(0, 15); ax.set_ylim(-0.6, 4.0); _off(ax)
    c = 0.6
    _grid(ax, 0.4, 3.2, r0["S"], c, "white", fs=9.5)
    ax.text(0.4 + 2 * c, 3.35, "S (4, 4): scores", ha="center", fontsize=10, fontweight="bold")
    M = np.where(np.triu(np.ones((4, 4)), 1) == 1, "−∞", "0").astype(object)
    _grid(ax, 3.9, 3.2, M, c, [[PALE[4] if j > i else "white" for j in range(4)] for i in range(4)], fs=10)
    ax.text(3.9 + 2 * c, 3.35, "+ mask: −∞ above the diagonal", ha="center", fontsize=10, fontweight="bold", color=RED)
    ax.text(3.35, 2.0, "+", fontsize=18, ha="center"); ax.text(6.85, 2.0, "→", fontsize=18, ha="center")
    A = r1["A"]
    _grid(ax, 7.4, 3.2, A, c, [[plt.cm.Purples(0.08 + 0.5 * A[i, j]) if j <= i else "#f3f4f6" for j in range(4)] for i in range(4)], fs=9.5)
    ax.text(7.4 + 2 * c, 3.35, "softmax by row: e^(−∞) = 0", ha="center", fontsize=10, fontweight="bold", color=C3)
    ax.text(10.4, 2.8, "row t may only read tokens 1..t:\n• token 1 reads only itself (weight 1)\n• token 4 reads all four\n\nused when predicting the NEXT token\n(GPT, and our forecaster could use it):\nno peeking at the future", fontsize=10, va="top", color=INK)
    for i in range(4):
        ax.text(7.25, 3.2 - i * c - c / 2, f"token {i + 1}", ha="right", va="center", fontsize=8.5, color=SUB)
    ax.set_title("The causal mask: set the scores of FUTURE tokens to −∞ before the softmax, so their weights become exactly 0", fontsize=11, fontweight="bold")
    plt.show()


def fig_attention_code():
    formula_code(
        [("Attention$(Q, K, V) = $", None), ("softmax", "d"), ("(", None), ("$Q K^\\top$", "a"), ("$/\\sqrt{d_k}$", "b"), (")", None), ("$V$", "c")],
        [("$Q K^\\top$", "Q @ K.transpose(-2, -1)", "(N, T, T): every query with every key", "a"),
         ("$/\\sqrt{d_k}$", "/ math.sqrt(Q.shape[-1])", "same: variance back to 1", "b"),
         ("mask", "scores.masked_fill(mask, float('-inf'))", "(N, T, T): future -> -inf", "e"),
         ("softmax (by row)", "torch.softmax(scores, dim=-1)", "(N, T, T): each row adds to 1", "d"),
         ("$\\ldots V$", "weights @ V", "(N, T, d_v)", "c")],
        [[("def attention(Q, K, V, mask=None):", None), ("               # Q, K: (N, T, d_k), V: (N, T, d_v)", None)],
         [("    scores = ", None), ("Q @ K.transpose(-2, -1)", "a"), (" ", None), ("/ math.sqrt(Q.shape[-1])", "b")],
         [("    if mask is not None:", None)],
         [("        scores = ", None), ("scores.masked_fill(mask, float('-inf'))", "e")],
         [("    weights = ", None), ("torch.softmax(scores, dim=-1)", "d")],
         [("    return ", None), ("weights @ V", "c"), (", weights", None)]],
        title="Scaled dot-product attention: the formula has three pieces, and so does the code")


# ================================================================== 04 · Transformer
def fig_transformer_map():
    flow({"E": (13, 70, "E. the end", "a Transformer forecasts", "grey"),
          "1": (40, 70, "1. order", "attention ignores order", "blue"),
          "2": (67, 70, "2. many heads", "split d into h pieces", "purple"),
          "3": (67, 28, "3. the block", "attention + MLP, residual, norm", "orange"),
          "4": (40, 28, "4. three families", "encoder, decoder, both", "green"),
          "5": (13, 28, "5. In Python", "the block as a class", "grey")},
         [("E", "1", ""), ("1", "2", ""), ("2", "3", ""), ("3", "4", ""), ("4", "5", "")],
         size=(12, 4.4), title="04 · The Transformer: self-attention, positions, heads and the block")


def fig_permutation():
    e = SA_EX; r = self_attention_example()
    perm = [2, 0, 3, 1]
    Xp = e["X"][perm]
    Q, K, V = Xp @ e["WQ"], Xp @ e["WK"], Xp @ e["WV"]
    Op = softmax(Q @ K.T / np.sqrt(2), axis=1) @ V
    fig, ax = plt.subplots(figsize=(15, 4.4)); ax.set_xlim(0, 15); ax.set_ylim(-0.8, 3.8); _off(ax)
    c = 0.5; cols = [PALE[0], PALE[1], PALE[2], PALE[3]]
    def mat(ox, M, order, title):
        _grid(ax, ox, 3.0, M, c, [[cols[order[i]]] * M.shape[1] for i in range(4)], fs=9.5)
        ax.text(ox + M.shape[1] * c / 2, 3.15, title, ha="center", fontsize=10, fontweight="bold")
        for i in range(4):
            ax.text(ox - 0.08, 3.0 - i * c - c / 2, f"t{order[i] + 1}", ha="right", va="center", fontsize=9, color=SUB)
    mat(0.6, e["X"], [0, 1, 2, 3], "X: tokens 1, 2, 3, 4")
    ax.text(2.2, 2.0, "→ self-attention →", fontsize=10.5, va="center")
    mat(4.3, r["O"], [0, 1, 2, 3], "output")
    mat(8.0, Xp, perm, "X shuffled: 3, 1, 4, 2")
    ax.text(9.6, 2.0, "→ self-attention →", fontsize=10.5, va="center")
    mat(11.7, Op, perm, "output")
    ax.plot([6.7, 6.7], [-0.6, 3.6], color="#d0d5db")
    ax.text(7.5, -0.45, "Each token gets the SAME output row, only in the new order: attention alone can't tell 'hour 1 then hour 2' from 'hour 2 then hour 1'.\nFix: add a position code to every token before the first layer (§1).",
            ha="center", fontsize=10.5, color=INK)
    ax.set_title("Self-attention is order-blind: shuffle the tokens and the outputs are shuffled the same way (the 4 tokens of 03 §3)", fontsize=11, fontweight="bold")
    plt.show()


def fig_positional_encoding(T=24, d=32):
    pe = sinusoidal_pe(T, d).numpy()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1.3, 1]})
    ax = axes[0]
    im = ax.imshow(pe, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto"); ax.grid(False)
    ax.set_xlabel("dimension (0..31)"); ax.set_ylabel("position (hour 0..23)"); plt.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title("PE (24, 32): one row per position", fontsize=10)
    ax = axes[1]
    for j, col in zip([0, 2, 8, 16], [C0, C1, C2, C3]):
        ax.plot(range(T), pe[:, j], color=col, lw=1.8, marker="o", ms=3, label=f"dimension {j}: period {2 * np.pi * 10000 ** (j / d):.0f}")
    ax.set_xlabel("position"); ax.legend(fontsize=8.5, loc="lower left"); ax.set_ylim(-1.15, 1.15)
    ax.set_title("each column is a wave: fast ones tell near positions apart, slow ones far ones", fontsize=10)
    ax = axes[2]
    G = pe @ pe.T
    im = ax.imshow(G, cmap="Purples", aspect="equal"); ax.grid(False)
    ax.set_xlabel("position j"); ax.set_ylabel("position i"); ax.set_title("PEᵢ · PEⱼ: largest on the diagonal,\nand the same along each diagonal: it depends only on i − j", fontsize=10)
    fig.suptitle("Sinusoidal position codes: PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(pos / 10000^(2i/d)), added to each token", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_multihead(T=4, d=8, h=2):
    fig, ax = plt.subplots(figsize=(16, 5.6)); ax.set_xlim(0, 16.8); ax.set_ylim(-1.0, 5.2); _off(ax)
    c = 0.34
    def M(ox, oy, rows, cols, fc, title, sub=None):
        for i in range(rows):
            for j in range(cols):
                f = fc(i, j) if callable(fc) else fc
                ax.add_patch(Rectangle((ox + j * c, oy - (i + 1) * c), c, c, fc=f, ec="#9aa3ad", lw=0.7))
        ax.text(ox + cols * c / 2, oy + 0.1, title, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        if sub:
            ax.text(ox + cols * c / 2, oy - rows * c - 0.1, sub, ha="center", va="top", fontsize=8.5, color=SUB)
    hc = [PALE[0], PALE[1]]
    M(0.2, 3.6, T, d, lambda i, j: hc[j // (d // h)], "Q = X W_Q", f"(N, T, d) = (N, {T}, {d})")
    _arr(ax, (3.1, 2.9), (4.1, 2.9))
    ax.text(3.55, 3.05, "view(N, T, h, d/h)\n.transpose(1, 2)", ha="center", va="bottom", fontsize=8.5, family="monospace")
    tops = [4.6, 2.0]
    for k in range(h):
        M(4.3, tops[k], T, d // h, hc[k], f"head {k + 1}: columns {k * (d // h)}–{(k + 1) * (d // h) - 1}", f"(N, {T}, {d // h})")
        ax.text(7.05, tops[k] - 0.45, "attention with\nits own K, V\ncolumns", ha="center", va="top", fontsize=8.5, color=C3)
        _arr(ax, (6.0, tops[k] - 0.7), (8.1, tops[k] - 0.7), color=C3)
        M(8.2, tops[k], T, d // h, ATT_FC if k == 0 else "#f0e6f7", f"head {k + 1} output", f"(N, {T}, {d // h})")
    _arr(ax, (9.75, 2.9), (10.55, 2.9)); ax.text(10.15, 3.05, "concat", ha="center", fontsize=9)
    M(10.6, 3.6, T, d, lambda i, j: ATT_FC if j < d // h else "#f0e6f7", "concat heads", f"(N, {T}, {d})")
    _arr(ax, (13.4, 2.9), (13.75, 2.9)); ax.text(13.58, 3.05, "@ W_O", ha="center", fontsize=9)
    M(13.8, 3.6, T, d, ATT_FC, "output", f"(N, {T}, {d})")
    ax.text(8.2, -0.75, f"h = {h} heads of d/h = {d}/{h} = {d // h} columns each: the same cost as one big head, but every head computes its OWN attention weights",
            ha="center", fontsize=10, color=INK)
    ax.set_title("Multi-head attention: cut the d columns into h groups, run attention in each group separately, glue the results back together", fontsize=11, fontweight="bold")
    plt.show()


def transformer_block_counts(d=32, heads=4, d_ff=64):
    import torch.nn as nn
    layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=d_ff, dropout=0.0, batch_first=True, norm_first=True)
    parts = {"self_attn": layer.self_attn, "linear1": layer.linear1, "linear2": layer.linear2, "norm1": layer.norm1, "norm2": layer.norm2}
    return {k: sum(p.numel() for p in m.parameters()) for k, m in parts.items()}


def fig_transformer_block(d=32, heads=4, d_ff=64):
    n = transformer_block_counts(d, heads, d_ff); total = sum(n.values())
    fig, ax = plt.subplots(figsize=(15, 7.4)); ax.set_xlim(0, 15); ax.set_ylim(0, 8.7); _off(ax)
    x = 4.2
    _box(ax, x, 0.6, f"x: (N, T, d) = (N, 24, {d})", IN_FC, w=3.4, h=0.6, fs=10.5, bold=True)
    _box(ax, x, 1.9, f"LayerNorm  ({n['norm1']} params)", PALE[5], w=3.0, h=0.55, fs=9.5)
    _box(ax, x, 3.0, f"multi-head self-attention, {heads} heads\n({n['self_attn']:,} params)", ATT_FC, w=3.6, h=0.8, fs=9.5, bold=True)
    _box(ax, x, 4.2, "+", "white", w=0.5, h=0.5, fs=15, ec=C2, lw=2)
    _box(ax, x, 5.2, f"LayerNorm  ({n['norm2']} params)", PALE[5], w=3.0, h=0.55, fs=9.5)
    _box(ax, x, 6.3, f"MLP: Linear {d}→{d_ff}, ReLU, Linear {d_ff}→{d}\n({n['linear1'] + n['linear2']:,} params)", W_FC, w=4.2, h=0.8, fs=9.5, bold=True)
    _box(ax, x, 7.4, "+", "white", w=0.5, h=0.5, fs=15, ec=C2, lw=2)
    for a, b in [((x, 0.9), (x, 1.62)), ((x, 2.18), (x, 2.6)), ((x, 3.4), (x, 3.95)), ((x, 4.45), (x, 4.92)), ((x, 5.48), (x, 5.9)), ((x, 6.7), (x, 7.15))]:
        _arr(ax, a, b)
    ax.plot([x, x - 1.9], [1.25, 1.25], color=C2, lw=2); ax.plot([x - 1.9, x - 1.9], [1.25, 4.2], color=C2, lw=2)
    _arr(ax, (x - 1.9, 4.2), (x - 0.27, 4.2), color=C2, lw=2)
    ax.plot([x, x - 2.3], [4.6, 4.6], color=C2, lw=2); ax.plot([x - 2.3, x - 2.3], [4.6, 7.4], color=C2, lw=2)
    _arr(ax, (x - 2.3, 7.4), (x - 0.27, 7.4), color=C2, lw=2)
    ax.text(x - 2.4, 2.6, "residual:\nx skips\nthe attention", ha="center", fontsize=9, color=C2)
    ax.text(x - 2.6, 5.8, "residual", ha="center", fontsize=9, color=C2)
    _arr(ax, (x, 7.65), (x, 8.05))
    ax.text(x, 8.15, f"output: (N, 24, {d}), the same shape, so blocks stack", ha="center", fontsize=10, fontweight="bold")
    tx = 8.3
    rows = [("step", "formula", "what it does"),
            ("1", "z = x + MHA(LN(x))", "each token reads the others"),
            ("2", "out = z + MLP(LN(z))", "each token thinks alone"),
            ("", "", ""),
            ("params", "attention: 4·d² + 4·d", f"4·{d}² + 4·{d} = {4 * d * d + 4 * d:,}"),
            ("", f"MLP: 2·d·d_ff + d_ff + d", f"2·{d}·{d_ff} + {d_ff} + {d} = {2 * d * d_ff + d_ff + d:,}"),
            ("", "two LayerNorms: 2·2d", f"{4 * d}"),
            ("", "total", f"{total:,}")]
    for k, (a, b, cc) in enumerate(rows):
        y = 7.3 - k * 0.62
        ax.text(tx, y, a, fontsize=10, fontweight="bold" if k == 0 else "normal", color=INK)
        ax.text(tx + 1.0, y, b, fontsize=10, family="monospace", fontweight="bold" if k == 0 else "normal", color=INK)
        ax.text(tx + 4.3, y, cc, fontsize=10, fontweight="bold" if k in (0, 7) else "normal", color=INK)
    ax.text(tx, 1.9, "4·d² for W_Q, W_K, W_V, W_O (each d × d) and 4·d for their biases.\nThe number of heads doesn't change the count: the heads share\nthose matrices, each using its own d/h columns.", fontsize=9.5, color=SUB, va="top")
    ax.set_title(f"One Transformer encoder block (pre-norm, as in nn.TransformerEncoderLayer(norm_first=True)), d = {d}, {heads} heads, d_ff = {d_ff}", fontsize=11, fontweight="bold")
    plt.show()


def fig_three_families():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    specs = [("encoder only", "BERT, ViT", "every token sees every token", np.ones((5, 5)), "classify a sentence or an image,\nfill in masked words"),
             ("decoder only", "GPT, Claude", "token t sees tokens 1..t (causal mask)", np.tril(np.ones((5, 5))), "predict the next token,\nagain and again: generation"),
             ("encoder–decoder", "the 2017 original, T5", "decoder: causal self-attention +\ncross-attention to the encoder", None, "translate: read the whole sentence,\nwrite the new one")]
    for ax, (name, ex, rule, M, use) in zip(axes, specs):
        _off(ax); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
        ax.text(3, 5.65, name, ha="center", fontsize=12, fontweight="bold"); ax.text(3, 5.15, ex, ha="center", fontsize=10, color=SUB)
        if M is not None:
            for i in range(5):
                for j in range(5):
                    ax.add_patch(Rectangle((1.75 + j * 0.5, 4.4 - (i + 1) * 0.5), 0.5, 0.5, fc=plt.cm.Purples(0.55) if M[i, j] else "#f3f4f6", ec="white"))
            ax.text(3, 1.6, rule, ha="center", fontsize=9.5, color=C3)
        else:
            for k, (lab, fc) in enumerate([("encoder: full attention", ATT_FC), ("decoder: causal", ATT_FC)]):
                _box(ax, 1.6 + k * 2.8, 3.1, lab, fc, w=2.4, h=0.8, fs=9)
            _arr(ax, (2.8, 3.1), (3.2, 3.1), color=C3, lw=2, text="K, V", fs=8.5)
            ax.text(3, 1.6, rule, ha="center", fontsize=9.5, color=C3)
        ax.text(3, 0.55, use, ha="center", fontsize=9.5, color=INK)
    fig.suptitle("The same block, three ways to wire it: what changes is only WHO may attend to whom (purple = allowed)", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()


def tf_attention(x):
    """Per-head attention weights of the trained Transformer forecaster for windows x (N, 24): (N, heads, 24, 24)."""
    import torch
    m = load_forecaster("tf")
    with torch.no_grad():
        z = m.embed(x.unsqueeze(-1)) + m.pe
        q = m.block.norm1(z)
        _, w = m.block.self_attn(q, q, q, need_weights=True, average_attn_weights=False)
    return w


def tf_head_summary():
    """Average attention of the last hour's query over all test windows: which head reads yesterday, which reads the last hours."""
    X_te = load_data()[2]
    w = tf_attention(X_te).numpy()[:, :, -1, :].mean(axis=0)      # (heads, 24)
    yday = w[:, :2].sum(axis=1); recent = w[:, -4:].sum(axis=1)
    return w, int(yday.argmax()), float(yday.max()), int(recent.argmax()), float(recent.max())


def fig_tf_attention_example(i=30):
    X_tr, t_tr, X_te, t_te, (mu, sd) = load_data()
    w = tf_attention(X_te[i:i + 1])[0].numpy()             # (heads, 24, 24)
    avg, hy, vy, hr, vr = tf_head_summary()
    x = X_te[i].numpy() * sd + mu
    fig, axes = plt.subplots(3, 1, figsize=(14, 8.0), sharex=True, gridspec_kw={"height_ratios": [1, 1.2, 1.2]})
    ax = axes[0]
    ax.plot(range(24), x, color=C0, marker="o", ms=4); ax.set_ylabel("load (kW)")
    ax.set_title(f"test window {i}: the 24 hours the model reads (hour 23 is the most recent, the forecast is for hour 24)", fontsize=10)
    width = 0.2
    for ax, W, t in [(axes[1], w[:, -1], f"window {i}: how much the LAST hour's query reads from each hour (each head's 24 bars add to 1)"),
                     (axes[2], avg, "the same, averaged over all 480 test windows")]:
        for hd in range(W.shape[0]):
            ax.bar(np.arange(24) + (hd - 1.5) * width, W[hd], width=width, color=[C0, C1, C2, C3][hd], label=f"head {hd + 1}")
        ax.set_ylabel("attention weight"); ax.legend(fontsize=8.5, ncol=4, loc="upper center"); ax.set_title(t, fontsize=10)
    axes[2].set_xlabel("hour in the window")
    fig.suptitle(f"Inside the trained Transformer forecaster: head {hy + 1} puts {vy:.0%} of its weight on hours 0–1, which are 24 and 23 hours before the forecast\n"
                 f"(the same time yesterday). Head {hr + 1} puts {vr:.0%} on the last 4 hours. Nobody told it to: training found both", fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_block_code():
    formula_code(
        [("$z = $", None), ("$x$", "c"), (" + ", None), ("MHA", "d"), ("(", None), ("LN", "a"), ("$(x)$)", None), ("     out $= $", None), ("$z$", "c"), (" + ", None), ("MLP", "b"), ("(", None), ("LN", "a"), ("$(z)$)", None)],
        [("LN", "self.ln1(x), self.ln2(z)", "(N, T, d): each token's row normalized", "a"),
         ("MHA", "self.attn(h, h, h)[0]", "(N, T, d): Q, K, V all from h", "d"),
         ("$x + \\ldots$", "x + ...", "(N, T, d): the residual", "c"),
         ("MLP", "self.mlp(...)", "(N, T, d): d -> d_ff -> d, per token", "b")],
        [[("class Block(nn.Module):", None)],
         [("    def __init__(self, d, heads, d_ff):", None)],
         [("        super().__init__()", None)],
         [("        self.ln1, self.ln2 = ", None), ("nn.LayerNorm(d), nn.LayerNorm(d)", "a")],
         [("        self.attn = ", None), ("nn.MultiheadAttention(d, heads, batch_first=True)", "d")],
         [("        self.mlp = ", None), ("nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Linear(d_ff, d))", "b")],
         [("    def forward(self, x):", None), ("                         # x: (N, T, d)", None)],
         [("        h = ", None), ("self.ln1(x)", "a")],
         [("        z = ", None), ("x + ", "c"), ("self.attn(h, h, h)[0]", "d")],
         [("        return ", None), ("z + ", "c"), ("self.mlp(", "b"), ("self.ln2(z)", "a"), (")", "b")]],
        title="The Transformer block: two lines of formula, two lines of forward()")


# ================================================================== 05 · ViT
def patchify(x, p):
    """(N, C, H, W) -> (N, (H/p)(W/p), C·p·p): row k = patch k, read left to right, top to bottom."""
    N, C, H, W = x.shape
    x = x.reshape(N, C, H // p, p, W // p, p)            # split rows into (block, row in block), same for columns
    x = x.permute(0, 2, 4, 1, 3, 5)                      # (N, row block, col block, C, row in, col in)
    return x.reshape(N, (H // p) * (W // p), C * p * p)


def fig_vit_map():
    flow({"E": (13, 70, "E. the end", "a ViT reads digits", "grey"),
          "1": (40, 70, "1. patches", "28×28 → 16 tokens of 49", "blue"),
          "2": (67, 70, "2. tokens", "embed, [CLS], positions", "orange"),
          "3": (67, 28, "3. encoder", "04's block, twice", "purple"),
          "4": (40, 28, "4. CNN vs ViT", "what each assumes", "green"),
          "5": (13, 28, "5. In Python", "the ViT as a class", "grey")},
         [("E", "1", ""), ("1", "2", ""), ("2", "3", ""), ("3", "4", ""), ("4", "5", "")],
         size=(12, 4.4), title="05 · The Vision Transformer: an image read as a sentence of patches")


def fig_patchify(i=0, p=7):
    import torch
    _, _, X_te, y_te = mnist_images()
    x = X_te[i:i + 1]; P = patchify(x, p)[0].numpy()     # (16, 49)
    fig = plt.figure(figsize=(15.5, 5.6))
    a0 = fig.add_axes([0.01, 0.12, 0.2, 0.72]); a0.imshow(x[0, 0], cmap="gray_r"); a0.set_xticks([]); a0.set_yticks([]); a0.grid(False)
    for k in range(1, 4):
        a0.axhline(k * p - 0.5, color=C1, lw=1.5); a0.axvline(k * p - 0.5, color=C1, lw=1.5)
    for k in range(16):
        a0.text((k % 4) * p + 0.6, (k // 4) * p + 1.6, str(k), color=C1, fontsize=9, fontweight="bold")
    a0.set_title(f"one test image (a {int(y_te[i])}): (1, 28, 28)\ncut into a 4 × 4 grid of 7 × 7 patches", fontsize=9.5)
    for k in range(16):
        ax = fig.add_axes([0.24 + (k % 8) * 0.042, 0.55 - (k // 8) * 0.26, 0.036, 0.2])
        _img(ax, P[k].reshape(p, p)); ax.set_title(str(k), fontsize=8, color=C1)
    fig.text(0.41, 0.88, "16 patches, in reading order", ha="center", fontsize=10, fontweight="bold")
    a2 = fig.add_axes([0.62, 0.12, 0.17, 0.72]); a2.imshow(P, cmap="gray_r", aspect="auto", vmin=0, vmax=1); a2.grid(False)
    a2.set_yticks(range(16)); a2.set_yticklabels([str(k) for k in range(16)], fontsize=7); a2.set_xticks([0, 48]); a2.set_xticklabels(["0", "48"], fontsize=8)
    a2.set_title("each patch flattened to 49 numbers:\na matrix (16, 49), one row per patch", fontsize=9.5)
    ax = fig.add_axes([0.80, 0.12, 0.19, 0.72]); _off(ax); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.text(0.3, 8.6, "× E  (49, 64)", fontsize=12, fontweight="bold", color="#b3561a")
    ax.text(0.3, 7.6, "a learned Linear layer,\nthe SAME for every patch", fontsize=9.5, color=SUB, va="top")
    ax.text(0.3, 5.3, "= tokens (16, 64)", fontsize=12, fontweight="bold", color=C0)
    ax.text(0.3, 4.3, "each patch is now a token:\na vector of d = 64 numbers,\nlike a word in a sentence", fontsize=9.5, color=SUB, va="top")
    ax.text(0.3, 1.2, "in code: nn.Conv2d(1, 64,\n  kernel_size=7, stride=7)\ndoes cut + flatten + × E at once", fontsize=9, family="monospace", color=INK)
    fig.suptitle("Step 1 of a ViT: an image becomes a sequence. 28 × 28 pixels → 16 patches → 16 tokens", fontsize=11, fontweight="bold")
    plt.show()


def fig_patch_reshape():
    """The reshape–permute–reshape trick on a 4 × 4 image with 2 × 2 patches (the same trick as Week 7's max pooling)."""
    img = np.arange(16).reshape(4, 4)
    patch_of = lambda r, c: (r // 2) * 2 + (c // 2)
    pc = [PALE[0], PALE[1], PALE[2], PALE[3]]
    fig, ax = plt.subplots(figsize=(15.5, 5.3)); ax.set_xlim(0, 15.5); ax.set_ylim(-1.2, 4.9); _off(ax)
    c = 0.55
    _grid(ax, 0.3, 3.6, img, c, [[pc[patch_of(r, q)] for q in range(4)] for r in range(4)], fs=11, bold=True)
    ax.text(0.3 + 2 * c, 3.75, "image (4, 4), patches 2 × 2", ha="center", fontsize=10, fontweight="bold")
    ax.text(0.3 + 2 * c, 1.0, "colour = which patch", ha="center", fontsize=9, color=SUB)
    # reshape (2, 2, 2, 2): [row block, row in, col block, col in]
    A = img.reshape(2, 2, 2, 2)
    ax.text(4.55, 4.45, "reshape(2, 2, 2, 2)", ha="center", fontsize=9.5, family="monospace", fontweight="bold")
    ax.text(4.55, 4.1, "[row block, row in,\n col block, col in]", ha="center", va="top", fontsize=8, family="monospace", color=SUB)
    for rb in range(2):
        for cb in range(2):
            blk = A[rb, :, cb, :]
            _grid(ax, 3.3 + cb * 1.25, 2.9 - rb * 1.4, blk, 0.5, pc[rb * 2 + cb], fs=10)
            ax.text(3.3 + cb * 1.25 + 0.5, 2.9 - rb * 1.4 - 1.12, f"A[{rb},:,{cb},:]", ha="center", fontsize=7.5, family="monospace", color=SUB)
    _arr(ax, (2.65, 2.5), (3.15, 2.5))
    ax.text(8.85, 4.45, "permute(0, 2, 1, 3)", ha="center", fontsize=9.5, family="monospace", fontweight="bold")
    ax.text(8.85, 4.1, "[row block, col block,\n row in, col in]", ha="center", va="top", fontsize=8, family="monospace", color=SUB)
    _arr(ax, (5.95, 2.5), (6.55, 2.5))
    B = A.transpose(0, 2, 1, 3)
    for k in range(4):
        _grid(ax, 6.7 + k * 1.15, 2.9, B[k // 2, k % 2], 0.45, pc[k], fs=9.5)
        ax.text(6.7 + k * 1.15 + 0.45, 1.85, f"B[{k // 2}, {k % 2}]", ha="center", fontsize=8, family="monospace", color=SUB)
    ax.text(8.45, 1.4, "now the two block indices come first,\nso each patch is one contiguous 2 × 2 piece", ha="center", fontsize=9, color=SUB)
    _arr(ax, (11.3, 2.5), (11.85, 2.5))
    R = B.reshape(4, 4)
    _grid(ax, 12.0, 3.6, R, c, [[pc[r]] * 4 for r in range(4)], fs=11, bold=True)
    ax.text(12.0 + 2 * c, 3.75, "reshape(4, 4): (patches, 2·2)", ha="center", fontsize=10, fontweight="bold")
    for r in range(4):
        ax.text(12.0 + 4 * c + 0.1, 3.6 - r * c - c / 2, f"patch {r}", fontsize=9, va="center", color=SUB)
    ax.text(7.7, -0.55, "Week 7 · 00 max pooling used the first reshape and then .max(axis=(1, 3)). Here, instead of taking the max inside each block,\nwe move the block indices to the front and keep all 4 values: every row of the result is one patch, read left to right, top to bottom",
            ha="center", fontsize=10, color=INK)
    ax.set_title("patchify in three moves, on numbers you can follow: x.reshape(…, H/p, p, W/p, p) → .permute(…) → .reshape(…, patches, p·p)", fontsize=11, fontweight="bold")
    plt.show()


def fig_vit_pipeline():
    fig, ax = plt.subplots(figsize=(15.5, 5.2)); ax.set_xlim(0, 15.5); ax.set_ylim(-0.5, 5.6); _off(ax)
    _box(ax, 1.1, 2.6, "image\n(N, 1, 28, 28)", IN_FC, w=1.8, h=0.9, fs=10, bold=True)
    _box(ax, 3.6, 2.6, "patch embed\nConv2d(1, 64, 7, stride 7)\n→ (N, 16, 64)", W_FC, w=2.6, h=1.1, fs=9.5)
    # tokens row
    x0 = 5.4
    _box(ax, x0 + 0.45, 4.3, "[CLS]", YEL, w=0.85, h=0.55, fs=9, bold=True)
    for k in range(5):
        _box(ax, x0 + 1.4 + k * 0.75, 4.3, f"p{k}" if k < 4 else "…p15", IN_FC, w=0.65, h=0.55, fs=8.5)
    ax.text(x0 + 2.6, 5.0, "+ position vectors (17, 64), learned", ha="center", fontsize=9.5, color="#b3561a", fontweight="bold")
    ax.text(x0 + 2.6, 3.55, "17 tokens: (N, 17, 64)", ha="center", fontsize=10, fontweight="bold")
    _arr(ax, (4.9, 2.9), (5.4, 3.9)); _arr(ax, (2.0, 2.6), (2.3, 2.6))
    _box(ax, 8.0, 1.6, "Transformer encoder block × 2\n(04's block: attention + MLP,\nresidual, LayerNorm, 4 heads)", ATT_FC, w=3.6, h=1.2, fs=9.5, bold=True)
    _arr(ax, (8.0, 3.3), (8.0, 2.22))
    _box(ax, 11.6, 1.6, "take row 0\n(the [CLS] output)\n(N, 64)", YEL, w=2.2, h=1.1, fs=9.5)
    _box(ax, 14.2, 1.6, "LayerNorm →\nLinear(64, 10)\n(N, 10) scores", PALE[4], w=2.1, h=1.1, fs=9.5)
    _arr(ax, (9.8, 1.6), (10.5, 1.6)); _arr(ax, (12.7, 1.6), (13.15, 1.6))
    ax.text(10.3, 4.35, "[CLS] is a learned token with no patch of its own.\nThrough attention it reads all 16 patches,\nso its output can summarize the whole image", fontsize=9.5, color=SUB, va="center")
    ax.set_title("The whole ViT, with the shapes of our MNIST model (d = 64, 2 blocks, 4 heads, 72,074 parameters)", fontsize=11, fontweight="bold")
    plt.show()


def fig_vit_attention(idx=(0, 1, 2, 3, 4, 7, 11, 18)):
    import torch
    _, _, X_te, y_te = mnist_images()
    m = load_vit()
    x = X_te[list(idx)]
    a = vit_cls_attention(m, x).numpy()                     # (n, 16)
    with torch.no_grad():
        pred = m(x).argmax(dim=1).numpy()
    fig, axes = plt.subplots(2, len(idx), figsize=(15, 4.4))
    for k in range(len(idx)):
        _img(axes[0, k], x[k, 0].numpy(), f"label {int(y_te[idx[k]])}, predicted {pred[k]}", fs=8.5)
        axes[1, k].imshow(x[k, 0].numpy(), cmap="gray_r", alpha=0.35)
        axes[1, k].imshow(np.kron(a[k].reshape(4, 4), np.ones((7, 7))), cmap="Purples", alpha=0.75, vmin=0, vmax=a.max())
        axes[1, k].set_xticks([]); axes[1, k].set_yticks([]); axes[1, k].grid(False)
        axes[1, k].set_title(f"top patch {a[k].argmax()}: {a[k].max():.2f}", fontsize=8.5, color=C3)
    fig.suptitle("Where [CLS] looks in the last block (purple = attention weight, averaged over the 4 heads; each map's 16 weights add to 1):\nmostly on the patches with strokes, not the empty border", fontsize=10.5, fontweight="bold")
    plt.tight_layout(); plt.show()


def fig_pos_similarity():
    m = load_vit()
    P = m.pos[0, 1:].detach().numpy()                     # (16, 64), the patches' position vectors
    P = P / np.linalg.norm(P, axis=1, keepdims=True); S = P @ P.T
    fig, axes = plt.subplots(4, 4, figsize=(7.5, 7.5))
    for k in range(16):
        ax = axes[k // 4, k % 4]
        ax.imshow(S[k].reshape(4, 4), cmap="Purples", vmin=-0.2, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.add_patch(Rectangle((k % 4 - 0.5, k // 4 - 0.5), 1, 1, fill=False, ec=C1, lw=2))
        ax.set_title(f"patch {k}", fontsize=8.5)
    fig.suptitle("Learned position vectors after 10 epochs on MNIST: map k = how similar patch k's\nposition vector is to the others' (orange = patch k). No clear 2-D layout yet, only the\nalways-empty corners look alike. The ViT paper's clean grids took millions of images", fontsize=10, fontweight="bold")
    plt.tight_layout(); plt.show()


def cnn_vs_vit_numbers():
    """Test accuracy and parameter counts of the Week 6 CNN and the ViT (both on the 10,000 MNIST test images)."""
    import torch
    import torch.nn as nn
    _, _, X_te, y_te = mnist_images()
    cnn = nn.Sequential(nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(16 * 7 * 7, 10))
    cnn.load_state_dict(torch.load("../week6/mnist_cnn.pt")); cnn.eval()
    vit = load_vit()
    with torch.no_grad():
        acc = lambda m: (m(X_te).argmax(dim=1) == y_te).float().mean().item()
        return {"cnn_params": sum(p.numel() for p in cnn.parameters()), "cnn_acc": round(acc(cnn), 4),
                "vit_params": sum(p.numel() for p in vit.parameters()), "vit_acc": round(acc(vit), 4)}


def fig_cnn_vs_vit():
    r = cnn_vs_vit_numbers()
    fig, ax = plt.subplots(figsize=(14, 4.4)); ax.set_xlim(0, 14); ax.set_ylim(0, 5.0); _off(ax)
    rows = [("", "CNN (Week 6 · 05)", "ViT (this notebook)"),
            ("parameters", f"{r['cnn_params']:,}", f"{r['vit_params']:,}"),
            ("test accuracy", f"{r['cnn_acc']:.4f}  (2 epochs)", f"{r['vit_acc']:.4f}  (10 epochs)"),
            ("built in", "locality (3×3 kernels) and the\nsame kernel everywhere (sharing)", "almost nothing: any patch may\nattend to any other from layer 1"),
            ("has to learn", "what to detect", "what to detect AND which patches\nbelong together (the 2-D layout)"),
            ("wins when", "data is small", "data is huge (ViT paper: 14–300 million images)")]
    for k, (a, b, c) in enumerate(rows):
        y = 4.5 - k * 0.78
        fw = "bold" if k == 0 else "normal"
        ax.text(0.2, y, a, fontsize=10.5, fontweight="bold", va="center")
        ax.text(3.0, y, b, fontsize=10.5, fontweight=fw, va="center", color=C0 if k == 0 else INK)
        ax.text(8.2, y, c, fontsize=10.5, fontweight=fw, va="center", color=C3 if k == 0 else INK)
        if k:
            ax.plot([0.1, 13.9], [y + 0.39, y + 0.39], color="#e1e4e8", lw=0.8)
    ax.set_title("Same task, two assumptions: the CNN is told that nearby pixels matter; the ViT must discover it from data", fontsize=11, fontweight="bold")
    plt.show()


def fig_vit_code():
    formula_code(
        [("$z_0 = $", None), ("$[x_{cls},$", "f"), ("$\\ x_p^1 E,\\ \\ldots,\\ x_p^{16} E]$", "b"), (" + ", None), ("$E_{pos}$", "a"),
         ("     $z_\\ell = $", None), ("Block", "d"), ("$(z_{\\ell-1})$", None), ("     $y = $", None), ("head", "e"), ("$(z_L^0)$", "f")],
        [("$x_p^k E$ for all $k$", "self.embed(x).flatten(2).transpose(1, 2)", "(N, 16, d): Conv2d(1, d, p, stride=p)", "b"),
         ("$[x_{cls}, \\ldots]$", "torch.cat([self.cls.expand(N, -1, -1), z], dim=1)", "(N, 17, d)", "f"),
         ("$+ E_{pos}$", "+ self.pos", "(1, 17, d) broadcast over N", "a"),
         ("Block × L", "self.encoder(z)", "(N, 17, d): 04's block, L times", "d"),
         ("head$(z_L^0)$", "self.head(self.norm(z[:, 0]))", "(N, 10): row 0 is [CLS]", "e")],
        [[("z = ", None), ("self.embed(x).flatten(2).transpose(1, 2)", "b"), ("          # (N, d, 4, 4) -> (N, d, 16) -> (N, 16, d)", None)],
         [("z = ", None), ("torch.cat([self.cls.expand(len(x), -1, -1), z], dim=1)", "f"), (" ", None), ("+ self.pos", "a")],
         [("z = ", None), ("self.encoder(z)", "d")],
         [("return ", None), ("self.head(self.norm(z[:, 0]))", "e")]],
        title="The ViT's forward(): four lines, one per piece of the formula")
