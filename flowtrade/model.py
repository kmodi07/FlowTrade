"""Direction forecast: probability that a stock is higher HORIZON days ahead.

A ridge-regularised logistic regression, pooled across stocks. For each era it
is fitted on the five years before the era, with the last HORIZON days of labels
dropped so that no training label reaches into the test era.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, evaluate, indicators

HORIZON = 5
RIDGE = 10.0


def fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = RIDGE, iters: int = 25) -> np.ndarray:
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    reg = np.eye(X.shape[1]) * ridge
    reg[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + reg, X.T @ (y - p) - reg @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))


def build_tables(tickers=None, extra=None):
    """{ticker: (prices, features, label)}. `extra(ticker, index)` may add
    more feature columns, for example filing events."""
    out = {}
    for t in tickers or data.universe():
        df = data.clean(data.load(t))
        f = indicators.features(df)
        if extra is not None:
            f = f.join(extra(t, df.index))
        fwd = df.Close.shift(-HORIZON) / df.Close - 1
        out[t] = (df, f, (fwd > 0).astype(float).where(fwd.notna()))
    return out


def walk_forward(tables, eras=None):
    """Fit per era and return ({ticker: signal}, {ticker: probability}, stats)."""
    eras = eras or evaluate.ERAS
    probs = {t: pd.Series(np.nan, index=v[0].index) for t, v in tables.items()}
    stats, weights = [], None
    for e in eras:
        tr_lo, tr_hi = f"{e[0] - evaluate.TRAIN_YEARS}-01-01", f"{e[0] - 1}-12-31"
        te = slice(f"{e[0]}-01-01", f"{e[1]}-12-31")
        Xs, ys = [], []
        for t, (df, f, y) in tables.items():
            m = f.loc[tr_lo:tr_hi].iloc[:-HORIZON]
            keep = m.notna().all(axis=1) & y.reindex(m.index).notna()
            Xs.append(m[keep].values)
            ys.append(y.reindex(m.index)[keep].values)
        X, yv = np.vstack(Xs), np.concatenate(ys)
        if len(X) < 2000:
            continue
        mu, sd = X.mean(0), X.std(0) + 1e-12
        w = fit_logistic((X - mu) / sd, yv)
        weights = (w, mu, sd)
        hit = n = up = 0
        for t, (df, f, y) in tables.items():
            m = f.loc[te].dropna()
            if m.empty:
                continue
            p = predict(w, (m.values - mu) / sd)
            probs[t].loc[m.index] = p
            yy = y.reindex(m.index)
            ok = yy.notna().values
            hit += int(((p[ok] > 0.5) == (yy.values[ok] > 0.5)).sum())
            n += int(ok.sum())
            up += int(yy.values[ok].sum())
        stats.append({"era": evaluate.era_label(e), "n": n, "accuracy": hit / max(n, 1),
                      "base_rate": up / max(n, 1), "train_rows": int(len(X))})
    signals = {t: (p > 0.5).astype(float) for t, p in probs.items()}
    return signals, probs, stats, weights
