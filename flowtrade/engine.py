"""Backtest engine: long/flat, one instrument, fully invested or in cash.

Timing: a signal is computed from data up to the close of day t and executed at
the open of day t+1. Costs are charged on traded notional per side.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def strategy_returns(df: pd.DataFrame, signal: pd.Series, cost_bps: float) -> pd.Series:
    """Net daily return of following `signal` (0 or 1, known at each close)."""
    c = cost_bps / 1e4
    w = signal.shift(1).fillna(0.0)          # held during the session of day t
    wprev = w.shift(1).fillna(0.0)           # held overnight into day t
    overnight = (df.Open / df.Close.shift(1) - 1).fillna(0.0)
    intraday = df.Close / df.Open - 1
    return (1 + wprev * overnight) * (1 + w * intraday) * (1 - c * (w - wprev).abs()) - 1


def simulate_account(df: pd.DataFrame, signal: pd.Series, cost_bps: float, cash: float = 10_000.0):
    """Explicit cash-and-shares simulation. Slow; exists to cross-check the
    vectorised path and to produce a trade blotter."""
    c = cost_bps / 1e4
    o, cl, sig = df.Open.values, df.Close.values, signal.fillna(0.0).values
    shares, equity, trades, entry = 0.0, [], [], None
    for i in range(len(df)):
        want = sig[i - 1] if i > 0 else 0.0
        if want > 0 and shares == 0:
            shares = cash * (1 - c) / o[i]
            entry = (df.index[i], o[i], cash)
            cash = 0.0
        elif want == 0 and shares > 0:
            cash = shares * o[i] * (1 - c)
            trades.append({"entry_date": entry[0], "entry_px": entry[1], "exit_date": df.index[i],
                           "exit_px": o[i], "pnl_pct": cash / entry[2] - 1})
            shares = 0.0
        equity.append(cash + shares * cl[i])
    return pd.Series(equity, index=df.index), trades


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    n = len(r)
    if n == 0:
        return {"total_return": 0.0, "cagr": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "vol": 0.0}
    eq = (1 + r).cumprod()
    total = float(eq.iloc[-1] - 1)
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    sharpe = float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 1e-12 else 0.0
    dd = float((eq / eq.cummax().clip(lower=1.0) - 1).min())
    cagr = float((1 + total) ** (TRADING_DAYS / n) - 1) if total > -1 else -1.0
    return {"total_return": total, "cagr": cagr, "sharpe": sharpe, "max_drawdown": dd,
            "vol": sd * float(np.sqrt(TRADING_DAYS))}
