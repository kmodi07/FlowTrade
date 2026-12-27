"""Walk-forward evaluation.

For each strategy, ticker and era: parameters are chosen on the five years
before the era (best net Sharpe) and then scored on the era itself. Only the
era (out-of-sample) results are recorded as a trial.
"""
from __future__ import annotations

import pandas as pd

from . import data
from .engine import metrics, strategy_returns
from .strategies import REGISTRY, buy_hold

ERAS = [(1997, 2001), (2002, 2006), (2007, 2011), (2012, 2016), (2017, 2021), (2022, 2026)]
TRAIN_YEARS = 5
MIN_TRAIN_BARS, MIN_TEST_BARS = 500, 250
DEFAULT_COST_BPS = 5.0


def era_label(e):
    return f"{e[0]}-{str(e[1])[2:]}"


def trade_stats(r: pd.Series, w: pd.Series) -> dict:
    """Per-trade results inside one window. A trade runs from the session it is
    opened to the open at which it is closed."""
    wprev = w.shift(1).fillna(0)
    active = (w > 0) | (wprev > 0)
    tid = ((w > 0) & (wprev == 0)).cumsum()[active]
    tid = tid[tid > 0]  # ignore a position carried in from before the window
    if tid.empty:
        return {"n_trades": 0, "n_winners": 0, "sum_win": 0.0, "sum_loss": 0.0}
    pnl = (1 + r[tid.index]).groupby(tid).prod() - 1
    return {"n_trades": int(len(pnl)), "n_winners": int((pnl > 0).sum()),
            "sum_win": float(pnl[pnl > 0].sum()), "sum_loss": float(pnl[pnl <= 0].sum())}


def run(cost_bps: float = DEFAULT_COST_BPS, tickers=None, keep_returns: bool = True):
    """Return (trials DataFrame, {(strategy, ticker, era): test returns})."""
    rows, kept = [], {}
    for t in tickers or data.universe():
        df = data.clean(data.load(t))
        bh = strategy_returns(df, buy_hold(df), 0.0)
        cand = {}
        for s in REGISTRY:
            sigs = [(p, s.fn(df, **p)) for p in s.grid]
            cand[s.id] = [(p, strategy_returns(df, sig, cost_bps), sig) for p, sig in sigs]
        for e in ERAS:
            tr = slice(f"{e[0] - TRAIN_YEARS}-01-01", f"{e[0] - 1}-12-31")
            te = slice(f"{e[0]}-01-01", f"{e[1]}-12-31")
            if len(df.loc[tr]) < MIN_TRAIN_BARS or len(df.loc[te]) < MIN_TEST_BARS:
                continue
            b = metrics(bh.loc[te])
            if keep_returns:
                kept[("buy_hold", t, era_label(e))] = bh.loc[te]
            for sid, cs in cand.items():
                p, r, sig = max(cs, key=lambda x: metrics(x[1].loc[tr])["sharpe"])
                m = metrics(r.loc[te])
                w = sig.shift(1).fillna(0).loc[te]
                rows.append({
                    "strategy": sid, "ticker": t, "era": era_label(e),
                    "param": ", ".join(f"{k}={v}" for k, v in p.items()) or "none",
                    "ret": m["total_return"], "sharpe": m["sharpe"], "mdd": m["max_drawdown"],
                    "bh_ret": b["total_return"], "bh_sharpe": b["sharpe"], "bh_mdd": b["max_drawdown"],
                    "exposure": float(w.mean()), **trade_stats(r.loc[te], w),
                    # A win: better risk-adjusted return than holding, without losing money.
                    "win": bool(m["sharpe"] > b["sharpe"] and m["total_return"] >= 0),
                    "beat_return": bool(m["total_return"] > b["total_return"]),
                })
                if keep_returns:
                    kept[(sid, t, era_label(e))] = r.loc[te]
    return pd.DataFrame(rows), kept
