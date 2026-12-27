"""Strategy library. Every function returns the desired position (0 or 1) known
at each day's close, using only data up to and including that close."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


def _state(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """Hold from an entry bar until an exit bar. Exit wins a tie."""
    s = pd.Series(np.where(exit_, 0.0, np.where(entry, 1.0, np.nan)), index=entry.index)
    return s.ffill().fillna(0.0)


def _f(cond: pd.Series) -> pd.Series:
    return cond.fillna(False).astype(float)


def buy_hold(df):
    return pd.Series(1.0, index=df.index)


def sma_trend(df, n):
    return _f(df.Close > df.Close.rolling(n).mean())


def sma_cross(df, fast, slow):
    return _f(df.Close.rolling(fast).mean() > df.Close.rolling(slow).mean())


def ts_momentum(df, lookback):
    return _f(df.Close / df.Close.shift(lookback) > 1)


def donchian(df, entry, exit):
    hi = df.High.rolling(entry).max().shift(1)
    lo = df.Low.rolling(exit).min().shift(1)
    return _state((df.Close > hi).fillna(False), (df.Close < lo).fillna(False))


def _rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def rsi2_dip(df, threshold):
    c = df.Close
    entry = (_rsi(c, 2) < threshold) & (c > c.rolling(200).mean())
    return _state(entry.fillna(False), (c > c.rolling(5).mean()).fillna(False))


def bollinger_revert(df, k):
    c = df.Close
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    return _state((c < mid - k * sd).fillna(False), (c > mid).fillna(False))


def down_streak(df, n, hold=5):
    down = (df.Close.diff() < 0).astype(float)
    entry = down.rolling(n).sum() == n
    return _f(entry.astype(float).rolling(hold, min_periods=1).max() > 0)


def chase_spike(df, pct, hold=5):
    entry = df.Close / df.Close.shift(5) - 1 > pct / 100
    return _f(entry.astype(float).rolling(hold, min_periods=1).max() > 0)


def turn_of_month(df):
    d = df.index.day
    return pd.Series(((d >= 25) | (d <= 2)).astype(float), index=df.index)


def sell_in_may(df):
    m = df.index.month
    return pd.Series(((m >= 11) | (m <= 4)).astype(float), index=df.index)


def low_vol_regime(df, window):
    v = df.Close.pct_change().rolling(window).std()
    return _f(v < v.rolling(252).median())


def trailing_stop(df, stop_pct):
    """Hold; sell after a close `stop_pct` below the peak since entry; buy back
    on a new 20-day closing high."""
    c = df.Close.values
    hi20 = df.Close.rolling(20).max().shift(1).values
    out = np.zeros(len(c))
    pos, peak = 1.0, c[0]
    for i in range(len(c)):
        if pos:
            peak = max(peak, c[i])
            if c[i] < peak * (1 - stop_pct / 100):
                pos = 0.0
        elif c[i] > hi20[i]:
            pos, peak = 1.0, c[i]
        out[i] = pos
    return pd.Series(out, index=df.index)


@dataclass(frozen=True)
class Strategy:
    id: str
    name: str
    family: str
    idea: str
    fn: Callable
    grid: tuple


def _g(**kw):
    keys = list(kw)
    n = len(kw[keys[0]])
    return tuple({k: kw[k][i] for k in keys} for i in range(n))


REGISTRY: list[Strategy] = [
    Strategy("sma_trend", "Price above moving average", "Trend",
             "Hold while the close is above its N-day average; otherwise cash.",
             sma_trend, _g(n=[50, 100, 200])),
    Strategy("sma_cross", "Moving-average crossover", "Trend",
             "Hold while the fast average is above the slow average.",
             sma_cross, _g(fast=[20, 50], slow=[100, 200])),
    Strategy("ts_momentum", "Time-series momentum", "Trend",
             "Hold while the trailing 3, 6 or 12 month return is positive.",
             ts_momentum, _g(lookback=[63, 126, 252])),
    Strategy("donchian", "Channel breakout", "Trend",
             "Buy a close above the prior N-day high; sell a close below the prior M-day low.",
             donchian, _g(entry=[20, 55, 100], exit=[10, 20, 50])),
    Strategy("trailing_stop", "Hold with trailing stop", "Risk process",
             "Hold; sell after a fall of X% from the peak; buy back on a new 20-day high.",
             trailing_stop, _g(stop_pct=[5, 10, 20])),
    Strategy("low_vol_regime", "Calm-market filter", "Risk process",
             "Hold only while recent volatility is below its one-year median.",
             low_vol_regime, _g(window=[20, 60])),
    Strategy("rsi2_dip", "Short-term dip in an uptrend", "Mean reversion",
             "Above the 200-day average, buy when 2-day RSI is oversold; sell above the 5-day average.",
             rsi2_dip, _g(threshold=[5, 10, 20])),
    Strategy("bollinger_revert", "Bollinger band reversion", "Mean reversion",
             "Buy a close below the lower 20-day band; sell at the 20-day average.",
             bollinger_revert, _g(k=[1.5, 2.0, 2.5])),
    Strategy("down_streak", "Buy after losing streak", "Mean reversion",
             "Buy after N straight down closes and hold five days.",
             down_streak, _g(n=[3, 4, 5])),
    Strategy("chase_spike", "Chase a price spike", "Chasing",
             "Buy after a five-day jump of X% or more and hold five days.",
             chase_spike, _g(pct=[10, 15, 20])),
    Strategy("turn_of_month", "Turn of the month", "Calendar",
             "Hold only from the 25th through the 2nd of the next month.",
             turn_of_month, ({},)),
    Strategy("sell_in_may", "Sell in May", "Calendar",
             "Hold November through April; cash May through October.",
             sell_in_may, ({},)),
]

BY_ID = {s.id: s for s in REGISTRY}
