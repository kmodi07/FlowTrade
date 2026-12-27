"""Technical indicators. All are causal: the value on day t uses data up to t."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def macd_hist(close: pd.Series) -> pd.Series:
    line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return line - line.ewm(span=9, adjust=False).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df.Close.shift(1)
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature table used by the forecasting model and the dashboard snapshot."""
    c, r = df.Close, df.Close.pct_change()
    sd20 = c.rolling(20).std()
    f = pd.DataFrame(index=df.index)
    for n in (5, 21, 63, 252):
        f[f"ret_{n}"] = c / c.shift(n) - 1
    f["vs_sma50"] = c / c.rolling(50).mean() - 1
    f["vs_sma200"] = c / c.rolling(200).mean() - 1
    f["rsi14"] = rsi(c) / 100
    f["macd_hist"] = macd_hist(c) / c
    f["boll_z"] = (c - c.rolling(20).mean()) / sd20.replace(0, np.nan)
    f["vol_ratio"] = r.rolling(20).std() / r.rolling(252).std()
    f["volume_z"] = (df.Volume.rolling(5).mean() / df.Volume.rolling(252).mean()).clip(upper=10)
    f["atr_pct"] = atr(df) / c
    f["off_high"] = c / c.rolling(252).max() - 1
    return f.replace([np.inf, -np.inf], np.nan)
