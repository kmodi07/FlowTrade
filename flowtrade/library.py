"""Technical-analysis curriculum: methods from the standard books, each written as a
step-by-step rule, coded, and tested on the SPY same-day trade.

A method is "learned" only once it is coded here and tested. `QUEUE` lists methods
not yet coded; the learning loop (a scheduled run) takes the next few each time,
adds them to `LESSONS`, and re-runs the test. A method "holds up" only if days when
its signal was on beat days when it was off in BOTH halves of history.

Every signal is computed from data up to a day's close and applied to the next day.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import daytrade, ledger

PATH = ledger.LEDGER_PATH.with_name("curriculum.json")


def _rsi(c, n):
    ch = c.diff()
    up, dn = ch.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-ch.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 * up / (up + dn)


def _atr(d, n=14):
    pc = d.Close.shift(1)
    tr = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def _adx(d, n=14):
    up, dn = d.High.diff(), -d.Low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index).ewm(alpha=1 / n, adjust=False).mean()
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index).ewm(alpha=1 / n, adjust=False).mean()
    atr = _atr(d, n)
    pdi, mdi = 100 * plus / atr, 100 * minus / atr
    return (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def _macd_hist(c):
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return m - m.ewm(span=9, adjust=False).mean()


def _stoch(d, n=14):
    lo, hi = d.Low.rolling(n).min(), d.High.rolling(n).max()
    return (100 * (d.Close - lo) / (hi - lo)).rolling(3).mean()


def _body(d):
    return (d.Close - d.Open).abs()


L = lambda id, name, book, how, fn: {"id": id, "name": name, "book": book, "how": how, "fn": fn}  # noqa: E731
LESSONS = [
    L("rsi14_oversold", "RSI oversold", "Wilder, New Concepts in Technical Trading Systems",
      "Compute the 14-day RSI; a reading under 30 is oversold.", lambda d: _rsi(d.Close, 14) < 30),
    L("rsi14_overbought", "RSI overbought", "Wilder, New Concepts in Technical Trading Systems",
      "Compute the 14-day RSI; a reading over 70 is overbought.", lambda d: _rsi(d.Close, 14) > 70),
    L("adx_trending", "ADX trend strength", "Wilder, New Concepts in Technical Trading Systems",
      "Compute the 14-day ADX; above 25 the market is trending.", lambda d: _adx(d)[0] > 25),
    L("di_bull", "Directional index bullish", "Wilder, New Concepts in Technical Trading Systems",
      "Plus-DI above minus-DI means buyers are in control.", lambda d: _adx(d)[1] > _adx(d)[2]),
    L("macd_pos", "MACD histogram positive", "Appel, Technical Analysis: Power Tools for Active Investors",
      "12-26 MACD above its 9-day signal line.", lambda d: _macd_hist(d.Close) > 0),
    L("macd_rising", "MACD histogram rising", "Elder, Trading for a Living",
      "The MACD histogram is higher than yesterday: momentum improving.", lambda d: _macd_hist(d.Close).diff() > 0),
    L("elder_impulse", "Elder impulse green", "Elder, Come Into My Trading Room",
      "13-day EMA rising and MACD histogram rising together.",
      lambda d: (d.Close.ewm(span=13, adjust=False).mean().diff() > 0) & (_macd_hist(d.Close).diff() > 0)),
    L("boll_lower", "Below lower Bollinger band", "Bollinger, Bollinger on Bollinger Bands",
      "Close under the 20-day average minus two standard deviations.",
      lambda d: d.Close < d.Close.rolling(20).mean() - 2 * d.Close.rolling(20).std()),
    L("boll_squeeze", "Bollinger squeeze", "Bollinger, Bollinger on Bollinger Bands",
      "Band width at its narrowest in 120 days: a quiet market before a move.",
      lambda d: (d.Close.rolling(20).std() / d.Close.rolling(20).mean()).pipe(lambda w: w <= w.rolling(120).min())),
    L("stoch_oversold", "Stochastic oversold", "Lane's stochastic, in Murphy, Technical Analysis of the Financial Markets",
      "Slow stochastic (14,3) under 20.", lambda d: _stoch(d) < 20),
    L("golden_cross", "50-day above 200-day average", "Murphy, Technical Analysis of the Financial Markets",
      "The 50-day average is above the 200-day average.", lambda d: d.Close.rolling(50).mean() > d.Close.rolling(200).mean()),
    L("ma_stack", "Averages stacked 10 > 20 > 50", "Murphy, Technical Analysis of the Financial Markets",
      "Short averages above longer ones: an orderly uptrend.",
      lambda d: (d.Close.rolling(10).mean() > d.Close.rolling(20).mean()) & (d.Close.rolling(20).mean() > d.Close.rolling(50).mean())),
    L("donchian20", "New 20-day high", "Covel, The Complete TurtleTrader (Donchian breakout)",
      "Close at the highest close of the past 20 days.", lambda d: d.Close >= d.Close.rolling(20).max()),
    L("near_52w_high", "Within 3% of the 52-week high", "O'Neil, How to Make Money in Stocks",
      "Close within 3% of the highest close of the past 252 days.", lambda d: d.Close >= 0.97 * d.Close.rolling(252).max()),
    L("obv_rising", "On-balance volume rising", "Granville, New Key to Stock Market Profits",
      "Add volume on up days, subtract on down days; the total is above its 20-day average.",
      lambda d: (np.sign(d.Close.diff()).fillna(0) * d.Volume).cumsum().pipe(lambda o: o > o.rolling(20).mean())),
    L("vol_climax", "Volume surge", "Edwards and Magee, Technical Analysis of Stock Trends",
      "Volume more than 1.5 times its 50-day average.", lambda d: d.Volume > 1.5 * d.Volume.rolling(50).mean()),
    L("engulfing_bull", "Bullish engulfing candle", "Nison, Japanese Candlestick Charting Techniques",
      "A down day followed by an up day whose body covers the whole prior body.",
      lambda d: (d.Close.shift(1) < d.Open.shift(1)) & (d.Close > d.Open) & (d.Close >= d.Open.shift(1)) & (d.Open <= d.Close.shift(1))),
    L("hammer", "Hammer candle", "Nison, Japanese Candlestick Charting Techniques",
      "Small body near the top of the day's range with a lower shadow at least twice the body.",
      lambda d: ((np.minimum(d.Open, d.Close) - d.Low) >= 2 * _body(d)) & ((d.High - np.maximum(d.Open, d.Close)) <= _body(d)) & (_body(d) > 0)),
    L("doji", "Doji candle", "Nison, Japanese Candlestick Charting Techniques",
      "Open and close almost equal: body under 10% of the day's range.", lambda d: _body(d) < 0.1 * (d.High - d.Low)),
    L("inside_day", "Inside day", "Crabel, Day Trading with Short Term Price Patterns",
      "Today's high and low both inside yesterday's range.", lambda d: (d.High < d.High.shift(1)) & (d.Low > d.Low.shift(1))),
    L("outside_day", "Outside day", "Crabel, Day Trading with Short Term Price Patterns",
      "Today's range covers all of yesterday's.", lambda d: (d.High > d.High.shift(1)) & (d.Low < d.Low.shift(1))),
    L("key_reversal_up", "Key reversal up", "Schwager, Technical Analysis",
      "A new 10-day low during the day, then a close above yesterday's close.",
      lambda d: (d.Low <= d.Low.rolling(10).min()) & (d.Close > d.Close.shift(1))),
    L("atr_expansion", "Range expansion", "Wilder, New Concepts in Technical Trading Systems",
      "Today's true range more than 1.5 times the 14-day average true range.",
      lambda d: (d.High - d.Low) > 1.5 * _atr(d).shift(1)),
    L("close_top_quarter", "Close in the top quarter of the day's range", "Raschke and Connors, Street Smarts",
      "The close is in the top 25% of the day's high-low range.", lambda d: (d.Close - d.Low) >= 0.75 * (d.High - d.Low)),
]
QUEUE = [
    ("Ichimoku cloud", "Hosoda's method, in Elliott, Ichimoku Charts"), ("Parabolic SAR", "Wilder, New Concepts in Technical Trading Systems"),
    ("Williams %R", "Williams, How I Made One Million Dollars Last Year Trading Commodities"), ("Keltner channels", "Raschke and Connors, Street Smarts"),
    ("Holy Grail (ADX pullback to the 20-day average)", "Raschke and Connors, Street Smarts"), ("Turtle Soup (failed 20-day low)", "Raschke and Connors, Street Smarts"),
    ("Morning star and evening star", "Nison, Japanese Candlestick Charting Techniques"), ("Three white soldiers and three black crows", "Nison, Japanese Candlestick Charting Techniques"),
    ("Head and shoulders", "Edwards and Magee, Technical Analysis of Stock Trends"), ("Double top and double bottom", "Bulkowski, Encyclopedia of Chart Patterns"),
    ("Flags and pennants", "Bulkowski, Encyclopedia of Chart Patterns"), ("Cup with handle", "O'Neil, How to Make Money in Stocks"),
    ("Pivot points", "Person, A Complete Guide to Technical Trading Tactics"), ("Fibonacci retracements", "Murphy, Technical Analysis of the Financial Markets"),
    ("Chaikin money flow", "Achelis, Technical Analysis from A to Z"), ("Money flow index", "Achelis, Technical Analysis from A to Z"),
    ("Commodity channel index", "Lambert's CCI, in Achelis, Technical Analysis from A to Z"), ("Rate of change", "Pring, Technical Analysis Explained"),
    ("Know Sure Thing", "Pring, Technical Analysis Explained"), ("Force index", "Elder, Trading for a Living"),
    ("Triple screen", "Elder, Trading for a Living"), ("Wyckoff spring", "Pruden, The Three Skills of Top Trading"),
    ("Volatility contraction pattern", "Minervini, Trade Like a Stock Market Wizard"), ("Stage analysis (30-week average)", "Weinstein, Secrets for Profiting in Bull and Bear Markets"),
    ("Darvas box", "Darvas, How I Made $2,000,000 in the Stock Market"), ("Opening range breakout", "Crabel, Day Trading with Short Term Price Patterns"),
    ("Cumulative RSI", "Connors and Alvarez, Short Term Trading Strategies That Work"), ("Percent of days up in ten", "Connors and Alvarez, High Probability ETF Trading"),
    ("Market breadth thrust", "Zweig, Winning on Wall Street"), ("Point and figure breakout", "du Plessis, The Definitive Guide to Point and Figure"),
]


def study(spy: pd.DataFrame, vix: pd.Series, mult: float, warmup: int = 500) -> dict:
    t = daytrade.trades(spy, vix, mult)
    ret = (t[t.bull].set_index("day").sold / daytrade.PAY - 1).iloc[warmup:]
    half, rows = len(ret) // 2, []
    for les in LESSONS:
        sig = les["fn"](spy).shift(1).reindex(ret.index).fillna(False).astype(bool)   # yesterday's reading, used today
        a = [float(ret.iloc[sl][sig.iloc[sl] == v].mean()) if (sig.iloc[sl] == v).sum() >= 20 else None
             for sl in (slice(0, half), slice(half, None)) for v in (True, False)]
        ok = None not in a
        g1, g2 = (a[0] - a[1], a[2] - a[3]) if ok else (0, 0)
        rows.append({k: les[k] for k in ("id", "name", "book", "how")} | {
            "days_on": int(sig.sum()), "h1_on": a[0], "h1_off": a[1], "h2_on": a[2], "h2_off": a[3],
            "verdict": "too few days" if not ok else "helps" if g1 > 0 and g2 > 0 else "warns" if g1 < 0 and g2 < 0 else "no consistent effect",
            "edge": float(min(abs(g1), abs(g2))) if ok and g1 * g2 > 0 else 0.0})
    rows.sort(key=lambda r: -r["edge"])
    out = {"tested": rows, "queue": [{"name": n, "book": b} for n, b in QUEUE], "first_day": f"{ret.index[0]:%Y-%m-%d}",
           "last_day": f"{ret.index[-1]:%Y-%m-%d}", "days": int(len(ret)), "base": float(ret.mean())}
    PATH.write_text(json.dumps(out, indent=1))
    return out
