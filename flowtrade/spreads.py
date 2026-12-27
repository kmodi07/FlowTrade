"""Debit spread study.

Free sources carry no historical option quotes, so entry premiums are MODELLED
with Black-Scholes. Implied volatility is the real VIX for SPY and the real VXN
for QQQ; for single stocks it is a proxy fitted on SPY against VIX and checked on
QQQ against VXN (mean error 3 volatility points). A skew lowers the volatility of
out-of-the-money calls, as in real markets. The payoff at expiry needs no model;
it comes from the actual closing price.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import evaluate, indicators

FOCUS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "SPY", "QQQ"]
INDEX_FUNDS = {"SPY", "QQQ"}
DTE = 21                 # trading days to expiry, about 30 calendar days
RATE = 0.03
IV_MULT = 1.0            # multiplier on the implied-volatility estimate, for sensitivity runs
IV_FIT = (0.054, 0.576, 0.291)   # VIX ~ a + b * 30-day realised + c * 252-day realised (SPY, 1990-2026)
SKEW = {"index": 3.0, "stock": 1.5}   # relative fall in volatility per unit of log-moneyness
ENTRY_SLIP, EXIT_SLIP = 0.05, 0.02   # share of premium lost to the bid-ask spread
MIN_TRADES = 3
CALL_GRID = ((0.0, 0.05), (-0.03, 0.03), (0.02, 0.08))   # long, short strike as % from spot
PUT_GRID = ((0.0, -0.05), (0.03, -0.03), (-0.02, -0.08))
ITM_GRID = ((-0.05, 0.0), (-0.08, -0.03))
# Variants explored on 2026-12-27 while looking for fixes (strikes, expiry lengths, exits, filters).
# Only three were kept; all 45 count against the significance test.
EXPLORED_VARIANTS = 77


def _cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_price(s: float, k: float, t: float, vol: float, call: bool, r: float = RATE) -> float:
    if t <= 0 or vol <= 0:
        return max(0.0, (s - k) if call else (k - s))
    d1 = (math.log(s / k) + (r + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if call:
        return s * _cdf(d1) - k * math.exp(-r * t) * _cdf(d2)
    return k * math.exp(-r * t) * _cdf(-d2) - s * _cdf(-d1)


def strike_vol(atm: float, s: float, k: float, slope: float) -> float:
    return atm * float(np.clip(1 - slope * math.log(k / s), 0.6, 1.6))


def spread_debit(s: float, k_long: float, k_short: float, atm_vol: float, call: bool,
                 slope: float = SKEW["stock"], days: int = DTE) -> float:
    t = days / 252
    return (bs_price(s, k_long, t, strike_vol(atm_vol, s, k_long, slope), call)
            - bs_price(s, k_short, t, strike_vol(atm_vol, s, k_short, slope), call))


def implied_vol(ticker: str, df: pd.DataFrame, vol_index: dict | None = None) -> pd.Series:
    """At-the-money implied volatility estimate known at each close."""
    r = df.Close.pct_change()
    a, b, c = IV_FIT
    proxy = a + b * r.rolling(30).std() * math.sqrt(252) + c * r.rolling(252).std() * math.sqrt(252)
    real = (vol_index or {}).get(ticker)
    if real is not None:
        proxy = real.reindex(df.index).fillna(proxy)
    return proxy


def spread_payoff(s_exp: float, k_long: float, k_short: float, call: bool) -> float:
    width = abs(k_short - k_long)
    return float(np.clip((s_exp - k_long) if call else (k_long - s_exp), 0, width))


@dataclass(frozen=True)
class SpreadStrategy:
    id: str
    name: str
    side: str            # "Bull call" or "Bear put"
    idea: str
    entry: Callable      # (prices, features) -> boolean Series known at each close
    grid: tuple | None = None       # strike pairs to choose from; default depends on side
    dte: int = DTE                  # trading days to expiry
    tickers: frozenset | None = None  # restrict to these symbols; default is the whole focus list

    def legs(self) -> tuple:
        return self.grid or (CALL_GRID if self.side == "Bull call" else PUT_GRID)


# Market-wide evidence the committee rule needs: SPY's indicator table and the 10-year yield.
# Filled in by run() (and by the caller for rates). Empty means the committee cannot vote.
CONTEXT: dict = {}


def committee_votes(df, f) -> pd.DataFrame:
    """One yes/no column per evidence agent, each known at that day's close."""
    spy, y10 = CONTEXT.get("spy"), CONTEXT.get("y10")
    v = pd.DataFrame(index=df.index)
    if spy is None or y10 is None:
        return v
    v["Volatility calm"] = f.vol_ratio < 1
    v["Market in uptrend"] = (spy.vs_sma200 > 0).reindex(df.index).fillna(False)
    v["Not overbought"] = f.rsi14 < 0.7
    v["Rates not jumping"] = (y10 - y10.shift(21)).reindex(df.index, method="ffill") < 0.25
    v["As strong as the market"] = f.ret_63 >= spy.ret_63.reindex(df.index)
    v["Short-term pullback"] = f.ret_5 < 0
    return v


def _committee(df, f):
    v = committee_votes(df, f)
    if v.empty:
        return pd.Series(False, index=df.index)
    return _trend(df, f) & v.all(axis=1)


def _trend(df, f):
    return f.vs_sma200 > 0


SPREADS = [
    SpreadStrategy("spread_always", "Every month, no filter", "Bull call",
                   "Open a new bull call spread as soon as the last one expires. The baseline.",
                   lambda df, f: pd.Series(True, index=df.index)),
    SpreadStrategy("spread_trend", "Uptrend only", "Bull call",
                   "Open only while the price is above its 200-day average.", _trend),
    SpreadStrategy("spread_pullback", "Pullback in an uptrend", "Bull call",
                   "Above the 200-day average and 14-day RSI below 45: buy the dip inside a rising trend.",
                   lambda df, f: _trend(df, f) & (f.rsi14 < 0.45)),
    SpreadStrategy("spread_breakout", "New 55-day high", "Bull call",
                   "Open on a close at a new 55-day high.",
                   lambda df, f: df.Close >= df.Close.rolling(55).max()),
    SpreadStrategy("spread_momentum", "Six-month and one-month momentum", "Bull call",
                   "Open only when both the 6-month and the 1-month return are positive.",
                   lambda df, f: (f.ret_63 > 0) & (df.Close / df.Close.shift(126) > 1) & (f.ret_21 > 0)),
    SpreadStrategy("spread_calm", "Uptrend with calm volatility", "Bull call",
                   "Above the 200-day average while recent volatility is below its one-year norm, so premiums are cheaper.",
                   lambda df, f: _trend(df, f) & (f.vol_ratio < 1)),
    SpreadStrategy("spread_bear", "Downtrend bear put", "Bear put",
                   "Open a bear put spread while the price is below its 200-day average and falling over the past month.",
                   lambda df, f: (f.vs_sma200 < 0) & (f.ret_21 < 0)),
    # --- second generation: changes tested after the losing year to 2026-12 ---
    SpreadStrategy("spread_calm_itm", "Calm uptrend, in-the-money strikes", "Bull call",
                   "Same entry as the calm-uptrend rule, but the long strike sits 5-8% below the share price. "
                   "Wins more often for a smaller gain; the stock can slip a little and the trade still pays.",
                   lambda df, f: _trend(df, f) & (f.vol_ratio < 1), grid=ITM_GRID),
    SpreadStrategy("spread_index_itm", "Index funds only, calm uptrend, in-the-money", "Bull call",
                   "The in-the-money calm-uptrend spread on SPY and QQQ only: no single-company shocks.",
                   lambda df, f: _trend(df, f) & (f.vol_ratio < 1), grid=ITM_GRID, tickers=frozenset(INDEX_FUNDS)),
    SpreadStrategy("spread_calm_3m", "Calm uptrend, three-month expiry", "Bull call",
                   "The calm-uptrend spread held for about three months instead of one, giving the trend time to work.",
                   lambda df, f: _trend(df, f) & (f.vol_ratio < 1), grid=((0.0, 0.05), (-0.05, 0.0)), dte=63),
    # --- ideas commonly credited on Reddit for fast gains, stated as testable rules ---
    SpreadStrategy("spread_lotto", "Weekly lottery ticket (Reddit)", "Bull call",
                   "A cheap one-week spread well above the share price, bought in an uptrend. Small cost, large payoff if the stock jumps.",
                   _trend, grid=((0.03, 0.06), (0.02, 0.05)), dte=5),
    SpreadStrategy("spread_weekly", "One-week directional (Reddit)", "Bull call",
                   "A one-week at-the-money spread in an uptrend with rising momentum: the short-dated directional bet.",
                   lambda df, f: _trend(df, f) & (f.ret_5 > 0), grid=((0.0, 0.03), (-0.02, 0.02)), dte=5),
    SpreadStrategy("spread_dip", "Buy the dip (Reddit)", "Bull call",
                   "After a one-day fall of 3% or more in a stock that is still in an uptrend, buy a two-week spread.",
                   lambda df, f: _trend(df, f) & (df.Close.pct_change() < -0.03), grid=((0.0, 0.05), (-0.03, 0.03)), dte=10),
    SpreadStrategy("spread_45d", "45-day spread on liquid names (Reddit)", "Bull call",
                   "The small-account approach from r/options: spreads with about 45 days to expiry, at or slightly in the money, in an uptrend.",
                   _trend, grid=((0.0, 0.05), (-0.03, 0.03)), dte=31),
    SpreadStrategy("spread_committee", "All six agents agree, in-the-money", "Bull call",
                   "Uptrend, and every evidence agent votes yes: volatility calm, market in an uptrend, not overbought, "
                   "interest rates not jumping, stock at least as strong as the market, and a short-term pullback.",
                   _committee, grid=ITM_GRID),
]
BY_ID = {s.id: s for s in SPREADS}


def trades(df: pd.DataFrame, entry: pd.Series, legs: tuple, call: bool, iv: pd.Series,
           slope: float, iv_mult: float = IV_MULT, dte: int = DTE) -> pd.DataFrame:
    """Non-overlapping spreads: enter at a close when `entry` is true, hold to expiry."""
    c, vol, ok = df.Close.values, iv.values, entry.fillna(False).values
    rows, i, n = [], 0, len(c)
    while i + dte < n:
        if ok[i] and vol[i] == vol[i] and vol[i] > 0:
            k1, k2 = c[i] * (1 + legs[0]), c[i] * (1 + legs[1])
            debit = spread_debit(c[i], k1, k2, vol[i] * iv_mult, call, slope, dte) * (1 + ENTRY_SLIP)
            if debit > 1e-9:
                pay = spread_payoff(c[i + dte], k1, k2, call) * (1 - EXIT_SLIP)
                rows.append((df.index[i], df.index[i + dte], pay / debit - 1, debit / abs(k2 - k1)))
                i += dte
                continue
        i += 1
    return pd.DataFrame(rows, columns=["entry", "expiry", "ret", "debit_share"])


def run(prices: dict, iv_mult: float = IV_MULT, vol_index: dict | None = None):
    """Walk-forward trials: pick the strike pair on the prior five years, score on the era."""
    rows, kept = [], {}
    if "SPY" in prices:
        CONTEXT["spy"] = indicators.features(prices["SPY"])
    for t, df in prices.items():
        f = indicators.features(df)
        iv = implied_vol(t, df, vol_index)
        slope = SKEW["index" if t in INDEX_FUNDS else "stock"]
        for s in SPREADS:
            if s.tickers and t not in s.tickers:
                continue
            call = s.side == "Bull call"
            grid = s.legs()
            sig = s.entry(df, f)
            tr = [trades(df, sig, g, call, iv, slope, iv_mult, s.dte) for g in grid]
            for e in evaluate.ERAS:
                lo, hi = pd.Timestamp(f"{e[0]}-01-01"), pd.Timestamp(f"{e[1]}-12-31")
                tlo = pd.Timestamp(f"{e[0] - evaluate.TRAIN_YEARS}-01-01")
                if df.index[0] > tlo + pd.Timedelta(days=366):
                    continue

                def window(x, a, b):
                    return x[(x.entry >= a) & (x.expiry <= b)]
                train = [window(x, tlo, lo - pd.Timedelta(days=1)) for x in tr]
                best = max(range(len(grid)), key=lambda j: train[j].ret.mean() if len(train[j]) >= MIN_TRADES else -9)
                test = window(tr[best], lo, hi)
                if len(test) < MIN_TRADES:
                    continue
                kept[(s.id, t, evaluate.era_label(e))] = test
                rows.append({"strategy": s.id, "ticker": t, "era": evaluate.era_label(e),
                             "param": f"{grid[best][0]:+.0%} / {grid[best][1]:+.0%}", "leg": best,
                             "n_trades": len(test), "n_winners": int((test.ret > 0).sum()),
                             "ret": float(test.ret.mean()), "worst": float(test.ret.min()),
                             "win": bool(test.ret.mean() > 0)})
    return pd.DataFrame(rows), kept
