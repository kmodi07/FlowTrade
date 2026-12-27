"""SPY same-day debit spreads: buy a $1-wide in-the-money spread at the open for about
$0.85 and sell it at the close for up to $0.98.

Tested on daily open and close prices. The spread's strikes are placed where a pricing
model says the spread is worth the entry price, using yesterday's VIX scaled to the
part of a day's movement that happens between the open and the close. The scale is
learned only from earlier days. The big unknown is how same-day options are really
priced against that model, so three pricing cases are reported. Real quotes are needed
to settle it. No orders are placed.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

WIDTH = 1 / 740          # $1 on a $740 share, kept in proportion through history
PAY, SELL_CAP, EXIT_SLIP = 0.85, 0.98, 0.02
PRICING = {"fair": 1.00, "slightly dear": 1.10, "dear": 1.20}   # option-implied move / realistic move
MAX_PER_WEEK = 3         # pattern day trader limit for accounts under $25,000


def _cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _call(s, k, sd):
    d1 = (math.log(s / k) + sd * sd / 2) / sd
    return s * _cdf(d1) - k * _cdf(d1 - sd)


def spread_value(s, k, w, sd, bull=True):
    """Bull: long call k, short call k+w. Bear: long put k+w, short put k (same value by parity as w minus the call spread)."""
    cs = _call(s, k, sd) - _call(s, k + w, sd)
    return cs if bull else w - cs


def strike_for(s, w, sd, target, bull=True):
    """Lower strike k so the spread is worth `target` (as a share of the width)."""
    lo, hi = s * 0.9, s * 1.1
    for _ in range(50):
        mid = (lo + hi) / 2
        v = spread_value(s, mid, w, sd, bull) / w
        if (v > target) == bull:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def trades(spy: pd.DataFrame, vix: pd.Series, mult: float) -> pd.DataFrame:
    df = pd.DataFrame({"o": spy.Open, "c": spy.Close, "pc": spy.Close.shift(1), "vix": vix.reindex(spy.index).shift(1)}).dropna()
    move = np.log(df.c / df.o).abs()
    raw = df.vix / math.sqrt(252)
    scale = (move / raw).expanding(250).median().shift(1) / 0.6745     # median |move| -> sd, earlier days only
    df["sd"] = raw * scale
    df["up"] = (df.pc > spy.Close.rolling(20).mean().shift(1).reindex(df.index))
    df["calm"] = df.vix < vix.rolling(20).mean().reindex(spy.index).shift(1).reindex(df.index)
    df = df.dropna()
    rows = []
    for r in df.itertuples():
        w = r.o * WIDTH
        for bull in (True, False):
            k = strike_for(r.o, w, r.sd * mult, PAY - 0.01, bull)      # one cent of the price is the bid-ask cost
            end = min(max(r.c - k, 0), w) if bull else min(max(k + w - r.c, 0), w)
            out = max(min(end / w, SELL_CAP) - (EXIT_SLIP if end < w else 0), 0)
            rows.append((r.Index, bull, r.up, r.calm, (r.o - k - w) / r.o if bull else (k - r.o) / r.o, out, out / PAY - 1, r.sd))
    return pd.DataFrame(rows, columns=["day", "bull", "up", "calm", "cushion", "sold", "ret", "sd"])


RULES = {
    "Bull call every day": lambda t: t[t.bull],
    "Bear put every day": lambda t: t[~t.bull],
    "With the 20-day trend (bull above, bear below)": lambda t: t[t.bull == t.up],
    "Bull call only when above the 20-day trend": lambda t: t[t.bull & t.up],
    "Bull call, above trend and volatility calm": lambda t: t[t.bull & t.up & t.calm],
}


def _three_a_week(x: pd.DataFrame) -> pd.DataFrame:
    return x.groupby([x.day.dt.isocalendar().year, x.day.dt.isocalendar().week], group_keys=False).head(MAX_PER_WEEK)


def ladder(x: pd.DataFrame, start=100.0, goal=2000.0, stake=1.0) -> dict:
    """$100 account, whole contracts at $85 each, up to three day trades a week."""
    x, res, months = _three_a_week(x).reset_index(drop=True), {"reached": 0, "bust": 0, "unfinished": 0}, []
    for s0 in range(0, len(x) - 1, 21):
        bal, out = start, "unfinished"
        for j in range(s0, len(x)):
            n = int(bal * stake // (PAY * 100)) or (1 if bal >= PAY * 100 else 0)
            if n == 0:
                out = "bust"
                break
            bal += n * 100 * (x.sold[j] - PAY)
            if bal >= goal:
                out = "reached"
                months.append((x.day[j] - x.day[s0]).days / 30.4)
                break
        res[out] += 1
    return res | {"runs": sum(res.values()), "median_months": float(np.median(months)) if months else None, "stake": stake}


def study(spy: pd.DataFrame, vix: pd.Series) -> dict:
    out = {"cases": list(PRICING), "rules": [], "pay": PAY, "sell_cap": SELL_CAP, "breakeven": PAY / SELL_CAP}
    last = spy.index[-1] - pd.Timedelta(days=365)
    allt = {name: trades(spy, vix, m) for name, m in PRICING.items()}
    for rule, pick in RULES.items():
        row = {"rule": rule, "cases": {}}
        for name, t in allt.items():
            x = _three_a_week(pick(t))
            yr = x.groupby(x.day.dt.year).ret.mean()
            ly = x[x.day >= last]
            row["cases"][name] = {"n": int(len(x)), "full": float((x.sold >= SELL_CAP - 1e-9).mean()), "lost_all": float((x.sold == 0).mean()),
                                  "avg": float(x.ret.mean()), "years_up": int((yr > 0).sum()), "years": int(len(yr)),
                                  "last_n": int(len(ly)), "last_avg": float(ly.ret.mean()), "cushion": float(x.cushion.median()),
                                  "ladder": ladder(pick(t)), "ladder_half": ladder(pick(t), stake=0.5)}
        out["rules"].append(row)
    out["first_day"], out["last_day"] = f"{allt['fair'].day.min():%Y-%m-%d}", f"{allt['fair'].day.max():%Y-%m-%d}"
    return out


if __name__ == "__main__":
    from . import sources
    s = study(sources.prices("SPY"), sources.prices("%5EVIX").Close)
    print(s["first_day"], s["last_day"], "breakeven win rate", round(s["breakeven"], 3))
    for r in s["rules"]:
        for c, v in r["cases"].items():
            print(f"{r['rule'][:44]:44s} {c:13s} n={v['n']:5d} full={v['full']:.3f} zero={v['lost_all']:.3f} avg={v['avg']:+.4f} "
                  f"yrs+={v['years_up']}/{v['years']} last12m={v['last_avg']:+.4f} cushion={v['cushion']:.4f} ladder={v['ladder']['reached']}/{v['ladder']['runs']} "
                  f"bust={v['ladder']['bust']} months={v['ladder']['median_months']} half={v['ladder_half']['reached']}/{v['ladder_half']['bust']}")
