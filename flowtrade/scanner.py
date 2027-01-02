"""Monthly stock scan for debit spreads: look at 100+ optionable stocks and funds, shortlist
the 10 that deserve a closer look for a one-month bull call debit spread.

This is a research filter, not a buy list. At each month-end every stock is scored on what
the earlier tests found to matter for debit spreads (trend, strength, calm volatility, a
short-term pullback inside an uptrend), using prices up to that day only. The ten highest
scores make that month's edition. The scorecard then prices a one-month bull call spread
on every stock scanned (buy the at-the-money call, sell the call one expected monthly move
higher, modelled prices with entry and exit costs) and reports how many of the shortlist's
spreads made money against all stocks scanned.

Caveats stated on the page: option prices are modelled, and the list is made of companies
that are large today, so past results are flattered.

Refresh with `python3 -m flowtrade.scanner` (slow the first time: the price source is rate
limited). The result is saved to ledger/stock_scan.json and shown on the dashboard.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

from . import indicators, ledger, sources, spreads

PATH = ledger.LEDGER_PATH.with_name("stock_scan.json")
TOP, MIN_STOCKS, FIRST = 10, 50, "2007-01-01"
FUNDS = "SPY QQQ IWM DIA XLF XLK XLE XLV XLI XLY XLP XLU XLB SMH GLD TLT".split()
UNIVERSE = FUNDS + """AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO BRK-B JPM V MA UNH XOM JNJ PG HD COST ABBV MRK CVX KO PEP WMT BAC LLY
ORCL CRM ADBE NFLX AMD INTC CSCO QCOM TXN IBM ACN MCD NKE DIS CMCSA VZ T PFE TMO ABT DHR BMY AMGN GILD CVS UNP UPS HON CAT DE BA GE
LMT RTX MMM GS MS C WFC AXP BLK SCHW SPGI LOW TGT SBUX BKNG PYPL NOW INTU AMAT MU LRCX ADI PANW UBER ABNB SHOP COIN PLTR SNOW F GM
COP SLB OXY LIN NEE DUK SO MDT ISRG VRTX REGN ZTS MO PM CL""".split()


def load(max_age_h: float = 24, pause: float = 2.5) -> tuple[dict, list[str]]:
    px, failed = {}, []
    for t in UNIVERSE:
        cached = sources.CACHE / f"px_{t}.json"
        fresh = cached.exists() and time.time() - cached.stat().st_mtime < max_age_h * 3600
        try:
            px[t] = sources.prices(t, max_age_h)
        except Exception:  # noqa: BLE001
            failed.append(t)
        if not fresh:
            time.sleep(pause)
    return px, failed


def features(px: dict) -> dict:
    """Each frame is days x stocks, using data up to and including each row's day."""
    cal = px["SPY"].index
    c = pd.DataFrame({t: d.Close for t, d in px.items()}).reindex(cal)
    iv = pd.DataFrame({t: spreads.implied_vol(t, d) for t, d in px.items()}).reindex(cal)
    rsi = pd.DataFrame({t: indicators.rsi(d.Close) for t, d in px.items()}).reindex(cal)
    r = c.pct_change(fill_method=None)
    f = {"c": c, "iv": iv, "rsi": rsi, "m30": c / c.shift(21) - 1, "m90": c / c.shift(63) - 1, "a50": c > c.rolling(50).mean(),
         "a200": c > c.rolling(200).mean(), "calm": r.rolling(20).std() < r.rolling(60).std()}
    ok = c.rolling(200).mean().notna() & iv.notna() & c.notna()
    rank = lambda x: x.where(ok).rank(axis=1, pct=True)  # noqa: E731
    f["score"] = (0.25 * rank(f["m90"]) + 0.10 * rank(f["m30"]) + 0.20 * f["a200"] + 0.10 * f["a50"] + 0.15 * f["calm"]
                  + 0.20 * (rank(-rsi) * f["a200"])).where(ok)
    f["ok"] = ok
    return f


def spread(s0: float, iv: float, ticker: str) -> tuple[float, float, float]:
    """Long strike, short strike and cost per share of the one-month bull call spread."""
    k2 = s0 * (1 + iv * math.sqrt(spreads.DTE / 252))
    slope = spreads.SKEW["index" if ticker in FUNDS else "stock"]
    return s0, k2, spreads.spread_debit(s0, s0, k2, iv, True, slope, spreads.DTE) * (1 + spreads.ENTRY_SLIP)


def _reasons(f: dict, day, s: str) -> list[str]:
    m90, m30, rsi = (float(f[k].at[day, s]) for k in ("m90", "m30", "rsi"))
    out = [f"{'Up' if m90 >= 0 else 'Down'} {abs(m90):.0%} over three months, {'up' if m30 >= 0 else 'down'} {abs(m30):.0%} over one month"]
    out.append("Above its 200-day average" + (" and its 50-day average" if f["a50"].at[day, s] else ", dipped below its 50-day average")
               if f["a200"].at[day, s] else "Below its 200-day average")
    if f["calm"].at[day, s]:
        out.append("Daily swings are smaller than they were over the past three months")
    if rsi < 45 and f["a200"].at[day, s]:
        out.append(f"Short-term pullback inside an uptrend (RSI {rsi:.0f})")
    return out


def scan(max_age_h: float = 24) -> dict:
    px, failed = load(max_age_h)
    f = features(px)
    c, cal = f["c"], f["c"].index
    today = cal[-1]
    pos = {d: i for i, d in enumerate(cal)}
    ends = [d for d in c.groupby(cal.to_period("M")).tail(1).index
            if d >= pd.Timestamp(FIRST) and f["ok"].loc[d].sum() >= MIN_STOCKS and (d < today or d.is_month_end or (d + pd.offsets.BDay(1)).month != d.month)]
    picks = {d: list(f["score"].loc[d].dropna().sort_values(ascending=False).index[:TOP]) for d in ends}
    track = []
    for a in ends:
        j = pos[a] + spreads.DTE
        if j >= len(cal):
            continue
        b, res = cal[j], {}
        for s in f["ok"].columns[f["ok"].loc[a]]:
            s0, st = float(c.at[a, s]), float(c.at[b, s])
            if not np.isfinite(st):
                continue
            k1, k2, debit = spread(s0, float(f["iv"].at[a, s]), s)
            res[s] = min(max(st - k1, 0), k2 - k1) * (1 - spreads.EXIT_SLIP) / debit - 1
        mine = [res[s] for s in picks[a] if s in res]
        allr = list(res.values())
        track.append({"edition": f"{(a + pd.offsets.MonthBegin(1)):%Y-%m}", "picked_on": f"{a:%Y-%m-%d}", "through": f"{b:%Y-%m-%d}",
                      "win": float(np.mean([x > 0 for x in mine])), "ret": float(np.mean(mine)), "win_all": float(np.mean([x > 0 for x in allr])),
                      "ret_all": float(np.mean(allr)), "spy": float(res.get("SPY", np.nan)), "n": len(allr),
                      "stocks": [[s, float(res[s])] for s in picks[a] if s in res]})
    cur, prev = ends[-1], ends[-2]
    short = []
    for s in picks[cur]:
        k1, k2, debit = spread(float(c.at[cur, s]), float(f["iv"].at[cur, s]), s)
        short.append({"stock": s, "price": float(c.at[cur, s]), "now": float(c.at[today, s]), "since": float(c.at[today, s] / c.at[cur, s] - 1),
                      "long": round(k1), "short": round(k2), "cost": round(debit * 100), "max_profit": round((k2 - k1 - debit) * 100),
                      "score": float(f["score"].at[cur, s]), "new": s not in picks[prev], "reasons": _reasons(f, cur, s)})
    w, wa = np.array([t["win"] for t in track]), np.array([t["win_all"] for t in track])
    return {"edition": f"{(cur + pd.offsets.MonthBegin(1)):%B %Y}", "picked_on": f"{cur:%Y-%m-%d}", "asof": f"{today:%Y-%m-%d}",
            "next_edition": f"{(cur + pd.offsets.MonthBegin(2)):%B 1, %Y}", "listed": len(UNIVERSE), "scanned": int(f["ok"].loc[cur].sum()),
            "failed": failed, "shortlist": short, "dropped": [s for s in picks[prev] if s not in picks[cur]], "track": track,
            "stats": {"months": len(track), "first": track[0]["edition"], "win": float(w.mean()), "win_all": float(wa.mean()),
                      "ret": float(np.mean([t["ret"] for t in track])), "ret_all": float(np.mean([t["ret_all"] for t in track])),
                      "beat": int((w > wa).sum()), "tied": int((w == wa).sum()), "all_won": int((w == 1).sum()), "none_won": int((w == 0).sum()),
                      "last12_win": float(w[-12:].mean()), "last12_win_all": float(wa[-12:].mean()),
                      "last12_ret": float(np.mean([t["ret"] for t in track[-12:]])), "last12_ret_all": float(np.mean([t["ret_all"] for t in track[-12:]]))}}


def saved() -> dict | None:
    return json.loads(PATH.read_text()) if PATH.exists() else None


if __name__ == "__main__":
    r = scan()
    PATH.write_text(json.dumps(r, indent=1))
    print(r["edition"], "scanned", r["scanned"], "of", r["listed"], "failed", r["failed"])
    print([(s["stock"], s["long"], s["short"], s["cost"]) for s in r["shortlist"]], "dropped", r["dropped"])
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r["stats"].items()})
