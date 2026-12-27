"""Trading desk replay: past years walked one day at a time as a paper account.

Each decision uses only what was known at that day's close; the result appears
only when the spread expires. Two rule books are run:

  v1  first attempt: every spread rule that fires (and is not on the avoid list)
      opens one contract.
  v2  after the fact-check of v1: one open spread per stock, and a cap on the
      total premium at risk.

Both have a cap on the cost of one trade and a kill switch. A control account
buys a spread every month with no analysis, so the rules have something to beat.
v2 was designed from the last twelve months, so only the earlier years are a
fair test of it. Option prices are modelled (see spreads.py). No orders are placed.
"""
from __future__ import annotations

import pandas as pd

from . import indicators, ledger, spreads

START = 100_000.0
MAX_TRADE_COST = 2_500.0      # most that one spread may cost
KILL_SWITCH = 0.80            # stop opening trades once the balance falls below 80% of the start
MAX_AT_RISK = 0.15            # v2: total premium in open spreads, as a share of the balance
CONTROL = "spread_always"
FACTORS = {"vol_rising": "Volatility was rising", "vol_calm": "Volatility was calm", "month_up": "Stock rose over the prior month",
           "month_down": "Stock fell over the prior month", "overbought": "RSI above 70", "pullback": "RSI below 40",
           "off_high": "More than 10% below its high"}


def _debate(f) -> tuple[str, str, list[str]]:
    bull, bear, flags = [], [], []
    (bull if f.vs_sma200 > 0 else bear).append(f"{f.vs_sma200:+.1%} vs 200-day average")
    (bull if f.ret_21 > 0 else bear).append(f"{f.ret_21:+.1%} over the past month")
    flags.append("month_up" if f.ret_21 > 0 else "month_down")
    rsi = f.rsi14 * 100
    if rsi > 70:
        bear.append(f"RSI {rsi:.0f}: overbought")
        flags.append("overbought")
    elif rsi < 40:
        bull.append(f"RSI {rsi:.0f}: pulled back")
        flags.append("pullback")
    (bear if f.vol_ratio > 1 else bull).append("volatility rising" if f.vol_ratio > 1 else "volatility calm")
    flags.append("vol_rising" if f.vol_ratio > 1 else "vol_calm")
    if f.off_high < -0.10:
        bear.append(f"{f.off_high:.0%} below its high")
        flags.append("off_high")
    return "; ".join(bull) or "no supporting evidence", "; ".join(bear) or "no warning signs", flags


def candidates(px: dict, vol_index: dict | None, trials: pd.DataFrame, kept: dict, since: str) -> list[dict]:
    """Every trade the rules would have opened since `since`, valued on each day it was held."""
    names = {s.id: s.name for s in spreads.SPREADS}
    feats = {t: indicators.features(d) for t, d in px.items()}
    ivs = {t: spreads.implied_vol(t, d, vol_index).values for t, d in px.items()}
    legs = {(r.strategy, r.ticker, r.era): int(r.leg) for r in trials.itertuples()}
    out = []
    for (sid, t, e), tr in kept.items():
        s, df = spreads.BY_ID[sid], px[t]
        leg, c, iv = s.legs()[legs[(sid, t, e)]], df.Close.values, ivs[t]
        call, slope = s.side == "Bull call", spreads.SKEW["index" if t in spreads.INDEX_FUNDS else "stock"]
        for r in tr[tr.entry >= since].itertuples():
            i0, i1 = df.index.get_loc(r.entry), df.index.get_loc(r.expiry)
            k1, k2 = c[i0] * (1 + leg[0]), c[i0] * (1 + leg[1])
            debit = spreads.spread_debit(c[i0], k1, k2, iv[i0], call, slope, s.dte) * (1 + spreads.ENTRY_SLIP) * 100
            vals = [spreads.spread_debit(c[j], k1, k2, iv[j], call, slope, i1 - j) * 100 for j in range(i0, i1)]
            vals.append(spreads.spread_payoff(c[i1], k1, k2, call) * (1 - spreads.EXIT_SLIP) * 100)
            bull, bear, flags = _debate(feats[t].loc[r.entry])
            out.append({"sid": sid, "t": t, "s": names[sid], "side": s.side, "k1": round(float(k1), 2), "k2": round(float(k2), 2),
                        "entry": r.entry, "expiry": r.expiry, "debit": round(float(debit), 2),
                        "vals": [round(float(v), 2) for v in vals], "pnl": round(float(vals[-1] - debit), 2),
                        "bull": bull, "bear": bear, "flags": flags})
    return sorted(out, key=lambda x: (x["entry"], x["t"], x["sid"]))


def simulate(cands: list[dict], cal: pd.DatetimeIndex, book: dict, rules: str, rank: dict | None = None) -> dict:
    pos = {d: i for i, d in enumerate(cal)}
    by_entry: dict[int, list] = {}
    for c in cands:
        if c["entry"] in pos and c["expiry"] in pos and len(c["vals"]) == pos[c["expiry"]] - pos[c["entry"]] + 1:
            by_entry.setdefault(pos[c["entry"]], []).append(c | {"e": pos[c["entry"]], "x": pos[c["expiry"]]})
    cash, ctrl, killed = START, START, None
    taken, ctrl_open, events, equity, control = [], [], {}, [], []
    skipped = {"avoid": 0, "risk": 0, "kill": 0, "duplicate": 0, "exposure": 0}

    def value(book_, i):
        return sum(x["vals"][i - x["e"]] for x in book_ if x["e"] <= i < x["x"])
    for i in range(len(cal)):
        ev = events.setdefault(i, [])
        for tr in [x for x in taken if x["x"] == i]:
            cash += tr["vals"][-1]
            ev.append({"a": "Paper book", "t": tr["t"], "tone": "good" if tr["pnl"] > 0 else "bad",
                       "text": f"Settled {tr['s']} {tr['k1']:g}/{tr['k2']:g}: {'profit' if tr['pnl'] > 0 else 'loss'} of ${abs(tr['pnl']):,.0f}."})
        ctrl += sum(x["vals"][-1] for x in ctrl_open if x["x"] == i)
        eq = cash + value(taken, i)
        if killed is None and eq < START * KILL_SWITCH:
            killed = i
            ev.append({"a": "Risk", "t": "ALL", "tone": "bad",
                       "text": f"Kill switch tripped: balance below {KILL_SWITCH:.0%} of the start. No new trades."})
        today = sorted(by_entry.get(i, []), key=lambda c: -(rank or {}).get(c["sid"], 0))
        for c in today:
            if c["sid"] == CONTROL:
                ctrl -= c["debit"]
                ctrl_open.append(c)
                continue
            open_now = [x for x in taken if x["e"] <= i < x["x"]]
            if book[c["sid"]]["verdict"] == ledger.AVOID:
                skipped["avoid"] += 1
                ev.append({"a": "Gate", "t": c["t"], "tone": "bad", "text": f"Refused {c['s']}: on the avoid list."})
            elif killed is not None:
                skipped["kill"] += 1
            elif c["debit"] > MAX_TRADE_COST:
                skipped["risk"] += 1
                ev.append({"a": "Risk", "t": c["t"], "tone": "info",
                           "text": f"Skipped {c['s']}: cost ${c['debit']:,.0f} is over the ${MAX_TRADE_COST:,.0f} cap."})
            elif rules == "v2" and any(x["t"] == c["t"] for x in open_now):
                skipped["duplicate"] += 1
            elif rules == "v2" and sum(x["debit"] for x in open_now) + c["debit"] > MAX_AT_RISK * eq:
                skipped["exposure"] += 1
                ev.append({"a": "Risk", "t": c["t"], "tone": "info", "text": f"Skipped {c['s']}: premium at risk is at its limit."})
            else:
                cash -= c["debit"]
                taken.append(c)
                ev.append({"a": "Debate", "t": c["t"], "tone": "info", "text": f"Bull case: {c['bull']}. Bear case: {c['bear']}."})
                ev.append({"a": "Paper book", "t": c["t"], "tone": "info",
                           "text": f"Opened {c['s']}: {c['side'].lower()} {c['k1']:g}/{c['k2']:g} for ${c['debit']:,.0f}."})
        equity.append(round(cash + value(taken, i), 2))
        control.append(round(ctrl + value(ctrl_open, i), 2))
    keep = ("t", "s", "side", "k1", "k2", "e", "x", "debit", "vals", "pnl")
    return {"equity": equity, "control": control, "trades": [{k: t[k] for k in keep} for t in taken],
            "events": {str(k): v for k, v in events.items() if v}, "killed": killed, "skipped": skipped,
            "wins": sum(t["pnl"] > 0 for t in taken), "n": len(taken)}


def _lessons(cands: list[dict], book: dict) -> dict:
    live = [c for c in cands if c["sid"] != CONTROL and book[c["sid"]]["verdict"] != ledger.AVOID]
    out = {"all": _stat(live)}
    for k in FACTORS:
        out[k] = _stat([c for c in live if k in c["flags"]])
    return out


def _stat(cs: list[dict]) -> dict:
    n = len(cs)
    return {"n": n, "hit": sum(c["pnl"] > 0 for c in cs) / n if n else None,
            "avg": sum(c["pnl"] / c["debit"] for c in cs) / n if n else None}


def ladder(cands: list[dict], book: dict, stake: float, start: float = 100.0, goal: float = 2000.0, bust: float = 25.0) -> dict:
    """The $100-to-$2,000 plan: one trade at a time, `stake` share of the balance each time, started on
    every possible date. Assumes a spread of any size can be bought, which favours the plan."""
    seq = [c for c in cands if c["sid"] != CONTROL and book[c["sid"]]["verdict"] != ledger.AVOID]
    res = {"reached": 0, "bust": 0, "unfinished": 0}
    for s0 in range(0, len(seq), 7):
        bal, free, out = start, seq[s0]["entry"], "unfinished"
        for c in seq[s0:]:
            if c["entry"] < free:
                continue
            bal += bal * stake * c["pnl"] / c["debit"]
            free = c["expiry"]
            if bal >= goal or bal < bust:
                out = "reached" if bal >= goal else "bust"
                break
        res[out] += 1
    return res | {"runs": sum(res.values()), "stake": stake}


def build(px: dict, vol_index: dict | None, trials: pd.DataFrame, kept: dict, book: dict, first_year: int = 2017) -> dict:
    cands = candidates(px, vol_index, trials, kept, f"{first_year}-01-01")
    idx = px["SPY"].index
    era_of = {e: int(e[:4]) for e in trials.era.unique()}

    def rank(year):   # prefer rules with the better record in eras that ended before this window
        old = trials[trials.era.map(era_of) + 4 < year]
        return old.groupby("strategy").ret.mean().to_dict()
    cal = idx[idx >= idx[-1] - pd.Timedelta(days=365)]
    recent = [c for c in cands if c["entry"] >= cal[0]]
    v1, v2 = simulate(recent, cal, book, "v1"), simulate(recent, cal, book, "v2", rank(cal[0].year))
    years = []
    for y in range(first_year, idx[-1].year):
        yc = idx[(idx >= f"{y}-01-01") & (idx <= f"{y}-12-31")]
        ys = [c for c in cands if yc[0] <= c["entry"] and c["expiry"] <= yc[-1]]
        a, b = simulate(ys, yc, book, "v1"), simulate(ys, yc, book, "v2", rank(y))
        years.append({"year": y, "v1": a["equity"][-1], "v2": b["equity"][-1], "control": a["control"][-1],
                      "v1_low": min(a["equity"]), "v2_low": min(b["equity"]), "v1_n": a["n"], "v2_n": b["n"]})
    earlier = [c for c in cands if c["entry"] < cal[0]]
    return {"start": START, "days": [f"{d:%Y-%m-%d}" for d in cal], "v1": {k: v1[k] for k in ("equity", "killed", "n", "wins", "skipped")},
            **v2, "px": {t: [round(float(v), 2) for v in px[t].Close.reindex(cal).ffill().values] for t in spreads.FOCUS},
            "max_cost": MAX_TRADE_COST, "kill_level": KILL_SWITCH, "max_at_risk": MAX_AT_RISK, "years": years,
            "lessons": {"labels": FACTORS, "recent": _lessons(recent, book), "earlier": _lessons(earlier, book),
                        "earlier_span": f"{first_year} to {cal[0]:%b %Y}"},
            "ladder": [ladder(cands, book, 1.0), ladder(cands, book, 0.5)]}
