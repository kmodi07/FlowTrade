"""Self-revising SPY day-trade bot.

The bot trades the same-day spread (daytrade.py) one quarter at a time ("a run").
After every losing run it fact-checks its own trades using only the days it has
already lived through, tries each single change to its rule book (a different
direction rule, one more "skip the day when ..." filter, or dropping a filter),
and adopts the change that would have done best on that past. The next run then
tests the new rule book on days it has never seen. Nothing is tuned on the future.

A copy of the first rule book that never changes runs alongside, so the page can
show whether revising actually helped. Prices are modelled. No orders are placed.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import daytrade

START = 100_000.0
RISK = 0.02              # share of the balance paid for spreads on any one day
WARMUP_DAYS = 500
MIN_PAST_TRADES = 200
MAX_FILTERS = 3          # keep the rule book short: at most three "skip the day when" filters
MIN_GAIN = 0.003         # a change must have beaten the current rules by this much per trade on the past

FLAGS = {"up": ("SPY above its 20-day average", "SPY below its 20-day average"),
         "calm": ("volatility below its 20-day average", "volatility above its 20-day average"),
         "gap_up": ("SPY opens higher than yesterday's close", "SPY opens lower than yesterday's close"),
         "big_gap": ("the opening gap is more than 0.5%", "the opening gap is under 0.5%"),
         "prev_down": ("yesterday closed down", "yesterday closed up"),
         "vix_high": ("VIX is above 25", "VIX is 25 or below"),
         "vix_low": ("VIX is below 14", "VIX is 14 or above"),
         "monday": ("it is Monday", "it is not Monday"),
         "friday": ("it is Friday", "it is not Friday"),
         # from trading books: Connors (two-day RSI, 200-day filter, three down days), Crabel (narrow-range day),
         # and the turn-of-the-month effect
         "rsi2_low": ("the two-day RSI is below 10", "the two-day RSI is 10 or above"),
         "above200": ("SPY is above its 200-day average", "SPY is below its 200-day average"),
         "three_down": ("SPY has closed down three days running", "SPY has not closed down three days running"),
         "nr7": ("yesterday had the narrowest range of the past seven days", "yesterday was not a narrow-range day"),
         "turn_month": ("it is the last or one of the first three trading days of the month", "it is mid-month"),
         # news and economics, each known before the open
         "news_high": ("newspaper coverage of policy uncertainty is above its 20-day average", "newspaper coverage of policy uncertainty is below its 20-day average"),
         "news_spike": ("uncertainty in the news jumped yesterday to more than twice its 60-day average", "there was no jump in news uncertainty yesterday"),
         "vix_jump": ("the fear index jumped more than 10% yesterday", "the fear index did not jump yesterday"),
         "curve_inverted": ("short-term interest rates are above long-term rates", "long-term interest rates are above short-term rates"),
         "rates_jump": ("the 10-year yield rose more than 0.25 points in a month", "the 10-year yield has not jumped"),
         "oil_shock": ("oil moved more than 8% in a week", "oil is steady"),
         "dollar_up": ("the dollar is above its 20-day average", "the dollar is below its 20-day average"),
         "fed_moved": ("the Fed changed its interest rate in the past five trading days", "the Fed has not just changed rates"),
         "jobs_day": ("it is the first Friday of the month, when the jobs report comes out", "it is not jobs-report day"),
         "expiry_day": ("it is the third Friday of the month, when monthly options expire", "it is not monthly options expiry")}
MODES = {"bull": "Bull call every trading day", "bear": "Bear put every trading day",
         "trend": "Bull call above the 20-day average, bear put below it",
         "gap": "Trade in the direction of the opening gap", "fade": "Trade against the opening gap"}


WORLD: dict = {}         # filled by the caller from sources.world(); without it the news flags are all False


def _prior(s: pd.Series, index) -> pd.Series:
    """A series as it stood at the previous trading day's close."""
    return s.reindex(index, method="ffill").shift(1)


def table(spy: pd.DataFrame, vix: pd.Series, mult: float) -> pd.DataFrame:
    """One row per day: what was known at the open, and what each side's spread sold for at the close."""
    t = daytrade.trades(spy, vix, mult)
    d = t[t.bull].set_index("day")[["up", "calm", "cushion", "sold"]].rename(columns={"sold": "sold_bull"})
    d["sold_bear"] = t[~t.bull].set_index("day").sold
    pc, v = spy.Close.shift(1), vix.reindex(spy.index).shift(1)
    d["gap_up"] = (spy.Open > pc).reindex(d.index)
    d["big_gap"] = ((spy.Open / pc - 1).abs() > 0.005).reindex(d.index)
    d["prev_down"] = (pc < spy.Close.shift(2)).reindex(d.index)
    d["vix_high"], d["vix_low"] = (v > 25).reindex(d.index), (v < 14).reindex(d.index)
    d["monday"], d["friday"] = d.index.dayofweek == 0, d.index.dayofweek == 4
    c, ch = spy.Close, spy.Close.diff()
    up2, dn2 = ch.clip(lower=0).rolling(2).mean(), (-ch.clip(upper=0)).rolling(2).mean()
    d["rsi2_low"] = ((100 * up2 / (up2 + dn2)).shift(1) < 10).reindex(d.index)
    d["above200"] = (pc > c.rolling(200).mean().shift(1)).reindex(d.index)
    d["three_down"] = ((ch < 0).rolling(3).sum().shift(1) == 3).reindex(d.index)
    rng = (spy.High - spy.Low)
    d["nr7"] = (rng.shift(1) <= rng.rolling(7).min().shift(1)).reindex(d.index)
    m = pd.Series(spy.index.to_period("M"), index=spy.index)
    nth, last = m.groupby(m).cumcount(), m != m.shift(-1)
    d["turn_month"] = ((nth < 3) | last).reindex(d.index)
    ix, w = spy.index, WORLD
    none = pd.Series(False, index=ix)
    n = w.get("news")
    d["news_high"] = ((_prior(n, ix) > _prior(n.rolling(20).mean(), ix)) if n is not None else none).reindex(d.index)
    d["news_spike"] = ((_prior(n, ix) > 2 * _prior(n.rolling(60).mean(), ix)) if n is not None else none).reindex(d.index)
    vv = vix.reindex(ix)
    d["vix_jump"] = (vv.shift(1) > 1.10 * vv.shift(2)).reindex(d.index)
    d["curve_inverted"] = ((_prior(w["curve"], ix) < 0) if "curve" in w else none).reindex(d.index)
    d["rates_jump"] = ((_prior(w["y10"] - w["y10"].shift(21), ix) > 0.25) if "y10" in w else none).reindex(d.index)
    d["oil_shock"] = ((_prior(w["oil"].where(w["oil"] > 0).pct_change(5, fill_method=None).abs(), ix) > 0.08) if "oil" in w else none).reindex(d.index)
    d["dollar_up"] = ((_prior(w["dollar"], ix) > _prior(w["dollar"].rolling(20).mean(), ix)) if "dollar" in w else none).reindex(d.index)
    d["fed_moved"] = ((_prior((w["fed"].diff() != 0).rolling(5).max(), ix) > 0) if "fed" in w else none).reindex(d.index).fillna(False)
    d["jobs_day"] = (d.index.dayofweek == 4) & (d.index.day <= 7)
    d["expiry_day"] = (d.index.dayofweek == 4) & (d.index.day >= 15) & (d.index.day <= 21)
    for f in FLAGS:
        d[f] = d[f].fillna(False).astype(bool)
    d["close"] = spy.Close.reindex(d.index)
    d["week"] = d.index.to_period("W").astype(str)
    d["quarter"] = d.index.to_period("Q").astype(str)
    return d


def picks(d: pd.DataFrame, mode: str, vetoes: frozenset) -> pd.DataFrame:
    """Days traded under a rule book, with the side taken and the sale price. At most three a week."""
    bull = {"bull": pd.Series(True, index=d.index), "bear": pd.Series(False, index=d.index), "trend": d.up,
            "gap": d.gap_up, "fade": ~d.gap_up}[mode]
    ok = pd.Series(True, index=d.index)
    for flag, val in vetoes:
        ok &= d[flag] != val
    x = pd.DataFrame({"bull": bull, "sold": np.where(bull, d.sold_bull, d.sold_bear), "week": d.week})[ok]
    return x[x.groupby("week").cumcount() < daytrade.MAX_PER_WEEK]


def _avg(x: pd.DataFrame) -> float:
    return float((x.sold / daytrade.PAY - 1).mean()) if len(x) >= MIN_PAST_TRADES else -9.0


def describe(mode: str, vetoes: frozenset) -> list[str]:
    return [MODES[mode]] + [f"Skip the day when {FLAGS[f][0 if v else 1]}" for f, v in sorted(vetoes)]


def revise(past: pd.DataFrame, mode: str, vetoes: frozenset):
    """Best single change judged on past days only. Returns (mode, vetoes, reason) or None."""
    now = _avg(picks(past, mode, vetoes))
    options = [(m, vetoes, f"switch direction rule to: {MODES[m].lower()}") for m in MODES if m != mode]
    options += [(mode, vetoes | {(f, v)}, f"skip the day when {FLAGS[f][0 if v else 1]}")
                for f in FLAGS for v in (True, False)
                if len(vetoes) < MAX_FILTERS and (f, v) not in vetoes and (f, not v) not in vetoes]
    options += [(mode, (vetoes - {x}) | {(f, v)}, f"replace the filter on whether {FLAGS[x[0]][0]} with: skip the day when {FLAGS[f][0 if v else 1]}")
                for x in vetoes for f in FLAGS for v in (True, False) if f != x[0] and (f, v) not in vetoes and (f, not v) not in vetoes]
    options += [(mode, vetoes - {x}, f"stop skipping days when {FLAGS[x[0]][0 if x[1] else 1]}") for x in vetoes]
    best = max(options, key=lambda o: _avg(picks(past, o[0], o[1])))
    score = _avg(picks(past, best[0], best[1]))
    if score < now + MIN_GAIN:
        return None
    return best[0], best[1], (f"{best[2][0].upper()}{best[2][1:]}. On the {len(past):,} days lived so far this would have averaged "
                              f"{score:+.1%} per trade against {now:+.1%} for the current rules.")


REVIEW = ["news_high", "news_spike", "vix_jump", "fed_moved", "rates_jump", "curve_inverted", "oil_shock", "dollar_up",
          "jobs_day", "expiry_day", "up", "calm"]      # what the agents check before each trade, shown on the page


def run(spy: pd.DataFrame, vix: pd.Series, mult: float, adapt: bool = True) -> dict:
    d = table(spy, vix, mult)
    mask = (d[REVIEW].values * (1 << np.arange(len(REVIEW)))).sum(axis=1)
    mode, vetoes, gen = "bull", frozenset(), 1
    bal, eq, trades, runs = START, [], [], []
    gens = [{"gen": 1, "day": 0, "rules": describe(mode, vetoes), "reason": "Starting point: the strategy as described, no filters."}]
    pos = {day: i for i, day in enumerate(d.index)}
    for q, dq in d.groupby("quarter", sort=True):
        x = picks(dq, mode, vetoes)
        start_bal, sold = bal, dict(zip(x.index, zip(x.bull, x.sold)))
        for day in dq.index:
            if day in sold and pos[day] >= WARMUP_DAYS:
                b, s = sold[day]
                n = max(1, int(bal * RISK // (daytrade.PAY * 100)))
                pnl = n * 100 * (s - daytrade.PAY)
                bal += pnl
                trades.append([pos[day], int(b), round(float(s), 2), n, round(pnl, 2), gen, int(mask[pos[day]])])
            eq.append(round(bal, 2))
        if pos[dq.index[-1]] < WARMUP_DAYS:
            continue
        lost = bal < start_bal
        runs.append({"q": q, "from": pos[dq.index[0]], "to": pos[dq.index[-1]], "pnl": round(bal - start_bal, 2), "gen": gen})
        if lost and adapt:
            new = revise(d.loc[:dq.index[-1]], mode, vetoes)
            if new:
                mode, vetoes, reason = new
                gen += 1
                gens.append({"gen": gen, "day": pos[dq.index[-1]], "rules": describe(mode, vetoes),
                             "reason": f"Run {q} lost ${start_bal - bal:,.0f}. Fact-check of every past day: {reason}"})
    for g in gens:      # how each rule book did on the days after it was adopted (never-seen days)
        mine = [t for t in trades if t[5] == g["gen"]]
        g["n"], g["wins"], g["pnl"] = len(mine), sum(t[4] > 0 for t in mine), round(sum(t[4] for t in mine), 2)
        g["avg"] = float(np.mean([t[2] / daytrade.PAY - 1 for t in mine])) if mine else None
    return {"days": [f"{x:%Y-%m-%d}" for x in d.index], "close": [round(float(v), 2) for v in d.close], "equity": eq,
            "trades": trades, "runs": runs, "gens": gens, "final": eq[-1],
            "current": {"mode": mode, "vetoes": sorted([f, bool(v)] for f, v in vetoes)},
            "runs_won": sum(r["pnl"] > 0 for r in runs), "runs_lost": sum(r["pnl"] < 0 for r in runs)}


def indicators(spy: pd.DataFrame, vix: pd.Series, mult: float) -> list[dict]:
    """How the plain bull-call trade did on days each indicator was true or false, in each half of history.
    An indicator earns its place only if the same side is better in both halves."""
    d = table(spy, vix, mult).iloc[WARMUP_DAYS:]
    ret, half, out = d.sold_bull / daytrade.PAY - 1, len(d) // 2, []
    for f, (yes, no) in FLAGS.items():
        a = [float(ret.iloc[sl][d[f].iloc[sl] == v].mean()) for sl in (slice(0, half), slice(half, None)) for v in (True, False)]
        gap1, gap2 = a[0] - a[1], a[2] - a[3]
        out.append({"flag": f, "yes": yes, "no": no, "h1_yes": a[0], "h1_no": a[1], "h2_yes": a[2], "h2_no": a[3],
                    "days_yes": int(d[f].sum()), "stable": bool(gap1 * gap2 > 0), "edge": float(min(abs(gap1), abs(gap2)) if gap1 * gap2 > 0 else 0)})
    return sorted(out, key=lambda r: -r["edge"])


def build(spy: pd.DataFrame, vix: pd.Series, base: str = "slightly dear") -> dict:
    out = run(spy, vix, daytrade.PRICING[base])
    fixed = run(spy, vix, daytrade.PRICING[base], adapt=False)
    out |= {"fixed": fixed["equity"], "fixed_final": fixed["final"], "start": START, "risk": RISK, "case": base,
            "review": [[FLAGS[f][0], FLAGS[f][1]] for f in REVIEW],
            "indicators": indicators(spy, vix, daytrade.PRICING[base]), "max_filters": MAX_FILTERS,
            "pay": daytrade.PAY, "sell_cap": daytrade.SELL_CAP, "warmup": WARMUP_DAYS,
            "cases": {k: {"adaptive": run(spy, vix, m)["final"] if k != base else out["final"],
                          "fixed": run(spy, vix, m, adapt=False)["final"] if k != base else fixed["final"]}
                      for k, m in daytrade.PRICING.items()}}
    return out


if __name__ == "__main__":
    from . import sources
    WORLD.update(sources.world())
    r = build(sources.prices("SPY"), sources.prices("%5EVIX").Close)
    print(len(r["days"]), len(r["trades"]), "final", r["final"], "fixed", r["fixed_final"], r["runs_won"], r["runs_lost"], r["cases"])
    for g in r["gens"]:
        print(g["gen"], r["days"][g["day"]], g["rules"], "|", g["reason"][:230], "| after:", g["n"], g["wins"], g["avg"], g["pnl"])
