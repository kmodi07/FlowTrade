"""Pre-trade checklist. Every proposed paper trade must pass every check here before
it is opened; one failed check means no trade. Each decision is written to
ledger/preflight_log.jsonl with the result of every check, so it can be audited later.

The checklist cannot make a trade win. It makes sure a trade is only entered on fresh,
valid data, by a rule that is allowed, at a cost inside the limits, with the price
confirmed by a second, independent calculation.
"""
from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from . import PAPER_ONLY, data, daytrade, evolve, ledger, spreads

LOG = ledger.LEDGER_PATH.with_name("preflight_log.jsonl")
MAX_STALE_DAYS = 2           # business days between the last price and now
MAX_COST_SHARE = 0.03        # one trade may cost at most this share of the account
MAX_AT_RISK = 0.15           # all open premium, as a share of the account
MAX_LOSS_STREAK = 3          # stop opening trades after this many losses in a row
PRICE_TOLERANCE = 0.01       # the two price calculations must agree to within one cent a share


def _c(name: str, ok: bool | None, detail: str) -> dict:
    """ok=None means the check can only be made at the open; it does not pass the trade by itself."""
    return {"check": name, "ok": ok, "detail": detail}


def _common(df: pd.DataFrame, today: dt.date) -> list[dict]:
    last = df.index[-1].date()
    stale = int(np.busday_count(last, today))
    q = data.validate(df.iloc[-260:])
    bad = q["bad_price_rows"] + q["bad_range_rows"]
    return [_c("Paper trading only", PAPER_ONLY, "No order can be sent to a broker." if PAPER_ONLY else "Paper-only switch is off."),
            _c("Prices are fresh", stale <= MAX_STALE_DAYS, f"Last price is from {last}, {stale} business day(s) ago."),
            _c("Price data passes validation", bad == 0 and q["moves_over_50pct"] == 0,
               f"{bad} bad rows and {q['moves_over_50pct']} moves over 50% in the last 260 days.")]


def _streak(pnls: list[float]) -> int:
    n = 0
    for p in reversed(pnls):
        if p >= 0:
            break
        n += 1
    return n


def monthly(idea: dict, df: pd.DataFrame, book: list[dict], account: float, today: dt.date | None = None) -> dict:
    """Checklist for one monthly spread idea from the agents."""
    today = today or dt.date.today()
    s = spreads.BY_ID.get(idea["strategy_id"])
    checks = _common(df, today)
    checks.append(_c("Rule is not on the avoid list", idea["verdict"] != ledger.AVOID, f"Ledger verdict: {idea['verdict'].lower()}."))
    checks.append(_c("Cost is within the limit", idea["debit"] <= MAX_COST_SHARE * account,
                     f"${idea['debit']:,.0f} against a limit of ${MAX_COST_SHARE * account:,.0f}."))
    open_cost = sum(t["debit"] for t in book if t["status"] == "open")
    checks.append(_c("Total premium at risk is within the limit", open_cost + idea["debit"] <= MAX_AT_RISK * account,
                     f"${open_cost + idea['debit']:,.0f} against a limit of ${MAX_AT_RISK * account:,.0f}."))
    streak = _streak([t["pnl"] for t in book if t["status"] == "settled"])
    checks.append(_c("Not after a run of losses", streak < MAX_LOSS_STREAK, f"{streak} losing trade(s) in a row; the limit is {MAX_LOSS_STREAK}."))
    checks.append(_c("No results announcement before expiry", not idea.get("earnings_risk"), "Checked against company filings."))
    if s is None:
        checks.append(_c("Price confirmed by a second calculation", False, "Unknown rule."))
    else:
        # second calculation: the same spread priced from puts through put-call parity
        call, t = s.side == "Bull call", s.dte / 252
        slope = spreads.SKEW["index" if idea["ticker"] in spreads.INDEX_FUNDS else "stock"]
        k1, k2, s0 = idea["long"], idea["short"], idea["spot"]
        other = [spreads.bs_price(s0, k, t, spreads.strike_vol(idea["iv"], s0, k, slope), not call) for k in (k1, k2)]
        parity = (other[0] - other[1]) + (k2 - k1) * math.exp(-spreads.RATE * t) * (1 if call else -1)
        first = idea["debit"] / 100 / (1 + spreads.ENTRY_SLIP)
        checks.append(_c("Price confirmed by a second calculation", abs(parity - first) <= PRICE_TOLERANCE,
                         f"${first:.3f} a share by the pricing model, ${parity:.3f} by put-call parity."))
    return _result(f"{idea['opened']}-{idea['ticker']}-{idea['strategy_id']}", f"{idea['strategy']} on {idea['ticker']}", checks)


def day_plan(spy: pd.DataFrame, vix: pd.Series, bot: dict, mult: float, today: dt.date | None = None) -> dict:
    """What the day-trade bot intends to do at the next open, with its checklist."""
    today = today or dt.date.today()
    nxt = (spy.index[-1] + pd.offsets.BDay(1))
    row = spy.iloc[[-1]].copy()
    row.index = [nxt]
    row[["Open", "High", "Low"]] = float(spy.Close.iloc[-1])       # the open is not known yet: assume no gap
    spy2 = pd.concat([spy, row])
    vix2 = pd.concat([vix, pd.Series([float(vix.iloc[-1])], index=[nxt])])
    d = evolve.table(spy2, vix2, mult).iloc[-1]
    mode, vetoes = bot["current"]["mode"], [tuple(v) for v in bot["current"]["vetoes"]]
    checks = _common(spy, today)
    at_open = {"gap_up", "big_gap"}
    for f, v in vetoes:
        text = f"Rule book filter: skip when {evolve.FLAGS[f][0 if v else 1]}"
        if f in at_open:
            checks.append(_c(text, None, "Can only be checked when the market opens."))
        else:
            on = bool(d[f]) == v
            checks.append(_c(text, not on, "This condition holds now, so the bot stays out." if on else "Condition does not hold."))
    bull = {"bull": True, "bear": False, "trend": bool(d.up)}.get(mode)
    if bull is None:
        checks.append(_c("Direction", None, "Depends on the opening gap; decided at the open."))
        bull = True
    days = bot["days"]
    week = pd.Timestamp(nxt).to_period("W")
    this_week = sum(1 for t in bot["trades"] if pd.Timestamp(days[t[0]]).to_period("W") == week)
    checks.append(_c("Day-trade limit", this_week < daytrade.MAX_PER_WEEK, f"{this_week} of {daytrade.MAX_PER_WEEK} trades used this week."))
    streak = _streak([t[4] for t in bot["trades"]])
    checks.append(_c("Not after a run of losses", streak < MAX_LOSS_STREAK, f"{streak} losing trade(s) in a row; the limit is {MAX_LOSS_STREAK}."))
    n = max(1, int(bot["final"] * evolve.RISK // (daytrade.PAY * 100)))
    cost = n * daytrade.PAY * 100
    checks.append(_c("Cost is within the limit", cost <= MAX_COST_SHARE * bot["final"], f"{n} spreads for ${cost:,.0f} against a limit of ${MAX_COST_SHARE * bot['final']:,.0f}."))
    # strikes, then the same spread valued a second way: by adding up the payoff over every possible close
    t = daytrade.trades(spy2, vix2, mult)
    last = t[(t.day == nxt) & (t.bull == bull)].iloc[0]
    s0, w = float(spy.Close.iloc[-1]), float(spy.Close.iloc[-1]) * daytrade.WIDTH
    k = s0 * (1 - last.cushion) - w if bull else s0 * (1 + last.cushion) - w
    z = np.linspace(-8, 8, 40001)
    st = s0 * np.exp(last.sd * mult * z - (last.sd * mult) ** 2 / 2)
    pay = np.clip(st - k, 0, w) if bull else np.clip(k + w - st, 0, w)
    f = pay * np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    numeric = float(((f[1:] + f[:-1]) / 2 * np.diff(z)).sum()) / w
    target = daytrade.PAY - 0.01
    checks.append(_c("Price confirmed by a second calculation", abs(numeric - target) <= PRICE_TOLERANCE,
                     f"${target:.3f} by the pricing formula, ${numeric:.3f} by adding up the payoff over every possible close."))
    res = _result(f"{nxt:%Y-%m-%d}-SPY-day", f"SPY same-day {'bull call' if bull else 'bear put'}", checks)
    lo, hi = (k, k + w) if bull else (k, k + w)
    return res | {"date": f"{nxt:%Y-%m-%d}", "side": "Bull call" if bull else "Bear put", "spreads": n, "cost": round(cost, 2),
                  "long": round(lo if bull else hi), "short": round(hi if bull else lo), "cushion": float(last.cushion),
                  "spy": round(s0, 2), "rules": bot["gens"][-1]["rules"]}


def _result(key: str, what: str, checks: list[dict]) -> dict:
    failed = [c["check"] for c in checks if c["ok"] is False]
    pending = [c["check"] for c in checks if c["ok"] is None]
    return {"id": key, "what": what, "checks": checks, "passed": not failed,
            "decision": "No trade" if failed else "Enter, once the opening checks pass" if pending else "Enter (paper)", "failed": failed}


def record(results: list[dict], when: str) -> None:
    """Append decisions not already logged."""
    seen = {json.loads(x)["id"] for x in LOG.read_text().splitlines()} if LOG.exists() else set()
    new = [r for r in results if r["id"] not in seen]
    if new:
        with LOG.open("a") as f:
            f.writelines(json.dumps({"time": when, **{k: r[k] for k in ("id", "what", "decision", "failed", "checks")}}) + "\n" for r in new)
