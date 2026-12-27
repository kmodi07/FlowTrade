"""Forward paper-trade book for debit spreads.

Every spread a non-AVOID strategy would open is recorded here as a simulated
trade and settled at expiry from the real closing price. This is how a strategy
earns (or fails to earn) forward evidence. Nothing is sent to a broker.
"""
from __future__ import annotations

import json
import pathlib

import pandas as pd

from . import PAPER_ONLY, ledger, spreads

BOOK = ledger.LEDGER_PATH.with_name("paper_trades.jsonl")
HISTORY = ledger.LEDGER_PATH.with_name("balance_history.jsonl")
START_BALANCE = 100_000.0


def load(path: pathlib.Path = BOOK) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def update(ideas: list[dict], px: dict, path: pathlib.Path | None = BOOK) -> list[dict]:
    """Settle expired trades, then open one trade per new (stock, strategy) idea."""
    assert PAPER_ONLY
    book = [t for t in (load(path) if path else []) if t["ticker"] in px]   # trades in instruments no longer followed are dropped
    for t in book:
        df = px.get(t["ticker"])
        if t["status"] != "open" or df is None:
            continue
        done = df[df.index >= pd.Timestamp(t["expiry"])]
        if done.empty:
            continue
        close = float(done.Close.iloc[0])
        pay = spreads.spread_payoff(close, t["long"], t["short"], t["side"] == "Bull call") * 100 * (1 - spreads.EXIT_SLIP)
        t.update(status="settled", settle_px=close, payoff=round(pay, 2), pnl=round(pay - t["debit"], 2),
                 ret=round(pay / t["debit"] - 1, 4))
    live = {(t["ticker"], t["strategy_id"]) for t in book if t["status"] == "open"}
    for i in ideas:
        if i["verdict"] == ledger.AVOID or (i["ticker"], i["strategy_id"]) in live:
            continue
        book.append({"id": f"{i['opened']}-{i['ticker']}-{i['strategy_id']}", "opened": i["opened"],
                     "ticker": i["ticker"], "strategy_id": i["strategy_id"], "strategy": i["strategy"],
                     "side": i["side"], "spot": round(i["spot"], 2), "long": i["long"], "short": i["short"],
                     "expiry": i["expiry"], "debit": round(i["debit"], 2), "max_profit": round(i["max_profit"], 2),
                     "priced": "modelled", "verdict_at_open": i["verdict"], "earnings_risk": i["earnings_risk"],
                     "status": "open"})
    if path:
        path.write_text("".join(json.dumps(t) + "\n" for t in book))
    return book


def stats(book: list[dict]) -> dict:
    done = [t for t in book if t["status"] == "settled"]
    wins = sum(t["pnl"] > 0 for t in done)
    return {"open": sum(t["status"] == "open" for t in book), "settled": len(done), "wins": wins,
            "pnl": round(sum(t["pnl"] for t in done), 2), "at_risk": round(sum(t["debit"] for t in book if t["status"] == "open"), 2)}


def account(book: list[dict], px: dict, vol_index: dict | None = None, start: float = START_BALANCE) -> dict:
    """Mark the book to market. Open spreads are valued with the pricing model at
    the latest share price (mid, before exit costs); settled ones at their payoff."""
    import numpy as np
    cash, open_value, realised = start, 0.0, 0.0
    for t in book:
        cash -= t["debit"]
        if t["status"] == "settled":
            cash += t["payoff"]
            realised += t["pnl"]
            continue
        df = px[t["ticker"]]
        left = max(int(np.busday_count(df.index[-1].date(), pd.Timestamp(t["expiry"]).date())), 0)
        call = t["side"] == "Bull call"
        slope = spreads.SKEW["index" if t["ticker"] in spreads.INDEX_FUNDS else "stock"]
        iv = float(spreads.implied_vol(t["ticker"], df, vol_index).iloc[-1])
        s = float(df.Close.iloc[-1])
        value = (spreads.spread_debit(s, t["long"], t["short"], iv, call, slope, left) if left
                 else spreads.spread_payoff(s, t["long"], t["short"], call)) * 100
        t["value"], t["unrealised"] = round(value, 2), round(value - t["debit"], 2)
        open_value += value
    equity = cash + open_value
    return {"start": start, "cash": round(cash, 2), "open_value": round(open_value, 2), "equity": round(equity, 2),
            "change": round(equity - start, 2), "change_pct": equity / start - 1, "realised": round(realised, 2),
            "unrealised": round(sum(t.get("unrealised", 0) for t in book if t["status"] == "open"), 2)}


def record(acct: dict, when: str, path: pathlib.Path = HISTORY) -> list[dict]:
    """Append a balance snapshot unless nothing changed since the last one."""
    hist = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    if not hist:
        hist.append({"time": "start", "equity": acct["start"]})
    if hist[-1]["equity"] != acct["equity"] or len(hist) == 1:
        hist.append({"time": when, "equity": acct["equity"]})
        path.write_text("".join(json.dumps(h) + "\n" for h in hist))
    return hist
