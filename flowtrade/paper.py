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


def load(path: pathlib.Path = BOOK) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def update(ideas: list[dict], px: dict, path: pathlib.Path | None = BOOK) -> list[dict]:
    """Settle expired trades, then open one trade per new (stock, strategy) idea."""
    assert PAPER_ONLY
    book = load(path) if path else []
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
