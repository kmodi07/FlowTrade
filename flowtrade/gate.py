"""Trade gate. Every paper order must name the strategy that produced it, and
the order is refused unless the ledger marks that strategy PROVEN."""
from __future__ import annotations

import datetime as dt
import json
import pathlib
from dataclasses import asdict, dataclass

from . import PAPER_ONLY, ledger

LOG_PATH = ledger.LEDGER_PATH.with_name("gate_log.jsonl")


@dataclass(frozen=True)
class Decision:
    allowed: bool
    strategy: str
    verdict: str
    reason: str


def check(strategy_id: str | None, book: dict | None = None) -> Decision:
    book = book if book is not None else ledger.load()["strategies"]
    if not strategy_id:
        return Decision(False, "", "NONE", "Order names no strategy. Discretionary trades are not allowed.")
    entry = book.get(strategy_id)
    if entry is None:
        return Decision(False, strategy_id, "UNKNOWN", "Strategy has never been evaluated.")
    v = entry["verdict"]
    why = " ".join(entry.get("reasons", []))
    if v == ledger.PROVEN:
        return Decision(True, strategy_id, v, why)
    label = "On the avoid list." if v == ledger.AVOID else "Not yet proven."
    return Decision(False, strategy_id, v, f"{label} {why}".strip())


class PaperBroker:
    """Simulated account. There is no live order path in this project."""

    def __init__(self, cash: float = 10_000.0, book: dict | None = None,
                 log_path: pathlib.Path | None = LOG_PATH):
        assert PAPER_ONLY, "FlowTrade is paper-only."
        self.cash, self.positions, self.book, self.log_path = cash, {}, book, log_path

    def _log(self, rec: dict) -> None:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def order(self, ticker: str, side: str, qty: float, price: float, strategy_id: str | None,
              when: str | None = None) -> Decision:
        d = check(strategy_id, self.book)
        if side == "sell":  # closing a position is always permitted
            d = Decision(True, d.strategy, d.verdict, "Exit orders are always allowed.")
        if d.allowed:
            cost = qty * price
            held = self.positions.get(ticker, 0.0)
            if side == "buy" and cost > self.cash + 1e-9:
                d = Decision(False, d.strategy, d.verdict, "Insufficient paper cash.")
            elif side == "sell" and qty > held + 1e-9:
                d = Decision(False, d.strategy, d.verdict, "Cannot sell more than is held; no shorting.")
            else:
                sign = 1 if side == "buy" else -1
                self.cash -= sign * cost
                self.positions[ticker] = held + sign * qty
        self._log({"time": when or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   "ticker": ticker, "side": side, "qty": qty, "price": price, **asdict(d)})
        return d
