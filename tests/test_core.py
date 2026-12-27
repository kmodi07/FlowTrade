import numpy as np
import pandas as pd
import pytest

from flowtrade import engine, gate, ledger
from flowtrade.strategies import REGISTRY


def fake_prices(n=900, seed=0):
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.006, n))
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Open": open_, "High": hi, "Low": lo, "Close": close, "Volume": 1e6}, index=idx)


@pytest.mark.parametrize("s", REGISTRY, ids=lambda s: s.id)
def test_accounting_reconciles(s):
    """The fast return formula must match an explicit cash-and-shares account."""
    df = fake_prices()
    sig = s.fn(df, **s.grid[0])
    fast = 10_000 * (1 + engine.strategy_returns(df, sig, 5.0)).cumprod()
    slow, _ = engine.simulate_account(df, sig, 5.0)
    assert np.allclose(fast.values, slow.values, rtol=1e-9)


@pytest.mark.parametrize("s", REGISTRY, ids=lambda s: s.id)
def test_no_lookahead(s):
    """Deleting the future must not change any past signal."""
    df = fake_prices()
    for p in s.grid:
        full = s.fn(df, **p)
        cut = s.fn(df.iloc[:600], **p)
        assert np.array_equal(full.iloc[:600].values, cut.values)
        assert set(np.unique(full.values)) <= {0.0, 1.0}


def test_deterministic():
    df = fake_prices()
    s = REGISTRY[0]
    a = engine.strategy_returns(df, s.fn(df, **s.grid[0]), 5.0)
    b = engine.strategy_returns(df, s.fn(df, **s.grid[0]), 5.0)
    assert a.equals(b)


def test_costs_reduce_returns():
    df = fake_prices()
    s = REGISTRY[0]
    sig = s.fn(df, **s.grid[0])
    free = (1 + engine.strategy_returns(df, sig, 0)).prod()
    paid = (1 + engine.strategy_returns(df, sig, 25)).prod()
    assert paid < free


def _trials(win_by_era, n=30):
    rows = []
    for era, rate in win_by_era.items():
        for i in range(n):
            rows.append({"era": era, "win": i < rate * n, "ret": 0.1})
    return pd.DataFrame(rows)


def test_verdicts():
    good = ledger.verdict(_trials({e: 0.8 for e in "abcdef"}), 12)
    bad = ledger.verdict(_trials({e: 0.2 for e in "abcdef"}), 12)
    coin = ledger.verdict(_trials({e: 0.5 for e in "abcdef"}), 12)
    lucky = ledger.verdict(_trials({"a": 1.0, "b": 1.0, "c": 0.3, "d": 0.3, "e": 0.9, "f": 0.3}), 12)
    thin = ledger.verdict(_trials({"a": 1.0, "b": 1.0}), 12)
    assert good["verdict"] == ledger.PROVEN
    assert bad["verdict"] == ledger.AVOID
    assert coin["verdict"] == ledger.UNPROVEN
    assert lucky["verdict"] == ledger.UNPROVEN  # strong overall, but not era after era
    assert thin["verdict"] == ledger.UNPROVEN


def test_gate_blocks_everything_but_proven(tmp_path):
    book = {"good": {"verdict": "PROVEN", "reasons": []}, "bad": {"verdict": "AVOID", "reasons": ["x"]},
            "meh": {"verdict": "UNPROVEN", "reasons": []}}
    b = gate.PaperBroker(cash=1000, book=book, log_path=tmp_path / "log.jsonl")
    assert b.order("AAPL", "buy", 1, 100, "good").allowed
    assert not b.order("AAPL", "buy", 1, 100, "bad").allowed
    assert not b.order("AAPL", "buy", 1, 100, "meh").allowed
    assert not b.order("AAPL", "buy", 1, 100, None).allowed
    assert not b.order("AAPL", "buy", 1, 100, "never_tested").allowed
    assert not b.order("AAPL", "buy", 100, 100, "good").allowed      # no cash
    assert not b.order("AAPL", "sell", 5, 100, "good").allowed       # no shorting
    assert b.order("AAPL", "sell", 1, 110, "bad").allowed            # exits always allowed
    assert b.cash == pytest.approx(1010) and b.positions["AAPL"] == 0
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 8
