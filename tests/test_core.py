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


# ---------- spreads, indicators, agents ----------
import math  # noqa: E402

from flowtrade import indicators, intel, spreads  # noqa: E402


def test_black_scholes_put_call_parity():
    s, k, t, v = 100.0, 105.0, 30 / 365, 0.25
    call, put = spreads.bs_price(s, k, t, v, True), spreads.bs_price(s, k, t, v, False)
    assert call - put == pytest.approx(s - k * math.exp(-spreads.RATE * t), abs=1e-9)


def test_spread_bounds():
    for call, k1, k2 in ((True, 100, 105), (False, 100, 95)):
        debit = spreads.spread_debit(100, k1, k2, 0.3, call)
        assert 0 < debit < 5
        for s_exp in (80, 100, 102.5, 120):
            assert 0 <= spreads.spread_payoff(s_exp, k1, k2, call) <= 5
    assert spreads.spread_payoff(120, 100, 105, True) == 5
    assert spreads.spread_payoff(120, 100, 95, False) == 0


def test_spread_trades_do_not_overlap_or_peek():
    df = fake_prices(1200)
    iv = spreads.implied_vol("X", df)
    entry = pd.Series(True, index=df.index)
    tr = spreads.trades(df, entry, (0.0, 0.05), True, iv, 1.5)
    assert len(tr) > 10 and (tr.ret >= -1).all()
    assert (tr.entry.iloc[1:].values >= tr.expiry.iloc[:-1].values).all()
    cut = spreads.trades(df.iloc[:800], entry.iloc[:800], (0.0, 0.05), True, iv.iloc[:800], 1.5)
    assert tr.iloc[:len(cut)].equals(cut)      # removing the future changes no earlier trade


def test_features_are_causal():
    df = fake_prices()
    full, cut = indicators.features(df), indicators.features(df.iloc[:600])
    assert np.allclose(full.iloc[:600].values, cut.values, equal_nan=True)


def test_spread_entry_rules_are_causal():
    df = fake_prices()
    for s in spreads.SPREADS:
        full = s.entry(df, indicators.features(df)).fillna(False)
        cut = s.entry(df.iloc[:600], indicators.features(df.iloc[:600])).fillna(False)
        assert np.array_equal(full.iloc[:600].values, cut.values), s.id


def test_sentiment_and_expiry():
    assert intel.sentiment("Shares surge after record profit") > 0
    assert intel.sentiment("Stock plunges on fraud probe") < 0
    import datetime as dt
    e = intel.next_expiry(dt.date(2026, 12, 24))
    assert e.weekday() == 4 and 28 <= (e - dt.date(2026, 12, 24)).days <= 34
    assert 84 <= (intel.next_expiry(dt.date(2026, 12, 24), 63) - dt.date(2026, 12, 24)).days <= 90


def test_paper_book_opens_once_and_settles():
    from flowtrade import paper
    idx = pd.bdate_range("2026-12-01", periods=40)
    px = {"X": pd.DataFrame({"Close": np.linspace(100, 120, 40)}, index=idx)}
    idea = {"ticker": "X", "strategy_id": "s", "strategy": "S", "side": "Bull call", "spot": 100.0, "long": 100,
            "short": 105, "expiry": idx[25].strftime("%Y-%m-%d"), "debit": 200.0, "max_profit": 300.0,
            "opened": "2026-12-01", "verdict": "UNPROVEN", "earnings_risk": False}
    early = {"X": px["X"].iloc[:10]}
    book = paper.update([idea, {**idea, "strategy_id": "bad", "verdict": "AVOID"}], early, path=None)
    assert len(book) == 1 and book[0]["status"] == "open"      # avoid-list idea is never opened
    assert paper.stats(book)["at_risk"] == 200.0
    t = dict(book[0])
    # settle by hand against later prices
    import json, tempfile, pathlib
    f = pathlib.Path(tempfile.mkdtemp()) / "b.jsonl"
    f.write_text(json.dumps(t) + "\n")
    book = paper.update([], px, path=f)
    assert book[0]["status"] == "settled" and book[0]["payoff"] == pytest.approx(500 * 0.98)
    assert book[0]["pnl"] == pytest.approx(290.0)


def test_account_balance_adds_up():
    from flowtrade import paper
    idx = pd.bdate_range("2026-11-02", periods=300)
    px = {"X": fake_prices(300).set_axis(idx)}
    s = float(px["X"].Close.iloc[-1])
    exp = (idx[-1] + pd.Timedelta(days=21)).strftime("%Y-%m-%d")
    book = [{"ticker": "X", "side": "Bull call", "long": round(s), "short": round(s) + 5, "expiry": exp,
             "debit": 200.0, "status": "open"},
            {"ticker": "X", "side": "Bull call", "long": 1, "short": 2, "expiry": "2026-12-01", "debit": 300.0,
             "status": "settled", "payoff": 450.0, "pnl": 150.0}]
    a = paper.account(book, px, start=10_000)
    assert a["cash"] == pytest.approx(10_000 - 200 - 300 + 450)
    assert a["equity"] == pytest.approx(a["cash"] + a["open_value"])
    assert 0 <= a["open_value"] <= 500 and a["realised"] == 150.0
    assert a["change"] == pytest.approx(a["realised"] + a["unrealised"])


def test_council_logs_hypotheses_and_survives_a_missing_member(tmp_path, monkeypatch):
    from flowtrade import council
    monkeypatch.setattr(council, "LOG", tmp_path / "c.jsonl")
    book = {"spread_calm": {"name": "Calm", "verdict": "UNPROVEN", "wins": 28, "trials": 37, "median_ret": 0.09}}

    def fake(url, key_env, payload=None):
        if "x.ai" in url:
            raise OSError("no key")
        if url.endswith("/models"):
            return {"data": [{"id": "gpt-a", "created": 1}, {"id": "gpt-b", "created": 2}, {"id": "other", "created": 9}]}
        assert "UNPROVEN" in payload["messages"][1]["content"] and payload["model"] == "gpt-b"
        return {"choices": [{"message": {"content": "try X"}}]}

    log = council.discuss(book, fake)
    assert [(r["member"], r["status"]) for r in log] == [("ChatGPT", "hypothesis"), ("Grok", "unavailable")]
    assert len((tmp_path / "c.jsonl").read_text().splitlines()) == 2


def test_desk_replay_balance_reconciles():
    import json, pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "dashboard" / "live.json"
    if not p.exists() or "desk" not in json.loads(p.read_text()):
        pytest.skip("no desk replay built yet")
    d = json.loads(p.read_text())["desk"]
    assert len(d["equity"]) == len(d["days"]) == len(d["control"])
    assert d["equity"][-1] == pytest.approx(d["start"] + sum(t["pnl"] for t in d["trades"]), abs=0.5)
    assert all(t["debit"] <= d["max_cost"] and len(t["vals"]) == t["x"] - t["e"] + 1 for t in d["trades"])
    if d["killed"] is not None:
        assert all(t["e"] < d["killed"] for t in d["trades"])


def test_same_day_spread_pricing_and_payoff():
    from flowtrade import daytrade as dt
    k = dt.strike_for(740, 1, 0.006, 0.84, True)
    assert dt.spread_value(740, k, 1, 0.006, True) == pytest.approx(0.84, abs=1e-4) and k + 1 < 740
    kb = dt.strike_for(740, 1, 0.006, 0.84, False)
    assert dt.spread_value(740, kb, 1, 0.006, False) == pytest.approx(0.84, abs=1e-4) and kb > 740
    df = fake_prices(600)
    vix = pd.Series(18.0, index=df.index)
    t = dt.trades(df, vix, 1.0)
    assert ((t.sold >= 0) & (t.sold <= dt.SELL_CAP)).all() and (t.ret >= -1).all()
    t2 = dt.trades(df.iloc[:500], vix.iloc[:500], 1.0)       # no look-ahead: earlier days unchanged
    pd.testing.assert_frame_equal(t[t.day <= t2.day.max()].reset_index(drop=True), t2.reset_index(drop=True))


def test_library_signals_do_not_look_ahead():
    from flowtrade import library
    df = fake_prices(700)
    for les in library.LESSONS:
        full, part = les["fn"](df), les["fn"](df.iloc[:600])
        assert (full.iloc[300:600].fillna(False).astype(bool) == part.iloc[300:600].fillna(False).astype(bool)).all(), les["id"]


def test_preflight_blocks_on_any_failed_check():
    import datetime as dtm
    from flowtrade import preflight, spreads
    df = fake_prices(400)
    today = df.index[-1].date()
    s0, iv = float(df.Close.iloc[-1]), 0.2
    k1, k2 = round(s0), round(s0) + 2
    debit = spreads.spread_debit(s0, k1, k2, iv, True, spreads.SKEW["index"], 21) * (1 + spreads.ENTRY_SLIP) * 100
    idea = {"ticker": "SPY", "strategy_id": "spread_trend", "strategy": "Uptrend only", "opened": str(today), "side": "Bull call",
            "spot": s0, "long": k1, "short": k2, "iv": iv, "debit": debit, "verdict": "UNPROVEN", "earnings_risk": False}
    ok = preflight.monthly(idea, df, [], 100_000, today)
    assert ok["passed"] and ok["decision"] == "Enter (paper)", ok["failed"]
    assert not preflight.monthly(idea | {"verdict": "AVOID"}, df, [], 100_000, today)["passed"]
    assert "Prices are fresh" in preflight.monthly(idea, df, [], 100_000, today + dtm.timedelta(days=10))["failed"]
    assert "Cost is within the limit" in preflight.monthly(idea, df, [], 1_000, today)["failed"]
    assert "Price confirmed by a second calculation" in preflight.monthly(idea | {"debit": debit * 1.3}, df, [], 100_000, today)["failed"]
    lost = [{"status": "settled", "pnl": -1.0, "debit": 1}] * 3
    assert "Not after a run of losses" in preflight.monthly(idea, df, lost, 100_000, today)["failed"]
    bad = df.copy(); bad.iloc[-5, bad.columns.get_loc("Close")] = -1
    assert "Price data passes validation" in preflight.monthly(idea, bad, [], 100_000, today)["failed"]
