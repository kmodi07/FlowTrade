"""Run the debit-spread study and the research agents, then refresh the dashboard.

    python scripts/run_agents.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from flowtrade import daytrade, evolve, library, preflight, scanner, intel, ledger, paper, render, sources, spreads  # noqa: E402

IV_CASES = {"cheap": 0.9, "base": 1.0, "dear": 1.15}


def main():
    px = {}
    for t in spreads.FOCUS:
        px[t] = sources.prices(t)
    vol_index = sources.vol_indices()
    spreads.CONTEXT["y10"] = sources.treasury_10y()
    full = {k: spreads.run(px, m, vol_index) for k, m in IV_CASES.items()}
    runs = {k: v[0] for k, v in full.items()}
    trials, kept = full["base"]
    book = ledger.build(trials, spreads.EXPLORED_VARIANTS)
    for sid, v in book.items():   # extra guard against hindsight stock picks
        idx = trials[(trials.strategy == sid) & trials.ticker.isin(spreads.INDEX_FUNDS)]
        v["index_wins"], v["index_trials"] = int(idx.win.sum()), int(len(idx))
        if v["verdict"] == ledger.PROVEN and idx.win.mean() < 2 / 3:
            v["verdict"] = ledger.UNPROVEN
            v["reasons"] = ["Profitable on the hand-picked stocks but not reliably on the index funds."]

    stored = ledger.load() if ledger.LEDGER_PATH.exists() else {"meta": {}, "strategies": {}}
    stored["strategies"] = {k: v for k, v in stored["strategies"].items() if not k.startswith("spread_")} | book
    stored["meta"]["spreads"] = {
        "tickers": spreads.FOCUS, "data_end": max(f"{d.index[-1]:%Y-%m-%d}" for d in px.values()),
        "pricing": "VIX for SPY and VXN for QQQ; fitted proxy for single stocks; skew applied.",
        "days_to_expiry": spreads.DTE, "entry_slip": spreads.ENTRY_SLIP, "exit_slip": spreads.EXIT_SLIP}
    ledger.save(stored["strategies"], stored["meta"])
    trials.drop(columns="leg").round(6).to_csv(ROOT / "ledger" / "spread_trials.csv", index=False)

    live = intel.run(trials, stored["strategies"], px=None, vol_index=vol_index)
    live.pop("px")
    # pre-trade checklist: an idea is opened only if every check passes
    held = paper.load()
    open_keys = {(t["ticker"], t["strategy_id"]) for t in held if t["status"] == "open"}
    checked = [preflight.monthly(i, px[i["ticker"]], held, paper.START_BALANCE) for i in live["ideas"]
               if (i["ticker"], i["strategy_id"]) not in open_keys]
    passed = {c["id"] for c in checked if c["passed"]}
    for c in checked:
        if not c["passed"] and "Rule is not on the avoid list" not in c["failed"]:
            live["log"].append({"time": live["time"], "agent": "Gate", "ticker": "SPY", "tone": "bad",
                                "text": f"Checklist stopped {c['what']}: {'; '.join(c['failed'])}."})
    book_trades = paper.update([i for i in live["ideas"] if f"{i['opened']}-{i['ticker']}-{i['strategy_id']}" in passed
                                or (i["ticker"], i["strategy_id"]) in open_keys], px)
    acct = paper.account(book_trades, px, vol_index)
    acct["prices_asof"] = max(d.attrs.get("asof", "") for d in px.values())
    acct["history"] = paper.record(acct, live["time"])
    live["paper"] = {"trades": book_trades[::-1][:200], "stats": paper.stats(book_trades), "account": acct}
    stamp = live["log"][-1]["time"]
    today = max(t["opened"] for t in book_trades) if book_trades else ""
    for t in book_trades:
        if t["status"] == "open" and t["opened"] == today:
            live["log"].append({"time": stamp, "agent": "Paper book", "ticker": t["ticker"], "tone": "info",
                                "text": f"Holding paper trade: {t['strategy']}, {t['side'].lower()} {t['long']:g}/{t['short']:g}, "
                                        f"cost ${t['debit']:,.0f}, expires {t['expiry']}."})
        elif t["status"] == "settled":
            live["log"].append({"time": stamp, "agent": "Paper book", "ticker": t["ticker"],
                                "tone": "good" if t["pnl"] > 0 else "bad",
                                "text": f"Settled {t['strategy']}: {'profit' if t['pnl'] > 0 else 'loss'} of ${abs(t['pnl']):,.0f}."})

    # The last twelve months of simulated trades, for review.
    since = max(d.index[-1] for d in px.values()) - pd.Timedelta(days=365)
    recent = pd.concat([v.assign(strategy=k[0], ticker=k[1]) for k, v in kept.items()])
    recent = recent[recent.entry >= since].sort_values("entry", ascending=False)
    names = {s.id: s.name for s in spreads.SPREADS}
    live["replay"] = {
        "since": f"{since:%Y-%m-%d}",
        "by_strategy": [{"id": k, "name": names[k], "verdict": book[k]["verdict"], "n": int(len(g)),
                         "wins": int((g.ret > 0).sum()), "avg": float(g.ret.mean()),
                         "best": float(g.ret.max()), "worst": float(g.ret.min())}
                        for k, g in recent.groupby("strategy")],
        "examples": [],
        "trades": [{"entry": f"{r.entry:%Y-%m-%d}", "expiry": f"{r.expiry:%Y-%m-%d}", "ticker": r.ticker,
                    "strategy": names[r.strategy], "ret": float(r.ret)} for r in recent.head(150).itertuples()]}
    from flowtrade import indicators  # noqa: E402
    feats = {t: indicators.features(d) for t, d in px.items()}
    done = recent[(recent.strategy != "spread_always") & (recent.strategy.map(lambda k: book[k]["verdict"]) != "AVOID")]
    for r in done.drop_duplicates("ticker").head(9).itertuples():
        f, d = feats[r.ticker].loc[r.entry], px[r.ticker]
        row = trials[(trials.strategy == r.strategy) & (trials.ticker == r.ticker)].iloc[-1]
        live["replay"]["examples"].append({
            "ticker": r.ticker, "strategy": names[r.strategy], "entry": f"{r.entry:%Y-%m-%d}", "expiry": f"{r.expiry:%Y-%m-%d}",
            "trend": "uptrend" if f.vs_sma200 > 0 else "downtrend", "vs_sma200": float(f.vs_sma200), "rsi": float(f.rsi14 * 100),
            "strikes": row.param, "px_in": float(d.Close.loc[r.entry]), "px_out": float(d.Close.loc[r.expiry]), "ret": float(r.ret)})
    live["daytrade"] = daytrade.study(px["SPY"], sources.prices("%5EVIX").Close)
    live["scan"] = scanner.saved()       # refreshed monthly by `python3 -m flowtrade.scanner`
    live["library"] = library.study(px["SPY"], sources.prices("%5EVIX").Close, daytrade.PRICING["slightly dear"])
    evolve.WORLD.update(sources.world())
    live["bot"] = evolve.build(px["SPY"], sources.prices("%5EVIX").Close)
    plan = preflight.day_plan(px["SPY"], sources.prices("%5EVIX").Close, live["bot"], daytrade.PRICING[live["bot"]["case"]])
    live["preflight"] = {"plan": plan, "monthly": checked}
    preflight.record(checked + [plan], live["time"])
    (ROOT / "ledger" / "agent_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in live["log"]))

    eras = sorted(trials.era.unique())
    rows = []
    for s in spreads.SPREADS:
        t = trials[trials.strategy == s.id]
        n = int(t.n_trades.sum())
        rows.append({"id": s.id, "name": s.name, "side": s.side, "idea": s.idea, **book[s.id],
                     "n_trades": n, "trade_hit": float(t.n_winners.sum() / n), "avg_ret": float((t.ret * t.n_trades).sum() / n),
                     "worst_trial": float(t.ret.min()),
                     "era_win": [float(t[t.era == e].win.mean()) if (t.era == e).any() else None for e in eras],
                     "era_n": [int((t.era == e).sum()) for e in eras],
                     "by_ticker": {k: float(v) for k, v in t.groupby("ticker").ret.mean().items()},
                     "iv_ret": {k: float((r[r.strategy == s.id].ret * r[r.strategy == s.id].n_trades).sum()
                                         / max(1, r[r.strategy == s.id].n_trades.sum())) for k, r in runs.items()},
                     "params": t.param.value_counts().head(3).to_dict()})
    live["spreads"] = {"rows": rows, "eras": eras, "tickers": spreads.FOCUS, "trials": int(len(trials)),
                       "meta": stored["meta"]["spreads"],
                       "counts": {v: sum(1 for r in rows if r["verdict"] == v) for v in ("PROVEN", "AVOID", "UNPROVEN")}}
    render.write("live", live)
    print("dashboard:", render.render())
    print({r["id"]: (r["verdict"], round(r["avg_ret"], 3)) for r in rows})
    print(len(live["log"]), "log lines;", len(live["ideas"]), "ideas;", sum(i["allowed"] for i in live["ideas"]), "allowed")


if __name__ == "__main__":
    main()
