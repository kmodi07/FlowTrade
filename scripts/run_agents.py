"""Run the debit-spread study and the research agents, then refresh the dashboard.

    python scripts/run_agents.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from flowtrade import intel, ledger, paper, render, sources, spreads  # noqa: E402

IV_CASES = {"cheap": 0.9, "base": 1.0, "dear": 1.15}


def main():
    px = {}
    for t in spreads.FOCUS:
        px[t] = sources.prices(t)
    vol_index = sources.vol_indices()
    full = {k: spreads.run(px, m, vol_index) for k, m in IV_CASES.items()}
    runs = {k: v[0] for k, v in full.items()}
    trials, kept = full["base"]
    book = ledger.build(trials)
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
    book_trades = paper.update(live["ideas"], px)
    live["paper"] = {"trades": book_trades[::-1][:200], "stats": paper.stats(book_trades)}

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
        "trades": [{"entry": f"{r.entry:%Y-%m-%d}", "expiry": f"{r.expiry:%Y-%m-%d}", "ticker": r.ticker,
                    "strategy": names[r.strategy], "ret": float(r.ret)} for r in recent.head(150).itertuples()]}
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
