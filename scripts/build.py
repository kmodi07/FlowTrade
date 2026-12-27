"""Run the full study and write the ledger, the trial log and the dashboard.

    python scripts/fetch_data.py && python scripts/build.py
"""
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowtrade import data, evaluate, gate, ledger, render  # noqa: E402
from flowtrade.strategies import BY_ID, REGISTRY  # noqa: E402
from scripts.fetch_data import COMMIT  # noqa: E402

COSTS = [0.0, evaluate.DEFAULT_COST_BPS, 25.0]
START_CASH = 10_000.0


def pooled_curve(kept, ids, eras):
    """Equal money in every (strategy, ticker) sleeve at the start of each era,
    left to run for the era, then re-split. Monthly points."""
    level, parts = START_CASH, []
    for era in eras:
        series = [r for (sid, _, e), r in kept.items() if e == era and sid in ids]
        eq = (1 + pd.concat(series, axis=1).fillna(0.0)).cumprod().mean(axis=1) * level
        level = float(eq.iloc[-1])
        parts.append(eq)
    return pd.concat(parts).resample("ME").last().dropna()


def main():
    quality = {t: data.validate(data.load(t)) for t in data.universe()}
    runs = {}
    for c in COSTS:
        runs[c] = evaluate.run(c, keep_returns=(c == evaluate.DEFAULT_COST_BPS))
        print(f"evaluated at {c} bps: {len(runs[c][0])} trials")
    trials, kept = runs[evaluate.DEFAULT_COST_BPS]
    book = ledger.build(trials)
    eras = [evaluate.era_label(e) for e in evaluate.ERAS]
    end = max(q["end"] for q in quality.values())
    meta = {"data_source": "github.com/eshaanmattoo/us_stocks", "data_commit": COMMIT,
            "data_end": end, "tickers": len(quality), "cost_bps_per_side": evaluate.DEFAULT_COST_BPS,
            "eras": eras, "train_years": evaluate.TRAIN_YEARS,
            "rule": ledger.verdict.__doc__.split("\n\n", 1)[1].strip().replace("\n    ", " ")}
    old = ledger.load() if ledger.LEDGER_PATH.exists() else {"meta": {}, "strategies": {}}
    keep = {k: v for k, v in old["strategies"].items() if k.startswith("spread_")}
    ledger.save(book | keep, meta | {k: v for k, v in old["meta"].items() if k == "spreads"})
    trials.round(6).to_csv(ROOT / "ledger" / "trials.csv", index=False)

    # Did the avoid list predict the next era? Judge each era using earlier eras only.
    pit = []
    for i in range(ledger.MIN_ERAS, len(eras)):
        past = ledger.build(trials[trials.era.isin(eras[:i])])
        now = trials[trials.era == eras[i]].groupby("strategy").win.mean()
        for sid, v in past.items():
            pit.append({"era": eras[i], "strategy": sid, "prior": v["verdict"], "next_win": float(now[sid])})
    pit = pd.DataFrame(pit)
    flagged = pit[pit.prior == ledger.AVOID]

    strategies = []
    for s in REGISTRY:
        t = trials[trials.strategy == s.id]
        n_tr = int(t.n_trades.sum())
        strategies.append({
            "id": s.id, "name": s.name, "family": s.family, "idea": s.idea, **book[s.id],
            "made_money": float((t.ret > 0).mean()), "beat_return": float(t.beat_return.mean()),
            "bh_median_ret": float(t.bh_ret.median()),
            "median_mdd": float(t.mdd.median()), "bh_median_mdd": float(t.bh_mdd.median()),
            "median_sharpe": float(t.sharpe.median()), "bh_median_sharpe": float(t.bh_sharpe.median()),
            "exposure": float(t.exposure.mean()), "n_trades": n_tr,
            "trade_hit": float(t.n_winners.sum() / n_tr) if n_tr else 0.0,
            "avg_win": float(t.sum_win.sum() / max(1, t.n_winners.sum())),
            "avg_loss": float(t.sum_loss.sum() / max(1, n_tr - t.n_winners.sum())),
            "era_win": [float(t[t.era == e].win.mean()) for e in eras],
            "era_n": [int((t.era == e).sum()) for e in eras],
            "cost_win": {str(int(c)): float(runs[c][0][runs[c][0].strategy == s.id].win.mean()) for c in COSTS},
            "params": t.param.value_counts().head(3).to_dict(),
            "curve": [round(v) for v in pooled_curve(kept, {s.id}, eras)],
        })

    hold = pooled_curve(kept, {"buy_hold"}, eras)
    rules = pooled_curve(kept, set(BY_ID), eras)

    # What the rules want to hold after the latest close, pushed through the gate.
    gate.LOG_PATH.unlink(missing_ok=True)
    broker = gate.PaperBroker(START_CASH)
    latest = trials[trials.era == eras[-1]].set_index(["strategy", "ticker"]).param
    blocked = []
    for tkr in data.universe():
        df = data.clean(data.load(tkr))
        for s in REGISTRY:
            p = next(g for g in s.grid
                     if (", ".join(f"{k}={v}" for k, v in g.items()) or "none") == latest[(s.id, tkr)])
            if s.fn(df, **p).iloc[-1] > 0:
                px = float(df.Close.iloc[-1])
                d = broker.order(tkr, "buy", round(START_CASH / len(quality) / px, 4), round(px, 2), s.id,
                                 when=df.index[-1].strftime("%Y-%m-%d"))
                blocked.append({"date": df.index[-1].strftime("%Y-%m-%d"), "ticker": tkr,
                                "strategy": s.name, "verdict": d.verdict, "allowed": d.allowed})

    out = {
        "meta": meta, "eras": eras, "strategies": strategies,
        "months": [d.strftime("%Y-%m") for d in hold.index],
        "hold": [round(v) for v in hold], "rules": [round(v) for v in rules],
        "counts": {v: sum(1 for s in strategies if s["verdict"] == v)
                   for v in (ledger.PROVEN, ledger.AVOID, ledger.UNPROVEN)},
        "trials": int(len(trials)),
        "pit": {"flagged": int(len(flagged)), "lost_again": int((flagged.next_win < 0.5).sum()),
                "eras": eras[ledger.MIN_ERAS:]},
        "gate": {"signals": len(blocked), "allowed": sum(b["allowed"] for b in blocked),
                 "cash": broker.cash, "sample": blocked[:400]},
        "quality": {"bars": sum(q["bars"] for q in quality.values()),
                    "start": min(q["start"] for q in quality.values()),
                    "bad_price_rows": sum(q["bad_price_rows"] for q in quality.values()),
                    "bad_range_rows": sum(q["bad_range_rows"] for q in quality.values()),
                    "moves_over_50pct": sum(q["moves_over_50pct"] for q in quality.values()),
                    "gaps_over_7d": sum(q["gaps_over_7d"] for q in quality.values())},
    }
    render.write("study", out)
    render.render()
    print(json.dumps({k: out[k] for k in ("counts", "trials", "pit", "quality")}, indent=1))
    print("gate:", out["gate"]["signals"], "signals,", out["gate"]["allowed"], "allowed")
    print("hold", out["hold"][-1], "rules", out["rules"][-1])


if __name__ == "__main__":
    main()
