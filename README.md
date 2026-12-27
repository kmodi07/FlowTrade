# FlowTrade

Paper-only strategy research. FlowTrade tests trading rules on historical prices,
records what held up and what failed in an evidence ledger, and blocks any paper
order that the ledger does not support.

**There is no live order path in this project.**

## Run it

```bash
pip install numpy pandas pytest
python scripts/fetch_data.py   # pinned snapshot of daily prices into data/prices/
python -m pytest -q            # accounting, look-ahead, verdict and gate tests
python scripts/build.py        # stock timing study; writes ledger/ and the dashboard
python scripts/run_agents.py   # debit-spread study + research agents (needs internet)
python -m flowtrade.live       # optional: serve the dashboard and re-run agents every 15 min
```

Open `dashboard/index.html` in a browser. It is a single self-contained file.

## How it works

| Part | File | What it does |
|---|---|---|
| Data | `flowtrade/data.py` | Loads and validates daily bars |
| Engine | `flowtrade/engine.py` | Long/flat backtest; signal at the close, trade at the next open, cost per side |
| Strategies | `flowtrade/strategies.py` | Twelve rules across trend, mean reversion, calendar, risk process and chasing |
| Evaluation | `flowtrade/evaluate.py` | Walk-forward: tune on the prior five years, score on the next five-year era |
| Ledger | `flowtrade/ledger.py` | Turns trials into PROVEN, AVOID or UNPROVEN |
| Gate | `flowtrade/gate.py` | Paper broker that refuses any buy not backed by a PROVEN strategy |
| Sources | `flowtrade/sources.py` | Yahoo prices, headlines, VIX/VXN; SEC filings; BBC business news; FRED rates |
| Spreads | `flowtrade/spreads.py` | One-month debit spreads on a focus list, with modelled premiums |
| Agents | `flowtrade/intel.py` | Price, technical, news, filings, rates and spread agents that log findings |
| Forecast | `flowtrade/model.py` | Logistic direction forecast from technical features (no skill found so far) |

Outputs: `ledger/strategy_ledger.json` (the verdicts), `ledger/trials.csv` (every
out-of-sample trial), `ledger/gate_log.jsonl` (every gate decision).

## Verdict rule

A trial is one strategy on one stock in one era it was not tuned on. It is a win
if the strategy's Sharpe ratio beats holding that stock and it did not lose money.

- **PROVEN**: win rate at least 55%, significant after a Bonferroni correction for
  the number of strategies, and a majority of stocks won in all eras but at most one.
- **AVOID**: the mirror image, or a median trial that loses money.
- **UNPROVEN**: everything else. Also blocked by the gate.

## Known limits

- Debit-spread premiums are modelled, not historical quotes. See the dashboard notes.
- YouTube, CNBC and Stooq refuse automated access from the build environment.

- The price snapshot holds only companies still listed today. That flatters
  holding and penalises every rule that spends time in cash.
- Idle cash earns nothing; taxes and price impact are not modelled.
- Results are historical. They do not guarantee anything about the future.
