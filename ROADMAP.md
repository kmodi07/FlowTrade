# Roadmap

Status key: done, next, later.

## Phase 1: simulation core (done)
- Backtest engine with next-open execution and per-side costs
- Fast path cross-checked against an explicit cash-and-shares account
- Pinned, reproducible data snapshot (46 US stocks, daily, through 2026-12-11)

## Phase 2: evidence ledger and dashboard (done)
- Twelve strategies, walk-forward evaluation over six eras, 2,748 trials
- Ledger with PROVEN / AVOID / UNPROVEN and written reasons
- Trade gate and paper broker; every decision logged
- Self-contained dashboard

Result so far: 0 proven, 12 avoid. Every timing rule lost to holding.

## Phase 3: better evidence (next)
- Universe without survivorship bias: delisted companies and index funds.
  Needs a data source this environment cannot reach yet.
- Portfolio-level strategies: cross-sectional momentum, low volatility,
  rebalanced allocation. Judged against an equal-weight portfolio, by year.
- Interest on idle cash; cost model by liquidity.
- Deflated Sharpe ratio alongside the win-rate test.

## Phase 4: Robinhood paper loop (next, needs the account connection)
- Read-only use of the account connection: quotes, history, account state.
- Orders stay simulated inside `PaperBroker`. No order is ever sent to Robinhood.
- Daily run: new signals, gate decision, simulated fills, ledger update.

## Phase 5: risk controls and deployment (later)
- Position, exposure and loss limits; kill switch; stale-data checks
- Scheduled runs, container, CI, alerting

## Open risks
- Data licence of the price snapshot is not stated by its publisher; the data is
  fetched at build time and not stored in this repository.
- Trials within an era are correlated, so the binomial test overstates
  confidence. The era-consistency condition is the safeguard.
