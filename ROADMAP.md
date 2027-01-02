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

## Phase 2b: debit spreads, live sources and agents (done)
- Focus list: AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, SPY, QQQ
- Seven spread strategies, 8,982 simulated trades, premiums priced from VIX/VXN and a checked proxy
- Result: 0 proven, 6 unproven, 1 avoid (bear put spreads in downtrends)
- Live sources: Yahoo, SEC EDGAR, BBC, FRED. Six research agents log to `ledger/agent_log.jsonl`
- Technical direction forecast tested: accuracy equals the base rate, so it is not used
- Notes on Autopilot and Alinea in `docs/RESEARCH.md`

## Phase 2c: forward paper book (done)
- `ledger/paper_trades.jsonl`: unproven spreads are opened as paper trials and settled at expiry;
  avoid-list spreads are never opened. First 12 trades opened 2026-12-24, expiring 2027-01-22.
- Robinhood connector attached. Read-only use only: quotes, chains, history. No order tool is called.
- Real money: an owner decision, never automatic. A 99.999% win rate is not attainable for debit
  spreads; the working bar is PROVEN on real quotes plus a profitable forward paper record.

## Phase 2d: fixes after the losing year, and the live pipeline (done)
- About 45 variants tested (strikes, expiry length, exits, market and strength filters). None turned
  the year to 2026-12 positive. Take-profit and stop-loss exits made results worse.
- Three kept as new strategies: in-the-money strikes, index funds only, three-month expiry. All UNPROVEN.
  The significance test now counts every variant tried.
- Live pipeline tab: agents, per-stock evidence-to-trade rows, finished examples.

## Phase 2e: balance, self-running page, model council (done / waiting)
- Paper account: $100,000 start, marked to market each run; history in `ledger/balance_history.jsonl`.
- Hosted page refreshed by an hourly scheduled run on weekdays during market hours.
- `flowtrade/council.py`: ChatGPT and Grok review the ledger and each other. Waiting on API keys
  (network secrets for api.openai.com and api.x.ai). Their proposals are hypotheses until tested.

## Phase 2f: trading desk replay and fact-check (done)
- `flowtrade/desk.py`: past years replayed day by day with $100,000; first attempt (every signal)
  against an after-lessons rule book (one spread per stock, 15% premium cap), plus a no-analysis control.
- Finding: the new rules cut the swings sharply but beat the control in only 4 of 9 earlier years.
- Lessons that held in both periods: rising volatility at entry loses; RSI below 40 in an uptrend wins.
  Next: code these as rules and test on pre-2017 history, which has not been used for them.
- $100 to $2,000 ladder: reached in about 5% of 610 historical starts; lost the stake in about 95%.

## Phase 2g: Reddit-derived rules (done)
- Four ideas coded and tested: weekly lottery ticket (AVOID), one-week directional (AVOID),
  buy the dip (UNPROVEN), 45-day spread (UNPROVEN). Same-day (0DTE) trades need intraday data and are untested.

## Phase 2h: reversal test and the committee rule (done)
- Reversing losing rules (taking the other side, or flipping direction) lost in every era for most
  rules; it only looked good in the last twelve months. Not adopted.
- `spread_committee`: uptrend plus six agent votes all yes, in-the-money strikes. First PROVEN verdict
  (29 of 37 trials, 6 of 6 eras, significant after counting 77 variants). Caveats: modelled prices,
  the votes were partly chosen after seeing 2017-2026 data, and the last twelve months lost 9.8% a trade.
  Stays paper-only until checked against real quotes and a forward record.

## Phase 2i: SPY same-day spreads (done; needs real quotes)
- `flowtrade/daytrade.py`: buy a $1-wide in-the-money SPY spread at the open for $0.85, sell at the
  close for up to $0.98, three a week. 1994-2026 on daily open and close prices.
- Break-even needs full value on 86.7% of days; the test gives 82-88% depending on how same-day
  options are priced. Roughly break-even. Real 0DTE quotes decide it. The 3:25 PM entry is untested.

## Phase 2j: SPY only, self-revising bot (done)
- Focus list is now SPY alone; the paper account restarted. With one instrument there are only six
  trials per monthly rule, so none can reach PROVEN (the committee rule is back to UNPROVEN).
- `flowtrade/evolve.py`: the day-trade bot runs one quarter at a time; after a losing quarter it
  fact-checks past days only and adopts the best single change (at most three filters). A copy that
  never changes runs alongside. Result 1996-2026, "slightly dear" pricing: $100,000 -> $106,031
  revising, $36,699 unchanged. Roughly break-even; real same-day quotes decide the pricing case.
- Indicators from trading books added as candidates (two-day RSI, 200-day filter, three down days,
  narrow-range day, turn of the month). Page restyled as a dark bot console.

## Phase 2k: news and economics in the replay (done)
- The bot's evidence now includes a daily newspaper-based policy uncertainty index (1985 on), fear-index
  jumps, Fed rate changes, the yield curve, 10-year yield jumps, oil shocks, the dollar, jobs-report days
  and options expiry days, all as known before the open. Result: $100,000 -> $120,996 (1996-2026).
- Not available for the past: actual headlines and social posts. The GDELT news archive was allowed
  but refused connections. Headlines are logged from now on so a real archive builds up.

## Phase 2l: technical-analysis curriculum and learning loop (running)
- `flowtrade/library.py`: 24 methods from the standard books coded and tested; 30 more queued.
  Results in `ledger/curriculum.json` and the Learning tab.
- A scheduled run each weekday evening codes the next three queued methods and re-tests.

## Phase 2m: pre-trade checklist (done)
- `flowtrade/preflight.py`: paper-only switch, fresh prices, data validation, avoid list, cost cap,
  total premium cap, loss-streak stop, results-date check, and a second independent price calculation.
  Any failed check means no trade. Decisions are logged to `ledger/preflight_log.jsonl`.
- Applied to monthly paper trades before they open, and to the day-trade bot's plan for the next session.
- Not yet enforced inside the historical replay (the loss-streak stop would change its results).

## Phase 3: better evidence (next)
- From 2027-01-05: pull real option chains after the open and reprice the open paper trades.
- Real option quotes. The largest open weakness: collect daily chains going
  forward (Robinhood connection or another source) and score ideas against them.
- Forward log: record every spread idea and score it at expiry.
- Filing-based signals with disclosure delay: 13F holdings, congressional trades, insider buys.
- Earnings-aware entries: test skipping or targeting spreads that span results.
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

## Phase 2n: monthly debit-spread scan (done)
- `flowtrade/scanner.py`: each month-end scores 120 optionable stocks and funds, shortlists ten for a
  one-month bull call spread, and scores every past edition. Saved to `ledger/stock_scan.json`; refresh
  with `python3 -m flowtrade.scanner`. It is the page's opening tab, built as a monthly edition.
- Result 2007-2026 (239 editions, modelled prices): 42% of the shortlist's spreads made money against
  41% for all stocks scanned. The first scoring rule adds almost nothing; improving it is the next step.
