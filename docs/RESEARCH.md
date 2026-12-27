# What two investing apps do, and what FlowTrade takes from them

Based on public descriptions only (app listings, press, reviews, December 2026).
Neither company publishes its decision logic, so nothing here is a copy of it.

## Autopilot
- **What it is:** copy trading. A user links a brokerage account and follows a
  "pilot" portfolio; the app rebalances the account to match.
- **Where its signals come from:** public disclosures. Congressional trade
  reports (it grew out of the "Pelosi Tracker" accounts) and the quarterly
  holdings that large fund managers file with the SEC.
- **Weakness to know:** these disclosures arrive late (up to 45 days for
  Congress and for fund holdings), so a follower buys after the fact.

## Alinea Invest (the app is spelled "Alinea")
- **What it is:** a goal-based investing app for beginners. Its team builds
  portfolios; an AI assistant explains them and answers questions; users get
  daily briefs and lessons.
- **Decision logic:** described only as "AI plus expert advisers". No public
  methodology.

## What transfers to FlowTrade
| Idea | Status |
|---|---|
| Use public filings as a signal source | Started: the Filings agent reads SEC EDGAR for results dates and insider (Form 4) activity |
| Follow fund holdings (13F) and congressional trades | Not built. Must first pass the ledger test with the disclosure delay included |
| Daily brief in plain language | Started: the Agents and Market intel tabs |
| Automatic rebalancing | Not relevant to one-month debit spreads |

Any borrowed signal is treated like every other strategy: UNPROVEN until it wins
out of sample across eras, and blocked by the gate until then.
