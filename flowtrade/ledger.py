"""The evidence ledger: which strategies have held up repeatedly out of sample,
which have failed repeatedly, and which are unproven. The gate reads this file."""
from __future__ import annotations

import json
import math
import pathlib

import pandas as pd

PROVEN, AVOID, UNPROVEN = "PROVEN", "AVOID", "UNPROVEN"
LEDGER_PATH = pathlib.Path(__file__).resolve().parents[1] / "ledger" / "strategy_ledger.json"

MIN_ERAS = 3            # need at least this many separate eras of evidence
WIN_HI, WIN_LO = 0.55, 0.45
ALPHA = 0.05


def binom_p_at_least(k: int, n: int) -> float:
    """One-sided P(X >= k) for X ~ Binomial(n, 0.5)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def verdict(trials: pd.DataFrame, n_strategies: int) -> dict:
    """Classify one strategy from its out-of-sample trials.

    PROVEN needs all three: win rate >= 55%, significant after a Bonferroni
    correction for the number of strategies tested, and a majority of tickers
    won in all eras but at most one. AVOID is the mirror image, or a median
    trial that loses money. Everything else is UNPROVEN.
    """
    n = len(trials)
    eras = trials.groupby("era")["win"].mean()
    out = {"trials": int(n), "eras": int(len(eras)), "wins": int(trials.win.sum()) if n else 0,
           "win_rate": float(trials.win.mean()) if n else 0.0,
           "eras_won": int((eras > 0.5).sum()), "eras_lost": int((eras < 0.5).sum()),
           "median_ret": float(trials.ret.median()) if n else 0.0}
    if len(eras) < MIN_ERAS:
        return {**out, "verdict": UNPROVEN, "p_adj": 1.0,
                "reasons": [f"Only {len(eras)} eras of evidence; {MIN_ERAS} required."]}
    k = out["wins"]
    p_good = min(1.0, binom_p_at_least(k, n) * n_strategies)
    p_bad = min(1.0, binom_p_at_least(n - k, n) * n_strategies)
    need = len(eras) - 1
    reasons = []
    if out["win_rate"] >= WIN_HI and p_good < ALPHA and out["eras_won"] >= need:
        v = PROVEN
        reasons.append(f"Won {k} of {n} trials and a majority of tickers in "
                       f"{out['eras_won']} of {len(eras)} eras.")
    elif out["median_ret"] < 0:
        v = AVOID
        reasons.append("The median trial lost money after costs.")
    elif out["eras_lost"] >= need:
        v = AVOID
        reasons.append(f"Lost a majority of tickers in {out['eras_lost']} of {len(eras)} eras.")
    elif out["win_rate"] <= WIN_LO and p_bad < ALPHA:
        v = AVOID
        reasons.append(f"Won only {k} of {n} trials; that shortfall is statistically significant.")
    else:
        v = UNPROVEN
        if out["win_rate"] < WIN_HI:
            reasons.append(f"Win rate {out['win_rate']:.0%} is below the {WIN_HI:.0%} bar.")
        elif p_good >= ALPHA:
            reasons.append("Win rate is not significant after correcting for the number of strategies and variants tried.")
        if out["eras_won"] < need:
            reasons.append(f"Won only {out['eras_won']} of {len(eras)} eras; not consistent enough.")
    return {**out, "verdict": v, "p_adj": float(p_good if v != AVOID else p_bad), "reasons": reasons}


def build(trials: pd.DataFrame, extra_tests: int = 0) -> dict:
    """`extra_tests` counts variants that were tried and discarded, so that the
    significance test is corrected for everything looked at, not just what was kept."""
    ids = sorted(trials.strategy.unique())
    return {sid: verdict(trials[trials.strategy == sid], len(ids) + extra_tests) for sid in ids}


def save(ledger: dict, meta: dict, path: pathlib.Path = LEDGER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "strategies": ledger}, indent=2, sort_keys=True) + "\n")


def load(path: pathlib.Path = LEDGER_PATH) -> dict:
    return json.loads(path.read_text())
