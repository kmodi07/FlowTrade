"""Strategy council: other AI models review the evidence ledger and teach each other.

Round 1: each model reads the same briefing (what the ledger has tested and found)
and proposes testable debit-spread rules plus anything recent it knows about.
Round 2: each model reads the others' answers and corrects or builds on them.

Everything said is logged to ledger/council_log.jsonl as HYPOTHESES. Nothing a
model says changes a verdict: a proposal only counts once it has been coded and
has passed the same walk-forward test as every other strategy.

Keys are never stored here. Save them as network secrets for api.openai.com and
api.x.ai in the cloud environment (the proxy adds them), or set OPENAI_API_KEY /
XAI_API_KEY when running on your own computer.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import urllib.request

from . import ledger

LOG = ledger.LEDGER_PATH.with_name("council_log.jsonl")
MEMBERS = {
    "ChatGPT": {"base": "https://api.openai.com/v1", "key": "OPENAI_API_KEY", "prefix": "gpt",
                "model": os.environ.get("FLOWTRADE_OPENAI_MODEL")},
    "Grok": {"base": "https://api.x.ai/v1", "key": "XAI_API_KEY", "prefix": "grok",
             "model": os.environ.get("FLOWTRADE_XAI_MODEL")},
}
RULES = ("You are one member of a research council for a PAPER-TRADING project on debit spreads "
         "(bull call and bear put) on AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, SPY and QQQ. "
         "Be specific and testable: every rule must be computable from daily prices, volatility "
         "indices, earnings dates or filings known at the close before entry. Say what would prove "
         "you wrong. Flag anything you are unsure of. Do not promise win rates.")


def _call(url: str, key_env: str, payload: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {os.environ.get(key_env, 'supplied-by-proxy')}",
               "Content-Type": "application/json"}
    req = urllib.request.Request(url, json.dumps(payload).encode() if payload else None, headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def pick_model(member: dict, call=_call) -> str:
    """Use the configured model, else the newest one the account lists for that family."""
    if member["model"]:
        return member["model"]
    models = [m for m in call(member["base"] + "/models", member["key"])["data"] if m["id"].startswith(member["prefix"])]
    if not models:
        raise RuntimeError("no chat model listed for this key")
    return max(models, key=lambda m: m.get("created", 0))["id"]


def ask(member: dict, prompt: str, call=_call) -> tuple[str, str]:
    model = pick_model(member, call)
    out = call(member["base"] + "/chat/completions", member["key"],
               {"model": model, "messages": [{"role": "system", "content": RULES}, {"role": "user", "content": prompt}]})
    return model, out["choices"][0]["message"]["content"]


def briefing(book: dict) -> str:
    from .spreads import BY_ID
    rows = [f"- {BY_ID[k].name if k in BY_ID else k}: {v['verdict']}; won {v['wins']}/{v['trials']} out-of-sample "
            f"trials; median trial {v['median_ret']:+.1%} per trade" for k, v in book.items() if k.startswith("spread_")]
    return ("What our walk-forward tests (1997-2026, modelled option prices, costs included) found:\n" + "\n".join(rows) +
            "\nAbout half of trades lose. The last twelve months lost money for every rule. Take-profit and "
            "stop-loss exits made results worse. No rule is proven yet.")


def discuss(book: dict, call=_call, members: dict = MEMBERS) -> list[dict]:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    log, first = [], {}

    def say(name, rnd, prompt):
        try:
            model, text = ask(members[name], prompt, call)
            log.append({"time": now, "member": name, "model": model, "round": rnd, "status": "hypothesis", "text": text})
            return text
        except Exception as e:  # noqa: BLE001  a missing key or model must not stop the others
            log.append({"time": now, "member": name, "model": None, "round": rnd, "status": "unavailable",
                        "text": f"{type(e).__name__}: {e}"})

    brief = briefing(book)
    for name in members:
        first[name] = say(name, 1, brief + "\n\nPropose up to three new rules we have not tested, and tell us what "
                                           "is recent in the options market that we should know. Give dates and sources.")
    for name in members:
        others = "\n\n".join(f"{o} said:\n{t}" for o, t in first.items() if o != name and t)
        if others and first[name]:
            say(name, 2, brief + "\n\n" + others + "\n\nCorrect anything wrong or out of date, say which single "
                                                   "proposal is most worth testing first, and why.")
    with LOG.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in log)
    return log


if __name__ == "__main__":
    for r in discuss(ledger.load()["strategies"]):
        print(f"[{r['member']} round {r['round']} {r['status']}] {r['text'][:400]}\n")
