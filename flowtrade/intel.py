"""Research agents. Each one gathers one kind of evidence for the focus stocks
and writes what it found to a shared activity log. They are deterministic
programs, not language models: every line they log can be traced to data."""
from __future__ import annotations

import datetime as dt
import math
import re

import pandas as pd

from . import gate, indicators, ledger, sources, spreads

POS = set("beat beats surge surges soar soars rally rallies record upgrade upgraded raises raised growth strong "
          "gain gains jump jumps boost boosts outperform bullish profit profits wins win best buy tops top".split())
NEG = set("miss misses fall falls drop drops plunge plunges slump slumps cut cuts downgrade downgraded lawsuit probe "
          "weak loss losses warn warns warning decline declines bearish crash fear fears selloff recall fraud "
          "layoffs tariff tariffs worst sell risk risks chaos".split())


def sentiment(title: str) -> int:
    words = re.findall(r"[a-z]+", title.lower())
    return sum(w in POS for w in words) - sum(w in NEG for w in words)


def strike_step(px: float) -> float:
    return 1 if px < 50 else 2.5 if px < 200 else 5 if px < 500 else 10


def next_expiry(day: dt.date, trading_days: int = 21) -> dt.date:
    d = day + dt.timedelta(days=round(trading_days * 4 / 3))
    return d + dt.timedelta(days=(4 - d.weekday()) % 7)   # first Friday at least that far out


class Log:
    def __init__(self, now: dt.datetime):
        self.rows, self.now = [], now

    def add(self, agent: str, ticker: str, text: str, tone: str = "info"):
        self.rows.append({"time": self.now.strftime("%Y-%m-%d %H:%M UTC"), "agent": agent,
                          "ticker": ticker, "text": text, "tone": tone})


def price_agent(log: Log) -> dict:
    out = {}
    for t in spreads.FOCUS:
        try:
            df = sources.prices(t)
        except Exception as e:  # noqa: BLE001
            log.add("Prices", t, f"Could not load prices: {e}", "bad")
            continue
        out[t] = df
        c = df.Close
        log.add("Prices", t, f"Last close {c.iloc[-1]:,.2f} on {df.index[-1]:%Y-%m-%d}; "
                             f"{c.iloc[-1] / c.iloc[-2] - 1:+.1%} on the day, {c.iloc[-1] / c.iloc[-6] - 1:+.1%} over five days.")
    return out


def technical_agent(log: Log, px: dict) -> dict:
    out = {}
    for t, df in px.items():
        f = indicators.features(df).iloc[-1]
        trend = "uptrend" if f.vs_sma200 > 0 else "downtrend"
        notes = []
        if f.rsi14 > 0.7:
            notes.append("overbought")
        if f.rsi14 < 0.3:
            notes.append("oversold")
        if f.off_high > -0.02:
            notes.append("at or near a 52-week high")
        if f.vol_ratio > 1.3:
            notes.append("volatility well above normal")
        out[t] = {"trend": trend, "vs_sma200": float(f.vs_sma200), "vs_sma50": float(f.vs_sma50),
                  "rsi14": float(f.rsi14 * 100), "ret_21": float(f.ret_21), "ret_252": float(f.ret_252),
                  "off_high": float(f.off_high), "vol_ratio": float(f.vol_ratio),
                  "macd": "rising" if f.macd_hist > 0 else "falling"}
        log.add("Technicals", t, f"In an {trend}, {f.vs_sma200:+.1%} against the 200-day average; RSI {f.rsi14 * 100:.0f}; "
                                 f"MACD momentum {out[t]['macd']}" + ("; " + ", ".join(notes) if notes else "") + ".",
                "good" if trend == "uptrend" else "warn")
    return out


def news_agent(log: Log) -> dict:
    out = {"tickers": {}, "market": []}
    for t in spreads.FOCUS:
        try:
            items = sources.ticker_news(t)
        except Exception as e:  # noqa: BLE001
            log.add("News", t, f"Headline feed unavailable: {e}", "bad")
            continue
        for it in items:
            it["score"] = sentiment(it["title"])
        score = sum(it["score"] for it in items)
        out["tickers"][t] = {"score": score, "items": items[:6]}
        mood = "positive" if score > 1 else "negative" if score < -1 else "mixed"
        log.add("News", t, f"{len(items)} recent headlines, tone {mood} (word-count score {score:+d}). "
                           f"Latest: “{items[0]['title']}”" if items else "No recent headlines.",
                "good" if score > 1 else "warn" if score < -1 else "info")
    try:
        out["market"] = sources.market_news(12)
        for it in out["market"]:
            it["score"] = sentiment(it["title"])
        log.add("News", "Market", f"BBC Business: {len(out['market'])} headlines. Top: “{out['market'][0]['title']}”")
    except Exception as e:  # noqa: BLE001
        log.add("News", "Market", f"BBC feed unavailable: {e}", "bad")
    return out


def filings_agent(log: Log, today: dt.date) -> dict:
    out = {}
    for t in spreads.FOCUS:
        if t not in sources.CIK:
            continue
        try:
            fl = sources.filings(t)
        except Exception as e:  # noqa: BLE001
            log.add("Filings", t, f"SEC feed unavailable: {e}", "bad")
            continue
        cutoff = (today - dt.timedelta(days=90)).isoformat()
        insider = sum(1 for x in fl if x["form"] == "4" and x["date"] >= cutoff)
        earn = next((x["date"] for x in fl if x["form"] == "8-K" and "2.02" in x["items"]), None)
        nxt = (dt.date.fromisoformat(earn) + dt.timedelta(days=91)) if earn else None
        while nxt and nxt < today:
            nxt += dt.timedelta(days=91)
        soon = bool(nxt and (nxt - today).days <= 35)
        key = [x for x in fl if x["form"] in ("8-K", "10-Q", "10-K")][:4]
        out[t] = {"insider_90d": insider, "last_earnings": earn,
                  "next_earnings_est": nxt.isoformat() if nxt else None, "earnings_in_window": soon, "recent": key}
        log.add("Filings", t, f"Last results filing {earn or 'not found'}; next expected around {nxt or 'unknown'}"
                              f"{' — INSIDE a 30-day spread window, expect a price gap' if soon else ''}. "
                              f"{insider} insider (Form 4) filings in 90 days.", "warn" if soon else "info")
    return out


def rates_agent(log: Log) -> dict:
    try:
        y = sources.treasury_10y()
        log.add("Rates", "Market", f"10-year Treasury yield {y.iloc[-1]:.2f}% on {y.index[-1]:%Y-%m-%d}; "
                                   f"{y.iloc[-1] - y.iloc[-22]:+.2f} points over a month.")
        return {"y10": float(y.iloc[-1]), "date": f"{y.index[-1]:%Y-%m-%d}"}
    except Exception as e:  # noqa: BLE001
        log.add("Rates", "Market", f"FRED unavailable: {e}", "bad")
        return {}


def spread_agent(log: Log, px: dict, trials: pd.DataFrame, book: dict, filings: dict, vol_index: dict) -> list:
    """Spreads whose entry rule is true at the latest close, pushed through the gate."""
    ideas = []
    broker = gate.PaperBroker(10_000.0, book=book, log_path=None)
    for t, df in px.items():
        f = indicators.features(df)
        s0 = float(df.Close.iloc[-1])
        iv = float(spreads.implied_vol(t, df, vol_index).iloc[-1])
        slope = spreads.SKEW["index" if t in spreads.INDEX_FUNDS else "stock"]
        for s in spreads.SPREADS:
            if s.id == "spread_always" or (s.tickers and t not in s.tickers) \
                    or not bool(s.entry(df, f).fillna(False).iloc[-1]):
                continue
            hist = trials[(trials.strategy == s.id) & (trials.ticker == t)]
            if hist.empty:
                continue
            call = s.side == "Bull call"
            legs = s.legs()[int(hist.iloc[-1].leg)]
            step = strike_step(s0)
            k1 = round(s0 * (1 + legs[0]) / step) * step
            k2 = round(s0 * (1 + legs[1]) / step) * step
            if k1 == k2:
                k2 = k1 + (step if call else -step)
            debit = spreads.spread_debit(s0, k1, k2, iv, call, slope, s.dte) * (1 + spreads.ENTRY_SLIP)
            width = abs(k2 - k1)
            d = broker.order(t, "buy", 1, round(debit * 100, 2), s.id)
            n, wins = int(hist.n_trades.sum()), int(hist.n_winners.sum())
            ideas.append({
                "ticker": t, "strategy": s.name, "strategy_id": s.id, "opened": f"{df.index[-1]:%Y-%m-%d}", "side": s.side, "spot": s0, "long": k1, "short": k2,
                "expiry": next_expiry(df.index[-1].date(), s.dte).isoformat(), "iv": iv,
                "debit": debit * 100, "max_profit": (width - debit) * 100,
                "breakeven": k1 + debit if call else k1 - debit,
                "hist_trades": n, "hist_hit": wins / n if n else 0.0,
                "hist_ret": float((hist.ret * hist.n_trades).sum() / n) if n else 0.0,
                "earnings_risk": bool(filings.get(t, {}).get("earnings_in_window")),
                "verdict": d.verdict, "allowed": d.allowed, "reason": d.reason})
            log.add("Spreads", t, f"{s.name}: {s.side.lower()} {k1:g}/{k2:g}, modelled cost ${debit * 100:,.0f} "
                                  f"for up to ${(width - debit) * 100:,.0f}. Past record on {t}: {wins}/{n} trades profitable, "
                                  f"{ideas[-1]['hist_ret']:+.1%} average.", "info")
            if d.verdict == ledger.AVOID:
                log.add("Gate", t, f"REFUSED {s.name}: {d.reason} No paper trade either.", "bad")
            else:
                log.add("Gate", t, f"{'APPROVED' if d.allowed else 'PAPER TRIAL ONLY'} {s.name}: {d.reason}",
                        "good" if d.allowed else "warn")
    return ideas


def run(trials: pd.DataFrame, book: dict, now: dt.datetime | None = None, px: dict | None = None,
        vol_index: dict | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    log = Log(now)
    px = px or price_agent(log)
    tech = technical_agent(log, px)
    news = news_agent(log)
    fil = filings_agent(log, now.date())
    rates = rates_agent(log)
    ideas = spread_agent(log, px, trials, book, fil, vol_index or {})
    return {"time": now.strftime("%Y-%m-%d %H:%M UTC"), "log": log.rows, "px": px, "technicals": tech, "news": news,
            "filings": fil, "rates": rates, "ideas": ideas,
            "last": {t: {"close": float(d.Close.iloc[-1]), "date": f"{d.index[-1]:%Y-%m-%d}",
                         "d1": float(d.Close.iloc[-1] / d.Close.iloc[-2] - 1)} for t, d in px.items()}}
