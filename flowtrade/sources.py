"""Free public data sources. Read-only. Responses are cached under data/cache/.

Working from the build environment: Yahoo Finance (prices, headlines, option
chains when offered), SEC EDGAR (filings), BBC (business news), FRED (rates).
"""
from __future__ import annotations

import datetime as dt
import email.utils
import json
import os
import pathlib
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

CACHE = pathlib.Path(__file__).resolve().parents[1] / "data" / "cache"
# SEC asks automated clients to identify themselves. Set FLOWTRADE_UA to your own contact string.
UA = os.environ.get("FLOWTRADE_UA", "FlowTrade-Research/0.1 admin@flowtrade.invalid")
CIK = {"AAPL": 320193, "MSFT": 789019, "NVDA": 1045810, "AMZN": 1018724, "GOOGL": 1652044,
       "META": 1326801, "TSLA": 1318605}


def fetch(url: str, name: str, max_age_h: float = 6.0, retries: int = 3) -> bytes:
    """GET with an on-disk cache. Falls back to a stale copy if the source refuses;
    raises only when there is nothing cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if path.exists() and time.time() - path.stat().st_mtime < max_age_h * 3600:
        return path.read_bytes()
    err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
            path.write_bytes(body)
            return body
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1.5 * (i + 1))
    if path.exists():        # the source refused (rate limit, outage): use the last good copy
        return path.read_bytes()
    raise RuntimeError(f"{url.split('?')[0]}: {err}")


def prices(ticker: str, max_age_h: float = 0.2) -> pd.DataFrame:
    """Full daily history, adjusted for splits and dividends. During market hours
    the last row is the session so far; `df.attrs["asof"]` gives its time (UTC)."""
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
           "?period1=0&period2=9999999999&interval=1d&events=div%2Csplit")
    r = json.loads(fetch(url, f"px_{ticker}.json", max_age_h))["chart"]["result"][0]
    q, adj = r["indicators"]["quote"][0], r["indicators"]["adjclose"][0]["adjclose"]
    idx = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(
        r["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize()
    df = pd.DataFrame({"Open": q["open"], "High": q["high"], "Low": q["low"], "Close": q["close"],
                       "Volume": q["volume"], "Adj": adj}, index=idx).dropna()
    k = df.Adj / df.Close
    for c in ("Open", "High", "Low", "Close"):
        df[c] = df[c] * k
    df = df.drop(columns="Adj")
    df = df[~df.index.duplicated(keep="last")]
    df.attrs["asof"] = pd.to_datetime(r["meta"].get("regularMarketTime", r["timestamp"][-1]), unit="s").strftime("%Y-%m-%d %H:%M UTC")
    return df


def vol_indices() -> dict:
    """Real implied-volatility indices: VIX for SPY, VXN for QQQ (as decimals)."""
    return {"SPY": prices("%5EVIX").Close / 100, "QQQ": prices("%5EVXN").Close / 100}


def _rss(body: bytes, source: str, limit: int) -> list[dict]:
    out = []
    for it in ET.fromstring(body).iter("item"):
        when = it.findtext("pubDate") or ""
        try:
            when = email.utils.parsedate_to_datetime(when).astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
        except Exception:  # noqa: BLE001
            pass
        out.append({"source": source, "title": (it.findtext("title") or "").strip(),
                    "link": (it.findtext("link") or "").strip(), "time": when})
    return out[:limit]


def ticker_news(ticker: str, limit: int = 12) -> list[dict]:
    q = urllib.parse.urlencode({"s": ticker, "region": "US", "lang": "en-US"})
    return _rss(fetch(f"https://feeds.finance.yahoo.com/rss/2.0/headline?{q}", f"news_{ticker}.xml", 1),
                "Yahoo Finance", limit)


def market_news(limit: int = 20) -> list[dict]:
    return _rss(fetch("https://feeds.bbci.co.uk/news/business/rss.xml", "news_bbc.xml", 1), "BBC Business", limit)


def filings(ticker: str, limit: int = 400) -> list[dict]:
    """Recent SEC filings, newest first."""
    if ticker not in CIK:
        return []
    d = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{CIK[ticker]:010d}.json", f"sec_{ticker}.json", 12))
    r = d["filings"]["recent"]
    return [{"date": r["filingDate"][i], "form": r["form"][i], "items": r["items"][i],
             "desc": r["primaryDocDescription"][i]} for i in range(min(limit, len(r["form"])))]


def treasury_10y() -> pd.Series:
    body = fetch("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10", "fred_dgs10.csv", 24)
    s = pd.read_csv(pd.io.common.BytesIO(body), index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def fred(series: str) -> pd.Series:
    """Any daily or weekly series from the Federal Reserve's public data site."""
    body = fetch(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", f"fred_{series}.csv", 24)
    s = pd.read_csv(pd.io.common.BytesIO(body), index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def world() -> dict:
    """News and economic background, each a dated series: newspaper-based policy uncertainty,
    the yield curve, oil, the dollar, the Fed's target rate and the 10-year yield."""
    return {"news": fred("USEPUINDXD"), "curve": fred("T10Y2Y"), "oil": fred("DCOILWTICO"), "dollar": fred("DTWEXBGS"),
            "fed": pd.concat([fred("DFEDTAR"), fred("DFEDTARU")]), "y10": fred("DGS10")}


def option_chain(ticker: str) -> dict | None:
    """Live option chain if the source offers it without a login; else None."""
    try:
        d = json.loads(fetch(f"https://query1.finance.yahoo.com/v7/finance/options/{ticker}", f"opt_{ticker}.json", 1, 1))
        return d["optionChain"]["result"][0]
    except Exception:  # noqa: BLE001
        return None
