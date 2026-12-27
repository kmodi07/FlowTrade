"""Download the pinned daily price snapshot into data/prices/.

Source: github.com/eshaanmattoo/us_stocks (Yahoo Finance daily bars, split and
dividend adjusted). The commit is pinned so every run sees identical data.
"""
import pathlib
import sys
import urllib.request

COMMIT = "2c813eb66dadc77b1572901acca3a6316ca1e700"
BASE = f"https://raw.githubusercontent.com/eshaanmattoo/us_stocks/{COMMIT}"
NASDAQ = ("AAPL ADBE AMAT AMGN AMZN AVGO CSCO CTAS CTSH DLTR EBAY FAST GILD GOOGL IDXX INTU "
          "ISRG KLAC LRCX MCHP META MSFT NFLX NTAP NVDA ORLY PAYX QCOM REGN ROST SBUX TROW "
          "TSLA VRTX").split()
NYSE = "A AA ALLE AWK BLK GS MA ORCL PFG UPS XYL ZTS".split()


def main() -> int:
    out = pathlib.Path(__file__).resolve().parents[1] / "data" / "prices"
    out.mkdir(parents=True, exist_ok=True)
    for exch, tickers in (("nasdaq", NASDAQ), ("nyse", NYSE)):
        for t in tickers:
            dest = out / f"{t}.csv"
            if dest.exists():
                continue
            url = f"{BASE}/{exch}/{t}/{t}.csv"
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    dest.write_bytes(r.read())
                print("ok  ", t)
            except Exception as e:  # report and continue; the loader lists what is present
                print("FAIL", t, e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
