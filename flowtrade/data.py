"""Price loading and validation."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

PRICES = pathlib.Path(__file__).resolve().parents[1] / "data" / "prices"


def load(ticker: str, root: pathlib.Path = PRICES) -> pd.DataFrame:
    df = pd.read_csv(root / f"{ticker}.csv", parse_dates=["Date"])
    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
    df = df.drop_duplicates("Date").sort_values("Date").set_index("Date")
    return df


def validate(df: pd.DataFrame) -> dict:
    """Count data problems. Rows with unusable prices are reported, not hidden."""
    px = df[["Open", "High", "Low", "Close"]]
    bad_price = int(((px <= 0) | px.isna()).any(axis=1).sum())
    eps = 1e-9
    bad_range = int(((df.High + eps < px.max(axis=1)) | (df.Low - eps > px.min(axis=1))).sum())
    ret = df.Close.pct_change()
    gaps = df.index.to_series().diff().dt.days
    return {
        "bars": int(len(df)),
        "start": df.index[0].strftime("%Y-%m-%d"),
        "end": df.index[-1].strftime("%Y-%m-%d"),
        "bad_price_rows": bad_price,
        "bad_range_rows": bad_range,
        "moves_over_50pct": int((ret.abs() > 0.5).sum()),
        "gaps_over_7d": int((gaps > 7).sum()),
        "zero_volume_rows": int((df.Volume <= 0).sum()),
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    px = df[["Open", "High", "Low", "Close"]]
    ok = ~((px <= 0) | px.isna()).any(axis=1)
    return df[ok]


def universe(root: pathlib.Path = PRICES) -> list[str]:
    return sorted(p.stem for p in root.glob("*.csv"))
