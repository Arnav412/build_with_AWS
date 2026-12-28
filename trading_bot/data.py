"""Download and cache OHLCV history and fundamentals from Yahoo Finance."""
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from .universe import BENCHMARK, TICKERS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FUNDAMENTALS = {
    "pe_ratio": "trailingPE",
    "market_cap": "marketCap",
    "dividend_yield": "dividendYield",  # percent, e.g. 0.31 means 0.31%
    "book_value": "bookValue",          # per share
}


def load_prices(years: int = 10, refresh: bool = False) -> pd.DataFrame:
    """Long table: date, ticker, open, high, low, close, volume (split/dividend adjusted)."""
    path = DATA_DIR / "prices.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date"])
    symbols = TICKERS + [BENCHMARK]
    raw = yf.download(symbols, period=f"{years}y", auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data")
    long = raw.stack(level="Ticker", future_stack=True).reset_index()
    long.columns = [str(c).lower() for c in long.columns]
    long = long.dropna(subset=["close"]).sort_values(["ticker", "date"])
    missing = set(symbols) - set(long["ticker"])
    if missing:
        raise RuntimeError(f"No price data for: {sorted(missing)}")
    DATA_DIR.mkdir(exist_ok=True)
    long.to_csv(path, index=False)
    return long.reset_index(drop=True)


def load_fundamentals(refresh: bool = False) -> pd.DataFrame:
    """One row per ticker. These are *current* values only."""
    path = DATA_DIR / "fundamentals.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="ticker")
    rows = []
    for ticker in TICKERS:
        info = {}
        for attempt in range(3):
            try:
                info = yf.Ticker(ticker).info
                break
            except Exception as exc:  # yfinance raises many unrelated types
                print(f"  fundamentals {ticker}: {exc} (attempt {attempt + 1})")
                time.sleep(2 * (attempt + 1))
        rows.append({"ticker": ticker, **{k: info.get(v) for k, v in FUNDAMENTALS.items()}})
    frame = pd.DataFrame(rows).set_index("ticker").apply(pd.to_numeric, errors="coerce")
    DATA_DIR.mkdir(exist_ok=True)
    frame.to_csv(path)
    return frame
