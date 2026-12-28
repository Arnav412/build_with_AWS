"""Feature engineering and Buy/Hold/Sell labelling."""
import numpy as np
import pandas as pd

HORIZON = 5        # trading days the signal looks ahead
THRESHOLD = 0.02   # move needed to call Buy or Sell
LABELS = ["Sell", "Hold", "Buy"]

PRICE_FEATURES = [
    "daily_return", "volume_change", "sma10_ratio", "sma50_ratio", "sma10_sma50",
    "return_5d", "return_20d", "volatility_20d", "rsi_14",
]
FUNDAMENTAL_FEATURES = ["pe_ratio", "log_market_cap", "dividend_yield", "price_to_book"]


def _one_ticker(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    close = g["close"].ffill(limit=5)
    volume = g["volume"].replace(0, np.nan).ffill(limit=5)
    sma10, sma50 = close.rolling(10).mean(), close.rolling(50).mean()
    g["daily_return"] = close.pct_change(fill_method=None)
    g["volume_change"] = volume.pct_change(fill_method=None).clip(-1, 5)
    g["sma10_ratio"] = close / sma10 - 1
    g["sma50_ratio"] = close / sma50 - 1
    g["sma10_sma50"] = sma10 / sma50 - 1
    g["return_5d"] = close.pct_change(5, fill_method=None)
    g["return_20d"] = close.pct_change(20, fill_method=None)
    g["volatility_20d"] = g["daily_return"].rolling(20).std()
    g["volatility_60d"] = g["daily_return"].rolling(60).std()  # used for risk buckets
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    g["rsi_14"] = (gain / (gain + loss)).fillna(0.5)
    g["forward_return"] = close.shift(-HORIZON) / close - 1
    # Backtest holding return: enter one day after the signal, hold HORIZON days.
    g["trade_return"] = close.shift(-HORIZON - 1) / close.shift(-1) - 1
    return g


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    frames = [_one_ticker(g) for _, g in prices.groupby("ticker", sort=True)]
    df = pd.concat(frames, ignore_index=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=PRICE_FEATURES + ["volatility_60d"])
    label = pd.Series("Hold", index=df.index)
    label[df["forward_return"] > THRESHOLD] = "Buy"
    label[df["forward_return"] < -THRESHOLD] = "Sell"
    # The newest rows have no future yet, so they get no label.
    df["label"] = label.where(df["forward_return"].notna())
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def add_fundamentals(df: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    f = fundamentals.copy()
    f["log_market_cap"] = np.log(f["market_cap"])
    f = f.fillna({"dividend_yield": 0.0})
    f = f.fillna(f.median(numeric_only=True))
    last_close = df.sort_values("date").groupby("ticker")["close"].last()
    f["price_to_book"] = (last_close / f["book_value"]).clip(-100, 100)
    f["price_to_book"] = f["price_to_book"].fillna(f["price_to_book"].median())
    return df.join(f[FUNDAMENTAL_FEATURES], on="ticker")
