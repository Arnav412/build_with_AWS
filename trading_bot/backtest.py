"""Walk the holdout period, rebalancing every HORIZON days."""
import numpy as np
import pandas as pd

from lambda_fn.portfolio import PROFILES, build_portfolio

from .features import HORIZON
from .universe import BENCHMARK, SECTORS

COST = 0.001  # 10 bps per unit of turnover


def backtest(test: pd.DataFrame, proba: np.ndarray, classes: list[str],
             benchmark: pd.DataFrame) -> pd.DataFrame:
    """Period returns per strategy, indexed by signal date.

    `test` holds the holdout rows (with trade_return) and `proba` their
    class probabilities, in the same order.
    """
    frame = test.reset_index(drop=True).copy()
    frame["signal"] = np.asarray(classes)[proba.argmax(axis=1)]
    frame["p_buy"] = proba[:, classes.index("Buy")]
    frame = frame.dropna(subset=["trade_return"])
    spy = benchmark.set_index("date")["close"]
    spy_return = spy.shift(-HORIZON - 1) / spy.shift(-1) - 1

    previous = {p: {} for p in PROFILES}
    rows, index = [], []
    for date in np.sort(frame["date"].unique())[::HORIZON]:
        day = frame[frame["date"] == date]
        stocks = [{"ticker": r.ticker, "sector": SECTORS[r.ticker],
                   "volatility": r.volatility_60d, "signal": r.signal, "p_buy": r.p_buy}
                  for r in day.itertuples()]
        returns = dict(zip(day["ticker"], day["trade_return"]))
        row = {}
        for profile in PROFILES:
            weights = {h["ticker"]: h["weight"]
                       for h in build_portfolio(stocks, profile)["holdings"]}
            old = previous[profile]
            turnover = sum(abs(weights.get(t, 0) - old.get(t, 0)) for t in set(weights) | set(old))
            row[f"{profile} risk"] = sum(w * returns[t] for t, w in weights.items()) - COST * turnover
            previous[profile] = weights
        row["All 50, equal weight"] = day["trade_return"].mean()
        row[BENCHMARK] = spy_return.get(pd.Timestamp(date), np.nan)
        rows.append(row)
        index.append(pd.Timestamp(date))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index, name="date")).dropna()


def summarize(returns: pd.DataFrame) -> pd.DataFrame:
    per_year = 252 / HORIZON
    growth = (1 + returns).cumprod()
    peak = growth.cummax().clip(lower=1)
    return pd.DataFrame({
        "total_return": growth.iloc[-1] - 1,
        "annual_return": growth.iloc[-1] ** (per_year / len(returns)) - 1,
        "annual_volatility": returns.std() * np.sqrt(per_year),
        "sharpe": returns.mean() / returns.std() * np.sqrt(per_year),
        "max_drawdown": (growth / peak - 1).min(),
    })
