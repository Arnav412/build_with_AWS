"""Full pipeline: data -> features -> tune/compare -> backtest -> export for Lambda."""
import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from trading_bot import backtest, data, features, model
from trading_bot.universe import BENCHMARK, SECTORS

ROOT = Path(__file__).resolve().parent


def plot_cumulative(returns: pd.DataFrame, path: Path) -> None:
    growth = (1 + returns).cumprod() - 1
    fig, ax = plt.subplots(figsize=(11, 6))
    for name in growth:
        dashed = name in (BENCHMARK, "All 50, equal weight")
        ax.plot(growth.index, growth[name] * 100, label=name, linestyle="--" if dashed else "-")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title("Cumulative return on the holdout period (after 10 bps trading cost)")
    ax.set_ylabel("Return (%)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-download market data")
    parser.add_argument("--with-fundamentals", action="store_true",
                        help="train on today's fundamentals too (look-ahead bias in evaluation)")
    parser.add_argument("--model", choices=["random-forest", "logistic", "auto"],
                        default="random-forest",
                        help="model to deploy; auto picks the best cross-validation F1")
    args = parser.parse_args()
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    prices = data.load_prices(refresh=args.refresh)
    fundamentals = data.load_fundamentals(refresh=args.refresh)
    benchmark = prices[prices["ticker"] == BENCHMARK]
    df = features.build_features(prices[prices["ticker"] != BENCHMARK])
    columns = list(features.PRICE_FEATURES)
    if args.with_fundamentals:
        df = features.add_fundamentals(df, fundamentals)
        columns += features.FUNDAMENTAL_FEATURES

    labelled = df.dropna(subset=["label"])
    train, test = model.time_split(labelled)
    print(f"Train {len(train):,} rows to {train.date.max():%Y-%m-%d}; "
          f"test {len(test):,} rows from {test.date.min():%Y-%m-%d}")

    results, fitted, chosen = {}, {}, {}
    for name in model.CANDIDATES:
        params, cv_f1 = model.tune(name, train, columns)
        fitted[name] = model.make_model(name, params).fit(train[columns], train["label"])
        chosen[name] = params
        results[name] = {"cv_f1": cv_f1,
                         **model.evaluate(test["label"], fitted[name].predict(test[columns]))}
    majority = train["label"].mode()[0]
    results[f"Baseline (always {majority})"] = model.evaluate(test["label"], [majority] * len(test))

    table = pd.DataFrame(results).T
    table.to_csv(reports / "model_comparison.csv", index_label="model")
    print("\nHoldout metrics (macro averaged):\n" + table.round(4).to_string())

    # "auto" selects on training-period cross-validation, never on the holdout.
    best = {"random-forest": "Random Forest", "logistic": "Logistic Regression",
            "auto": max(chosen, key=lambda n: results[n]["cv_f1"])}[args.model]
    print(f"\nSelected model: {best} {chosen[best]}")

    winner = fitted[best]
    returns = backtest.backtest(test, winner.predict_proba(test[columns]),
                                winner.classes_.tolist(), benchmark)
    summary = backtest.summarize(returns)
    returns.to_csv(reports / "backtest_returns.csv")
    summary.to_csv(reports / "backtest_summary.csv", index_label="strategy")
    plot_cumulative(returns, reports / "cumulative_returns.png")
    print("\nBacktest:\n" + summary.round(3).to_string())

    # Deployed model: same settings, refit on every labelled row.
    final = model.make_model(best, chosen[best]).fit(labelled[columns], labelled["label"])
    artifact = model.export_model(final, columns)
    latest = df.groupby("ticker").tail(1)
    artifact["model_name"] = best
    artifact["trained_on"] = date.today().isoformat()
    artifact["as_of"] = f"{latest['date'].max():%Y-%m-%d}"
    stocks = []
    for _, row in latest.iterrows():
        info = fundamentals.loc[row["ticker"]]
        stocks.append({
            "ticker": row["ticker"], "sector": SECTORS[row["ticker"]],
            "close": round(float(row["close"]), 2),
            "volatility": float(row["volatility_60d"]),
            "features": {c: float(row[c]) for c in columns},
            "fundamentals": {k: (None if pd.isna(v) else float(v)) for k, v in info.items()},
        })
    artifact["stocks"] = stocks
    out = ROOT / "lambda_fn" / "model.json"
    out.write_text(json.dumps(artifact, separators=(",", ":"), allow_nan=False))
    print(f"\nWrote {out} ({out.stat().st_size / 1e6:.1f} MB), data as of {artifact['as_of']}")


if __name__ == "__main__":
    main()
