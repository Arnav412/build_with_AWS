# AI trading bot with portfolio optimization

Predicts **Buy / Hold / Sell** for 50 large US companies, builds Low / Medium / High risk
portfolios from the Buy signals, and serves them through AWS Lex + Lambda and a Streamlit app.

**Educational project, not financial advice. It places no orders.**

```
User -> Streamlit -> AWS Lex -> AWS Lambda -> ML model -> Portfolio optimizer -> Portfolio
```

## Run it locally (Windows PowerShell)

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
```
```powershell
.venv\Scripts\python train.py --refresh
```
```powershell
.venv\Scripts\python bot.py
```
```powershell
.venv\Scripts\python -m streamlit run app/streamlit_app.py
```
```powershell
.venv\Scripts\python -m pytest
```

Without AWS settings the app's chat runs locally: simple keyword matching stands in for Lex
and calls the same Lambda handler. Deploying to AWS: [DEPLOYMENT.md](DEPLOYMENT.md).

## Layout

| Path | What it is |
|---|---|
| `trading_bot/` | data download, features, models, backtest |
| `train.py` | full pipeline; writes `reports/` and `lambda_fn/model.json` |
| `bot.py` | command-line trading bot: signals and portfolios |
| `lambda_fn/` | Lambda handler, dependency-free inference, portfolio rules |
| `infra/template.yaml` | CloudFormation: Lambda, Lex V2 bot, alias, permissions |
| `app/streamlit_app.py` | web interface |
| `notebooks/trading_bot.ipynb` | walkthrough with outputs |
| `reports/` | model comparison, backtest tables, cumulative return plot |

## Method

- **Data:** 10 years of adjusted daily OHLCV from Yahoo Finance, plus P/E, market cap,
  dividend yield and book value.
- **Features:** daily return, volume change, price vs SMA10 and SMA50, SMA10 vs SMA50,
  5 and 20 day returns, 20 day volatility, RSI.
- **Label:** Buy if the next 5 trading days return more than +2%, Sell if less than -2%,
  otherwise Hold.
- **Evaluation:** last two years held out, 5-day purge gap, walk-forward tuning inside training.
- **Deployed model:** Random Forest (`--model logistic` or `--model auto` to change), refit
  on all labelled data after evaluation.
- **Portfolios:** the universe is split into thirds by 60-day volatility. Each profile takes
  up to 8 Buy signals from its third, ranked by Buy probability, equally weighted, with a
  sector cap. With fewer than 5 Buys each gets 20% and the rest stays in cash.

## Results (data to 2026-12-24)

| Model | Accuracy | Precision | Recall | F1 | Walk-forward F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.412 | 0.392 | 0.393 | 0.391 | 0.389 |
| Random Forest | 0.392 | 0.392 | 0.388 | 0.387 | 0.387 |
| Always "Hold" | 0.409 | 0.136 | 0.333 | 0.194 | |

| Strategy (holdout, 10 bps cost) | Total return | Sharpe | Max drawdown |
|---|---|---|---|
| Low risk | 3.0% | 0.19 | -8.1% |
| Medium risk | 37.8% | 1.05 | -15.2% |
| High risk | 22.2% | 0.49 | -24.1% |
| All 50, equal weight | 35.9% | 1.12 | -15.7% |
| SPY | 23.3% | 0.72 | -17.0% |

**This is not evidence of a profitable strategy.**

- The models are barely better than chance, and Logistic Regression scores slightly above
  Random Forest. Random Forest is used because the project brief specifies it.
- No profile beats holding all 50 stocks on a risk-adjusted (Sharpe) basis.
- Results swing widely with small changes: Medium risk returned -2.3% with a forest that also used
  fundamentals, against 37.8% without them.
- The 50 stocks were picked with hindsight (survivorship bias), which flatters every row
  except SPY.

## Fundamentals

Yahoo only provides *current* fundamentals. Training on them over past dates leaks future
information, so by default they are shown in the app but not used by the model.
`train.py --with-fundamentals` includes them; its evaluation is then optimistic by
construction. Point-in-time fundamentals from a paid source would fix this.

## Other limits

- The data is a snapshot. Rerun `train.py --refresh` and redeploy to update it; answers warn
  when the data is over 7 days old.
- The list of companies is fixed in `trading_bot/universe.py`.
