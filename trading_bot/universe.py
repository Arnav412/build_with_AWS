"""The 50 large US companies the bot covers, with their sector.

This is a fixed snapshot of today's large caps, so backtests over it carry
survivorship bias (see README).
"""

_BY_SECTOR = {
    "Technology": "AAPL MSFT NVDA AVGO ORCL CRM AMD CSCO ACN ADBE IBM QCOM TXN INTU AMAT PLTR",
    "Communication": "GOOGL META NFLX DIS VZ",
    "Consumer Discretionary": "AMZN TSLA HD MCD",
    "Consumer Staples": "COST WMT PG KO PEP PM",
    "Financials": "BRK-B JPM V MA BAC WFC GS",
    "Health Care": "LLY UNH JNJ ABBV TMO MRK ABT",
    "Energy": "XOM CVX",
    "Materials": "LIN",
    "Industrials": "GE CAT",
}

SECTORS = {t: sector for sector, names in _BY_SECTOR.items() for t in names.split()}
TICKERS = sorted(SECTORS)
BENCHMARK = "SPY"
