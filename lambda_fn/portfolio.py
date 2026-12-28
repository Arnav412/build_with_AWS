"""Equal-weight portfolios per risk profile. Shared by Lambda and the backtest."""

PROFILES = {
    # risk third of the universe (0 = calmest), holdings, max names per sector
    "Low": {"bucket": 0, "size": 8, "per_sector": 2},
    "Medium": {"bucket": 1, "size": 8, "per_sector": 3},
    "High": {"bucket": 2, "size": 8, "per_sector": 4},
}
MIN_HOLDINGS = 5  # with fewer Buys than this, the remainder stays in cash


def build_portfolio(stocks: list[dict], profile: str) -> dict:
    """stocks: [{ticker, sector, volatility, signal, p_buy}, ...]"""
    rules = PROFILES[profile]
    by_risk = sorted(stocks, key=lambda s: (s["volatility"], s["ticker"]))
    third = len(by_risk) / 3
    start, end = round(rules["bucket"] * third), round((rules["bucket"] + 1) * third)

    picks, per_sector = [], {}
    buys = [s for s in by_risk[start:end] if s["signal"] == "Buy"]
    for stock in sorted(buys, key=lambda s: (-s["p_buy"], s["ticker"])):
        if per_sector.get(stock["sector"], 0) >= rules["per_sector"]:
            continue
        per_sector[stock["sector"]] = per_sector.get(stock["sector"], 0) + 1
        picks.append(stock)
        if len(picks) == rules["size"]:
            break

    weight = 1 / max(len(picks), MIN_HOLDINGS)
    holdings = [{**s, "weight": weight} for s in picks]
    return {"profile": profile, "holdings": holdings,
            "cash": max(0.0, 1 - weight * len(holdings))}
