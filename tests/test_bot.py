import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from lambda_fn import handler
from lambda_fn.inference import predict_proba
from lambda_fn.portfolio import MIN_HOLDINGS, PROFILES, build_portfolio
from trading_bot import features, model


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=200)
    frames = []
    for ticker in ["AAA", "BBB", "CCC"]:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(dates))))
        frames.append(pd.DataFrame({"date": dates, "ticker": ticker, "close": close,
                                    "volume": rng.integers(1000, 5000, len(dates))}))
    return pd.concat(frames, ignore_index=True)


def test_features_do_not_look_ahead(prices):
    cutoff = prices["date"].unique()[150]
    full = features.build_features(prices)
    past = features.build_features(prices[prices["date"] <= cutoff])
    columns = features.PRICE_FEATURES + ["volatility_60d"]
    pd.testing.assert_frame_equal(
        full[full["date"] <= cutoff][columns].reset_index(drop=True),
        past[columns].reset_index(drop=True))


def test_labels_and_unlabelled_tail(prices):
    df = features.build_features(prices)
    known = df.dropna(subset=["label"])
    assert (known.loc[known.forward_return > features.THRESHOLD, "label"] == "Buy").all()
    assert (known.loc[known.forward_return < -features.THRESHOLD, "label"] == "Sell").all()
    assert df.groupby("ticker").tail(features.HORIZON)["label"].isna().all()


def test_time_split_has_purge_gap(prices):
    df = features.build_features(prices)
    train, test = model.time_split(df, test_days=40)
    dates = np.sort(df["date"].unique())
    gap = np.searchsorted(dates, test.date.min()) - np.searchsorted(dates, train.date.max()) - 1
    assert gap == features.HORIZON


@pytest.mark.parametrize("name,params", [
    ("Random Forest", {"max_depth": 4, "min_samples_leaf": 5}),
    ("Logistic Regression", {"alpha": 1.0}),
])
def test_exported_model_matches_sklearn(prices, name, params):
    df = features.build_features(prices).dropna(subset=["label"])
    columns = features.PRICE_FEATURES
    fitted = model.make_model(name, params).fit(df[columns], df["label"])
    exported = json.loads(json.dumps(model.export_model(fitted, columns)))
    expected = fitted.predict_proba(df[columns])
    got = [[predict_proba(exported, row)[c] for c in exported["classes"]]
           for row in df[columns].to_dict("records")]
    np.testing.assert_allclose(got, expected, atol=1e-5)


def stock(i, signal="Buy", sector=None):
    return {"ticker": f"T{i:02}", "sector": sector or f"S{i}", "volatility": i / 1000,
            "signal": signal, "p_buy": 0.5}


def test_risk_profiles_are_disjoint_and_ordered():
    stocks = [stock(i) for i in range(30)]
    books = [build_portfolio(stocks, p)["holdings"] for p in PROFILES]
    vols = [[h["volatility"] for h in b] for b in books]
    assert max(vols[0]) < min(vols[1]) and max(vols[1]) < min(vols[2])
    for book in books:
        assert len({h["weight"] for h in book}) == 1
        assert sum(h["weight"] for h in book) == pytest.approx(1)


def test_few_buys_leaves_cash_and_sector_cap():
    stocks = [stock(i, "Buy" if i < 2 else "Sell") for i in range(30)]
    result = build_portfolio(stocks, "Low")
    assert result["cash"] == pytest.approx(1 - 2 / MIN_HOLDINGS)
    capped = build_portfolio([stock(i, sector="Tech") for i in range(30)], "Low")
    assert len(capped["holdings"]) == PROFILES["Low"]["per_sector"]
    assert build_portfolio([stock(i, "Hold") for i in range(30)], "High")["cash"] == 1


def lex_event(value=None, name="GetPortfolio"):
    slots = {"RiskProfile": {"value": {"interpretedValue": value}} if value else None}
    return {"sessionState": {"intent": {"name": name, "slots": slots}}}


def test_lex_elicits_missing_risk():
    reply = handler.lambda_handler(lex_event())
    assert reply["sessionState"]["dialogAction"] == {"type": "ElicitSlot",
                                                     "slotToElicit": "RiskProfile"}


@pytest.mark.parametrize("profile", list(PROFILES))
def test_lex_fulfills_from_committed_model(profile):
    reply = handler.lambda_handler(lex_event(profile))
    assert reply["sessionState"]["intent"]["state"] == "Fulfilled"
    assert handler.DISCLAIMER in reply["messages"][0]["content"]


def test_fallback_direct_invoke_and_staleness():
    fallback = handler.lambda_handler(lex_event(name="FallbackIntent"))
    assert fallback["sessionState"]["intent"]["state"] == "Failed"
    assert "error" in handler.lambda_handler({"risk_profile": "extreme"})
    assert handler.lambda_handler({"risk_profile": "low"})["profile"] == "Low"
    assert handler.recommend("Low", today=date(2099, 1, 1))["stale"]
