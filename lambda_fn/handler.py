"""Lambda entry point: Lex V2 fulfillment, also invocable directly with {"risk_profile": ...}."""
import json
from datetime import date
from functools import lru_cache
from pathlib import Path

try:  # in Lambda the files sit at the root of the zip
    from inference import predict_proba
    from portfolio import PROFILES, build_portfolio
except ImportError:  # locally they are the lambda_fn package
    from .inference import predict_proba
    from .portfolio import PROFILES, build_portfolio

MODEL_PATH = Path(__file__).with_name("model.json")
STALE_DAYS = 7
DISCLAIMER = "Educational project, not financial advice."
ASK = "Which risk level would you like: Low, Medium or High?"


@lru_cache(maxsize=1)
def load_model() -> dict:
    return json.loads(MODEL_PATH.read_text())


@lru_cache(maxsize=1)
def score_stocks() -> list[dict]:
    model = load_model()
    scored = []
    for stock in model["stocks"]:
        proba = predict_proba(model, stock["features"])
        scored.append({
            "ticker": stock["ticker"], "sector": stock["sector"], "close": stock["close"],
            "volatility": stock["volatility"], "fundamentals": stock["fundamentals"],
            "signal": max(proba, key=proba.get),
            "p_buy": proba["Buy"], "p_hold": proba["Hold"], "p_sell": proba["Sell"],
        })
    return scored


def recommend(profile: str, today: date | None = None) -> dict:
    result = build_portfolio(score_stocks(), profile)
    result["as_of"] = load_model()["as_of"]
    age = ((today or date.today()) - date.fromisoformat(result["as_of"])).days
    result["stale"] = age > STALE_DAYS
    return result


def format_message(result: dict) -> str:
    if result["holdings"]:
        lines = [f"{result['profile']}-risk portfolio (prices as of {result['as_of']}):"]
        lines += [f"- {h['ticker']}: {h['weight']:.1%} ({h['sector']})" for h in result["holdings"]]
        if result["cash"] > 1e-9:
            lines.append(f"- Cash: {result['cash']:.1%}")
    else:
        lines = [f"No {result['profile']}-risk stock has a Buy signal as of {result['as_of']}, "
                 "so the suggestion is to stay in cash."]
    if result["stale"]:
        lines.append("Warning: this data is more than a week old.")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def _slot(intent: dict, name: str) -> str | None:
    value = ((intent.get("slots") or {}).get(name) or {}).get("value") or {}
    return value.get("interpretedValue")


def _lex_reply(event: dict, action: dict, state: str, message: str) -> dict:
    session = event.get("sessionState") or {}
    intent = {**session.get("intent", {}), "state": state}
    return {
        "sessionState": {"sessionAttributes": session.get("sessionAttributes") or {},
                         "dialogAction": action, "intent": intent},
        "messages": [{"contentType": "PlainText", "content": message}],
    }


def lambda_handler(event: dict, context=None) -> dict:
    if "sessionState" not in event:  # direct invocation
        profile = str(event.get("risk_profile", "")).capitalize()
        if profile not in PROFILES:
            return {"error": f"risk_profile must be one of {list(PROFILES)}"}
        return recommend(profile)

    intent = event["sessionState"]["intent"]
    if intent["name"] != "GetPortfolio":
        return _lex_reply(event, {"type": "Close"}, "Failed",
                          "I can build a stock portfolio for you. Say 'recommend a portfolio'.")
    profile = str(_slot(intent, "RiskProfile") or "").capitalize()
    if profile not in PROFILES:
        return _lex_reply(event, {"type": "ElicitSlot", "slotToElicit": "RiskProfile"},
                          "InProgress", ASK)
    return _lex_reply(event, {"type": "Close"}, "Fulfilled", format_message(recommend(profile)))
