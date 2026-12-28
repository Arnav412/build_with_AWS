"""Streamlit UI. Chats through AWS Lex when configured, otherwise calls the handler locally."""
import os
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from lambda_fn.handler import DISCLAIMER, lambda_handler, load_model, recommend, score_stocks
from lambda_fn.portfolio import PROFILES

BOT_ID = os.getenv("LEX_BOT_ID")
ALIAS_ID = os.getenv("LEX_BOT_ALIAS_ID")


def ask_lex(text: str) -> str:
    import boto3

    reply = boto3.client("lexv2-runtime").recognize_text(
        botId=BOT_ID, botAliasId=ALIAS_ID, localeId="en_US",
        sessionId=st.session_state.session_id, text=text)
    return "\n\n".join(m["content"] for m in reply.get("messages", [])) or "(no reply)"


def ask_local(text: str) -> str:
    """Stand-in for Lex: keyword matching only, then the real Lambda handler."""
    words = {"Low": r"low|safe|conservative", "Medium": r"medium|moderate|balanced",
             "High": r"high|aggressive|risky"}
    profile = next((p for p, pat in words.items()
                    if re.search(rf"\b({pat})\b", text, re.IGNORECASE)), None)
    slots = {"RiskProfile": {"value": {"interpretedValue": profile}} if profile else None}
    event = {"sessionState": {"intent": {"name": "GetPortfolio", "slots": slots}}}
    return lambda_handler(event)["messages"][0]["content"]


st.set_page_config(page_title="AI Trading Bot", layout="wide")
st.title("AI Trading Bot")
model = load_model()
st.caption(f"{model['model_name']} · data as of {model['as_of']} · {DISCLAIMER}")
st.session_state.setdefault("session_id", uuid.uuid4().hex)
st.session_state.setdefault("history", [])

chat_tab, portfolio_tab, signals_tab, results_tab = st.tabs(
    ["Chat", "Portfolio", "Signals", "Performance"])

with chat_tab:
    st.caption("Connected to AWS Lex" if BOT_ID and ALIAS_ID
               else "Local mode: set LEX_BOT_ID and LEX_BOT_ALIAS_ID to use AWS Lex")
    with st.form("chat", clear_on_submit=True):
        text = st.text_input("Message", placeholder="Recommend a low risk portfolio")
        sent = st.form_submit_button("Send")
    if sent and text.strip():
        try:
            answer = ask_lex(text) if BOT_ID and ALIAS_ID else ask_local(text)
        except Exception as exc:  # show AWS credential/config errors in the page
            answer = f"Could not reach Lex: {exc}"
        st.session_state.history += [("user", text), ("assistant", answer)]
    for role, message in st.session_state.history:
        with st.chat_message(role):
            st.text(message)

with portfolio_tab:
    profile = st.radio("Risk profile", list(PROFILES), horizontal=True)
    result = recommend(profile)
    if result["stale"]:
        st.warning("The data is more than a week old. Run `python train.py --refresh`.")
    if result["holdings"]:
        table = pd.DataFrame(result["holdings"])[
            ["ticker", "sector", "weight", "p_buy", "volatility", "close"]]
        st.dataframe(table.style.format(
            {"weight": "{:.1%}", "p_buy": "{:.2f}", "volatility": "{:.2%}", "close": "{:.2f}"}),
            hide_index=True)
    else:
        st.info("No Buy signals in this risk group.")
    st.metric("Cash", f"{result['cash']:.0%}")

with signals_tab:
    signals = pd.DataFrame(score_stocks())
    fundamentals = pd.DataFrame(signals.pop("fundamentals").tolist())
    st.dataframe(pd.concat([signals, fundamentals], axis=1).sort_values("p_buy", ascending=False),
                 hide_index=True)

with results_tab:
    reports = ROOT / "reports"
    if (reports / "cumulative_returns.png").exists():
        st.image(str(reports / "cumulative_returns.png"))
        st.subheader("Backtest")
        st.dataframe(pd.read_csv(reports / "backtest_summary.csv"), hide_index=True)
        st.subheader("Model comparison (holdout)")
        st.dataframe(pd.read_csv(reports / "model_comparison.csv"), hide_index=True)
    else:
        st.info("Run `python train.py` to generate the reports.")
