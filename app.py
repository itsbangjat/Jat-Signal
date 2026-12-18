from datetime import datetime, timedelta, timezone
from urllib.parse import quote
import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import streamlit.components.v1 as components
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf

# Malaysia Timezone (UTC+8)
MYT = timezone(timedelta(hours=8))

st.set_page_config(
    page_title="Apex Ai Signal Pro [BETA]",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- Asset & Risk Configuration ---
ASSETS = {
    "GOLD": {
        "label": "Gold (XAU)",
        "ticker": "GC=F",
        "tv_symbol": "OANDA:XAUUSD",
        "news_query": "gold price XAUUSD Fed interest rates",
        "accent": "#fbbf24",
        "unit_label": "oz",
        "icon": "🥇",
    },
    "BITCOIN": {
        "label": "Bitcoin (BTC)",
        "ticker": "BTC-USD",
        "tv_symbol": "BINANCE:BTCUSDT",
        "news_query": "bitcoin BTC price crypto market",
        "accent": "#f97316",
        "unit_label": "BTC",
        "icon": "₿",
    },
    "OIL": {
        "label": "Crude Oil (WTI)",
        "ticker": "CL=F",
        "tv_symbol": "TVC:USOIL",
        "news_query": "crude oil WTI price OPEC supply",
        "accent": "#38bdf8",
        "unit_label": "bbl",
        "icon": "🛢️",
    },
}

RISK_PRESETS = {
    "Low": {"risk_pct": 0.5, "atr_mult": 1.8, "rr": 2.5, "conf": 58, "color": "#10b981"},
    "Mid": {"risk_pct": 1.0, "atr_mult": 1.5, "rr": 2.0, "conf": 54, "color": "#fbbf24"},
    "High": {"risk_pct": 2.5, "atr_mult": 1.0, "rr": 1.5, "conf": 51, "color": "#f43f5e"},
}


# --- Telegram Helpers ---
def get_telegram_credentials():
    token = ""
    chat_id = ""
    try:
        token = str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip()
        chat_id = str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
    except Exception:
        pass

    ui_token = st.session_state.get("tg_token_override", "").strip()
    ui_chat = st.session_state.get("tg_chat_override", "").strip()
    return (ui_token or token), (ui_chat or chat_id)


def send_telegram_alert(text: str, silent: bool = False):
    token, chat_id = get_telegram_credentials()
    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text[:4096],
        "parse_mode": "HTML",
        "disable_notification": silent,
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        data = resp.json() if resp.content else {}
        if resp.status_code == 200 and data.get("ok"):
            return True, "Sent to Telegram."
        return False, data.get("description", f"HTTP {resp.status_code}")
    except Exception as exc:
        return False, str(exc)


def format_signal_alert(asset_label, tf_str, risk_name, signal, conf, entry, sl, tp1, tp2, usd_myr, ts_myt):
    return (
        f"<b>⚡ Apex Ai Signal Pro [BETA] — NEW {signal}</b>\n"
        f"Asset: <b>{asset_label}</b> ({tf_str}) · <b>{risk_name} Risk</b>\n"
        f"Confidence: <code>{conf:.1f}%</code>\n"
        f"Entry: <code>${entry:,.2f}</code> (RM {entry * usd_myr:,.2f})\n"
        f"SL: <code>${sl:,.2f}</code> | TP1: <code>${tp1:,.2f}</code> \vert{} TP2: <code>${tp2:,.2f}</code>\n"
        f"Time: <code>{ts_myt} MYT</code>"
    )


# --- Polished Pro Terminal CSS + PWA Meta Tags ---
st.markdown(
    """
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
    <meta name="apple-mobile-web-app-title" content="Apex Ai Signal Pro [BETA]">
    <meta name="mobile-web-app-capable" content="yes">
    <meta name="theme-color" content="#05070d">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.14) 0%, transparent 42%),
                radial-gradient(circle at 88% 8%, rgba(251, 191, 36, 0.10) 0%, transparent 38%),
                linear-gradient(180deg, #070b14 0%, #04060c 100%);
            color: #e2e8f0;
            font-family: 'Inter', sans-serif;
        }
        .block-container {
            padding-top: 0.85rem;
            padding-left: 0.78rem;
            padding-right: 0.78rem;
            padding-bottom: 2.4rem;
        }
        .brand-title {
            font-family: 'Orbitron', sans-serif;
            font-size: 1.08rem;
            font-weight: 900;
            letter-spacing: 0.06em;
            color: #f8fafc;
        }
        .live-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.67rem;
            font-weight: 700;
            color: #10b981;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.45);
            padding: 3px 10px;
            border-radius: 999px;
            letter-spacing: 0.08em;
        }
        .pulse-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 10px #10b981;
            animation: pulse 1.2s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(0.85); opacity: 0.6; }
            50% { transform: scale(1.25); opacity: 1; }
            100% { transform: scale(0.85); opacity: 0.6; }
        }
        .stButton > button {
            width: 100%;
            min-height: 39px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #e2e8f0;
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 11px;
        }
        .stButton > button:hover {
            border-color: #38bdf8;
            color: #38bdf8;
        }
        .pro-card {
            background: linear-gradient(160deg, rgba(15, 23, 42, 0.88), rgba(8, 13, 25, 0.92));
            backdrop-filter: blur(14px);
            border-radius: 18px;
            padding: 16px;
            margin: 8px 0 12px 0;
            border: 1px solid rgba(148, 163, 184, 0.22);
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
            text-align: center;
        }
        .level-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 9px;
            margin-bottom: 10px;
        }
        .level-box {
            background: linear-gradient(180deg, rgba(13, 20, 36, 0.94), rgba(7, 11, 20, 0.96));
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 13px;
            padding: 10px 8px;
            text-align: center;
        }
        .level-label {
            font-size: 0.66rem;
            color: #94a3b8;
            letter-spacing: 0.09em;
            font-weight: 700;
        }
        .level-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.04rem;
            font-weight: 700;
            margin
