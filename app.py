from datetime import datetime, timedelta, timezone
import math
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v1.4"
MYT = timezone(timedelta(hours=8))
FALLBACK_FX = 4.1834
SL_OVERRUN_CLOSE_PCT = 10.0

st.set_page_config(
    page_title="J.A.T Ai Signal [Beta] · v1.4",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

ASSETS = {
    "GOLD": {
        "label": "Gold", "ticker": "GC=F", "tv_symbol": "OANDA:XAUUSD",
        "accent": "#fbbf24", "icon": "🥇", "session_mode": "futures_cme",
        "session_text": "CME Mon–Sat 07:00–06:00 MYT (STD)", "pip_size": 0.1, "base": 2680.0, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "tv_symbol": "BINANCE:BTCUSDT",
        "accent": "#f97316", "icon": "₿", "session_mode": "crypto_24_7",
        "session_text": "24/7 Continuous (No close)", "pip_size": 1.0, "base": 94500.0, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "tv_symbol": "TVC:USOIL",
        "accent": "#38bdf8", "icon": "🛢️", "session_mode": "futures_cme",
        "session_text": "CME Mon–Sat 07:00–06:00 MYT (STD)", "pip_size": 0.01, "base": 71.4, "crypto": False,
    },
}

TIMEFRAMES = ["1m", "5m", "15m", "1h", "1d"]
TF_CFG = {
    "1m": ("1m", "1d", "1", 60),
    "5m": ("5m", "5d", "5", 300),
    "15m": ("15m", "5d", "15", 900),
    "1h": ("60m", "1mo", "60", 3600),
    "1d": ("1d", "1y", "D", 86400),
}

RISK_PRESETS = {
    "Low": {"risk_pct": 0.5, "atr_mult": 1.8, "rr": 2.5, "conf": 58},
    "Mid": {"risk_pct": 1.0, "atr_mult": 1.5, "rr": 2.0, "conf": 54},
    "High": {"risk_pct": 2.5, "atr_mult": 1.0, "rr": 1.5, "conf": 51},
}


def _fmt_remaining(delta: timedelta) -> str:
    total_mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    return f"{days}d {hours}h {mins}m" if days > 0 else f"{hours}h {mins}m"


def get_market_session_status(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return "24/7 OPEN", "#10b981", "No close"
    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return "OPEN", "#10b981", f"Closes in {_fmt_remaining(close_today - now_myt)}"
        return "WEEKEND CLOSED", "#f43f5e", f"Opens in {_fmt_remaining(day_start + timedelta(days=1, hours=7) - now_myt)}"
    if wd == 6:
        if now_myt < open_today:
            return "WEEKEND CLOSED", "#f43f5e", f"Opens in {_fmt_remaining(open_today - now_myt)}"
        return "OPEN", "#10b981", f"Closes in {_fmt_remaining(day_start + timedelta(days=1, hours=6) - now_myt)}"
    if close_today <= now_myt < open_today:
        return "MAINT. BREAK", "#fbbf24", f"Opens in {_fmt_remaining(open_today - now_myt)}"
    if now_myt < close_today:
        return "OPEN", "#10b981", f"Closes in {_fmt_remaining(close_today - now_myt)}"
    return "OPEN", "#10b981", f"Closes in {_fmt_remaining(day_start + timedelta(days=1, hours=6) - now_myt)}"


def section_headline(title: str, subtitle: str = ""):
    sub_html = f"<span class='sec-sub'>{subtitle}</span>" if subtitle else ""
    st.markdown(f"<div class='sec-head'><span class='sec-title'>{title}</span>{sub_html}</div>", unsafe_allow_html=True)


# --- Sidebar Controls ---
st.sidebar.header("Appearance & Learning")
theme_mode = st.sidebar.selectbox("UI Theme", ["Auto", "Dark", "Light"], index=0)
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "Market Sentiment Bias",
    [-0.35, 0.0, 0.35],
    index=1,
    format_func=lambda v: "BEARISH (-0.35)" if v < 0 else ("BULLISH (+0.35)" if v > 0 else "NEUTRAL (0.00)"),
)
relearn_window = st.sidebar.slider("Adaptive Re-Learn Bars", 60, 180, 120, 15)
auto_refresh = st.sidebar.selectbox("Auto-update every", ["Off", "30s", "1m", "5m"], index=1)
run_every_val = None if auto_refresh == "Off" else auto_refresh

is_light_ui = theme_mode == "Light"
tv_theme = "light" if is_light_ui else "dark"
plotly_template = "plotly_white" if is_light_ui else "plotly_dark"
plot_bg = "rgba(248, 250, 252, 0.90)" if is_light_ui else "rgba(10, 16, 30, 0.76)"
grid_color = "rgba(15, 23, 42, 0.12)" if is_light_ui else "rgba(148, 163, 184, 0.18)"

light_override_css = """
        .stApp {
            --bg-app: radial-gradient(circle at 12% 0%, rgba(2, 132, 199, 0.09) 0%, transparent 42%),
                        radial-gradient(circle at 90% 6%, rgba(217, 119, 6, 0.07) 0%, transparent 38%),
                        linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
            --text-main: #0f172a; --text-muted: #475569; --text-dim: #64748b;
            --border-subtle: rgba(15, 23, 42, 0.12); --border-accent: rgba(2, 132, 199, 0.32);
            --card-bg: linear-gradient(160deg, rgba(255, 255, 255, 0.98), rgba(241, 245, 249, 0.96));
            --box-bg: rgba(255, 255, 255, 0.95); --btn-bg: rgba(255, 255, 255, 0.92);
        }
"""
auto_media_css = """
        @media (prefers-color-scheme: light) {
            .stApp {
                --bg-app: radial-gradient(circle at 12% 0%, rgba(2, 132, 199, 0.09) 0%, transparent 42%),
                            radial-gradient(circle at 90% 6%, rgba(217, 119, 6, 0.07) 0%, transparent 38%),
                            linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
                --text-main: #0f172a; --text-muted: #475569; --text-dim: #64748b;
                --border-subtle: rgba(15, 23, 42, 0.12); --border-accent: rgba(2, 132, 199, 0.32);
                --card-bg: linear-gradient(160deg, rgba(255, 255, 255, 0.98), rgba(241, 245, 249, 0.96));
                --box-bg: rgba(255, 255, 255, 0.95); --btn-bg: rgba(255, 255, 255, 0.92);
            }
        }
"""
mode_theme_block = light_override_css if theme_mode == "Light" else (auto_media_css if theme_mode == "Auto" else "")
accent_blue = "#0284c7" if is_light_ui else "#38bdf8"
accent_amber = "#d97706" if is_light_ui else "#fbbf24"
logo_bg_a = "#e2e8f0" if is_light_ui else "#0f172a"
logo_bg_b = "#cbd5e1" if is_light_ui else "#020617"

st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp {{
            --bg-app: radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.11) 0%, transparent 40%),
                        radial-gradient(circle at 90% 6%, rgba(251, 191, 36, 0.08) 0%, transparent 36%),
                        linear-gradient(180deg, #070b14 0%, #04060c 100%);
            --text-main: #f1f5f9; --text-muted: #cbd5e1; --text-dim: #94a3b8;
            --border-subtle: rgba(148, 163, 184, 0.18); --border-accent: rgba(56, 189, 248, 0.32);
            --card-bg: linear-gradient(160deg, rgba(15, 23, 42, 0.94), rgba(7, 11, 21, 0.98));
            --box-bg: rgba(9, 15, 28, 0.90); --btn-bg: rgba(15, 23, 42, 0.85);
            background: var(--bg-app); color: var(--text-main); font-family: 'Inter', sans-serif;
        }}
        {mode_theme_block}
        .block-container {{ max-width: 740px; padding-top: 0.65rem; padding-left: 0.7rem; padding-right: 0.7rem; padding-bottom: 1.8rem; }}
        .page-header-wrap {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-subtle); padding-bottom: 8px; margin-bottom: 7px; }}
        .brand-row {{ display: flex; align-items: center; gap: 10px; }}
        .brand-logo {{ width: 34px; height: 34px; border-radius: 9px; box-shadow: 0 0 14px var(--border-accent); }}
        .brand-title {{ font-family: 'Orbitron', sans-serif; font-size: 0.98rem; font-weight: 900; letter-spacing: 0.05em; color: var(--text-main); line-height: 1.15; }}
        .brand-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.6rem; color: var(--text-dim); letter-spacing: 0.06em; }}
        .live-pill {{ display: inline-flex; align-items: center; gap: 5px; font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; font-weight: 700; color: #059669; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.45); padding: 2px 9px; border-radius: 999px; }}
        .pulse-dot {{ width: 6px; height: 6px; border-radius: 50%; background: #10b981; animation: pulse 1.3s infinite; }}
        @keyframes pulse {{ 0% {{ opacity: 0.55; }} 50% {{ opacity: 1; }} 100% {{ opacity: 0.55; }} }}
        .sec-head {{ display: flex; justify-content: space-between; align-items: center; margin: 7px 0 3px 0; padding-left: 7px; border-left: 2px solid {accent_blue}; }}
        .sec-title {{ font-family: 'Orbitron', sans-serif; font-size: 0.62rem; font-weight: 700; letter-spacing: 0.1em; color: var(--text-muted); text-transform: uppercase; }}
        .sec-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.58rem; color: var(--text-dim); }}
        .session-bar {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; background: var(--box-bg); border: 1px solid var(--border-accent); border-radius: 10px; padding: 7px 11px; margin: 3px 0 7px 0; font-family: 'JetBrains Mono', monospace; font-size: 0.67rem; color: var(--text-muted); }}
        .pro-card {{ background: var(--card-bg); border-radius: 14px; padding: 13px 14px; margin: 4px 0 7px 0; border: 1px solid var(--border-subtle); text-align: center; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14); }}
        .level-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 4px 0 7px 0; }}
        .level-box {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 11px; padding: 8px; text-align: center; }}
        .level-label {{ font-size: 0.62rem; color: var(--text-dim); letter-spacing: 0.08em; font-weight: 700; }}
        .level-val {{ font-family: 'JetBrains Mono', monospace; font-size: 0.98rem; font-weight: 700; margin-top: 2px; }}
        .level-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; color: var(--text-dim); }}
        .sig-timestamp {{ font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; color: var(--text-dim); margin-top: 4px; }}
        .order-card {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 8px 12px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
        .badge-open, .badge-tp, .badge-sl {{ font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
        .badge-open {{ color: #0284c7; background: rgba(2, 132, 199, 0.14); border: 1px solid rgba(2, 132, 199, 0.4); }}
        .badge-tp {{ color: #059669; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.4); }}
        .badge-sl {{ color: #e11d48; background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(244, 63, 94, 0.4); }}
        div[data-testid="stTabs"] [role="tablist"] {{ display: flex; gap: 6px; width: 100%; border-bottom: 1px solid var(--border-subtle); }}
        div[data-testid="stTabs"] [role="tab"] {{ flex: 1 1 0; justify-content: center; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700; padding: 8px 6px; border-radius: 10px 10px 0 0; }}
        .stButton > button {{ width: 100%; min-height: 36px; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700; color: var(--text-main); background: var(--btn-bg); border: 1px solid var(--border-subtle); border-radius: 10px; }}
        .stButton > button:hover {{ border-color: {accent_blue}; color: {accent_blue}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Header ---
st.markdown(
    f"""
    <div class="page-header-wrap">
        <div class="brand-row">
            <svg class="brand-logo" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="bgGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="{logo_bg_a}"/><stop offset="100%" stop-color="{logo_bg_b}"/>
                    </linearGradient>
                    <linearGradient id="boltGrad" x1="16" y1="10" x2="48" y2="54" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#38bdf8"/><stop offset="50%" stop-color="#fbbf24"/><stop offset="100%" stop-color="#10b981"/>
                    </linearGradient>
                </defs>
                <rect width="64" height="64" rx="16" fill="url(#bgGrad)" stroke="{accent_blue}" stroke-opacity="0.55" stroke-width="2"/>
                <path d="M35 12L17 36H31L27 52L47 27H33L35 12Z" fill="url(#boltGrad)"/>
            </svg>
            <div>
                <div class="brand-title">J.A.T Ai <span style="color:{accent_blue};">Signal</span> <span style="color:{accent_amber}; font-size:0.78rem;">[Beta]</span></div>
                <div class="brand-sub">{APP_VERSION} · CONFLUENCE + RE-LEARN · {theme_mode.upper()}</div>
            </div>
        </div>
        <span class="live-pill"><span class="pulse-dot"></span>LIVE</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Market Session Timer ---
current_asset_key = st.session_state.get("market_selector", "GOLD") or "GOLD"
top_cfg = ASSETS[current_asset_key]
now_myt_top = datetime.now(MYT)
sess_status, sess_color, sess_countdown = get_market_session_status(top_cfg["session_mode"], now_myt_top)

st.markdown(
    f"""
    <div class="session-bar">
        <div><span style="color:{sess_color}; font-weight:700;">● {sess_status}</span> · {top_cfg['label']} ({top_cfg['session_text']})</div>
        <div style="font-weight:700;">{sess_countdown}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Segmented Controls ---
section_headline("Market", "Select asset")
asset_key = st.segmented_control(
    "Market", list(ASSETS.keys()), default="GOLD", key="market_selector",
    format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['label']}",
    width="stretch", label_visibility="collapsed",
) or "GOLD"
asset_cfg = ASSETS[asset_key]

section_headline("Account Mode", "Default: Standard USD ($)")
account_mode = st.segmented_control(
    "Account Mode", ["Standard USD ($)", "USD Cent (USC ¢)"], default="Standard USD ($)",
    width="stretch", label_visibility="collapsed",
) or "Standard USD ($)"

section_headline("Timeframe", "Candle interval")
timeframe = st.segmented_control(
    "Timeframe", TIMEFRAMES, default="1h",
    width="stretch", label_visibility="collapsed",
) or "1h"

section_headline("Entry Risk Level", "SL >10% auto-closes & waits")
risk_profile = st.segmented_control(
    "Entry Risk Level", ["Low", "Mid", "High"], default="Mid",
    format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else '🔴')} {x}",
    width="stretch", label_visibility="collapsed",
) or "Mid"

p = RISK_PRESETS[risk_profile]
risk_pct, atr_sl_mult, risk_reward, conf_threshold = p["risk_pct"], p["atr_mult"], p["rr"], p["conf"]
_, _, tv_interval, bar_secs = TF_CFG[timeframe]

if "setup_locks" not in st.session_state:
    st.session_state.setup_locks = {}


@st.cache_data(ttl=45, show_spinner=False)
def fetch_candles(key: str, tf: str) -> pd.DataFrame:
    cfg = ASSETS[key]
    interval, rng, _, _ = TF_CFG[tf]
    rows = []
    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "1d": "1d"}[tf]
            r = requests.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 220}, timeout=6)
            r.raise_for_status()
            rows = [{"Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]), "Close": float(x[4])} for x in r.json()]
        else:
            r = requests.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(cfg['ticker'])}",
                params={"interval": interval, "range": rng}, headers={"User-Agent": "Mozilla/5.0"}, timeout=6,
            )
            r.raise_for_status()
            q = r.json()["chart"]["result"][0]["indicators"]["quote"][0]
            for o, h, l, c in zip(q["open"], q["high"], q["low"], q["close"]):
                if None not in (o, h, l, c):
                    rows.append({"Open": float(o), "High": float(h), "Low": float(l), "Close": float(c)})
    except Exception:
        rows = []

    if len(rows) < 80:
        base = cfg["base"]
        cur = base
        rows = []
        for i in range(220):
            step = math.sin(i / 8.5) * base * 0.0018 + ((i % 7) - 3) * base * 0.00035
            o, c = cur, max(base * 0.7, cur + step)
            rows.append({"Open": o, "High": max(o, c) + base * 0.001, "Low": min(o, c) - base * 0.001, "Close": c})
            cur = c
    return pd.DataFrame(rows[-220:])


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fx() -> float:
    try:
        r = requests.get("https://query1.finance.yahoo.com/v8/finance/chart/MYR=X", params={"interval": "1h", "range": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        r.raise_for_status()
        closes = [c for c in r.json()["chart"]["result"][0]["indicators"]["quote"][0]["close"] if c is not None]
        if closes:
            return float(closes[-1])
    except Exception:
        pass
    return FALLBACK_FX


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["EMA_9"] = d["Close"].ewm(span=9, adjust=False).mean()
    d["EMA_21"] = d["Close"].ewm(span=21, adjust=False).mean()
    d["EMA_50"] = d["Close"].ewm(span=50, adjust=False).mean()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    d["RSI"] = (100 - (100 / (1 + gain / loss))).fillna(50.0)

    macd = d["Close"].ewm(span=12, adjust=False).mean() - d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD_Hist"] = macd - macd.ewm(span=9, adjust=False).mean()

    bb_mid = d["Close"].rolling(20).mean().bfill()
    bb_std = d["Close"].rolling(20).std().bfill().replace(0, np.nan)
    d["BB_PctB"] = ((d["Close"] - (bb_mid - 2 * bb_std)) / (4 * bb_std)).clip(0.0, 1.0).fillna(0.5)

    tr = pd.concat([d["High"] - d["Low"], (d["High"] - d["Close"].shift()).abs(), (d["Low"] - d["Close"].shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean().bfill()

    # Candlestick pattern signals (engulfing / pin-bar)
    body = (d["Close"] - d["Open"]).abs()
    rng = (d["High"] - d["Low"]).replace(0, np.nan)
    bull_pin = ((d["Close"] > d["Open"]) & ((d["Open"] - d["Low"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    bear_pin = ((d["Close"] < d["Open"]) & ((d["High"] - d["Open"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    bull_eng = ((d["Close"] > d["Open"]) & (d["Close"].shift(1) < d["Open"].shift(1)) & (d["Close"] >= d["Open"].shift(1)) & (d["Open"] <= d["Close"].shift(1))).astype(float)
    bear_eng = ((d["Close"] < d["Open"]) & (d["Close"].shift(1) > d["Open"].shift(1)) & (d["Close"] <= d["Open"].shift(1)) & (d["Open"] >= d["Close"].shift(1))).astype(float)
    d["Pattern_Score"] = (bull_pin + bull_eng - bear_pin - bear_eng).fillna(0.0)
    return d


@st.cache_data(ttl=120, show_spinner=False)
def relearn_confluence_model(key: str, tf: str, n_bars: int, train_len: int, close_tail: tuple):
    """Continuously re-learns trend + pattern probabilities on rolling candles."""
    df = compute_indicators(fetch_candles(key, tf))
    win = df.tail(max(80, train_len)).copy()

    # Online strategy confluence score (EMA stack + RSI filter + MACD + BB + Pattern)
    c = win["Close"]
    ema_stack = np.where((c > win["EMA_9"]) & (win["EMA_9"] > win["EMA_21"]) & (win["EMA_21"] > win["EMA_50"]), 0.25, 0.0)
    ema_stack -= np.where((c < win["EMA_9"]) & (win["EMA_9"] < win["EMA_21"]) & (win["EMA_21"] < win["EMA_50"]), 0.25, 0.0)
    rsi_sig = np.where((win["RSI"] > 50) & (win["RSI"] < 72), 0.12, np.where((win["RSI"] < 50) & (win["RSI"] > 28), -0.12, 0.0))
    macd_sig = np.clip(win["MACD_Hist"] / (win["ATR"].replace(0, np.nan)) * 0.15, -0.15, 0.15).fillna(0.0)
    bb_sig = np.where(win["BB_PctB"] < 0.2, 0.10, np.where(win["BB_PctB"] > 0.8, -0.10, 0.0))
    pat_sig = np.clip(win["Pattern_Score"] * 0.12, -0.18, 0.18)
    confluence_up = np.clip(0.5 + ema_stack + rsi_sig + macd_sig + bb_sig + pat_sig, 0.05, 0.95)

    ml_up = float(confluence_up.iloc[-1])
    cv_acc = 53.0
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

        feat = pd.DataFrame({
            "ret1": win["Close"].pct_change(1),
            "ema_d": (win["EMA_9"] - win["EMA_21"]) / win["Close"],
            "ema50_d": (win["Close"] - win["EMA_50"]) / win["Close"],
            "rsi": (win["RSI"] - 50.0) / 50.0,
            "bb": win["BB_PctB"] - 0.5,
            "pat": win["Pattern_Score"],
        }).fillna(0.0)
        target = (win["Close"].shift(-1) > win["Close"]).astype(int)
        X_tr, y_tr = feat.iloc[:-2], target.iloc[:-2]
        if len(X_tr) >= 50 and y_tr.nunique() == 2:
            split = int(len(X_tr) * 0.75)
            rf = RandomForestClassifier(n_estimators=70, max_depth=5, random_state=42, n_jobs=1).fit(X_tr.iloc[:split], y_tr.iloc[:split])
            hgb = HistGradientBoostingClassifier(max_iter=55, max_depth=3, random_state=42).fit(X_tr.iloc[:split], y_tr.iloc[:split])
            val_p = 0.5 * rf.predict_proba(X_tr.iloc[split:])[:, 1] + 0.5 * hgb.predict_proba(X_tr.iloc[split:])[:, 1]
            cv_acc = float(np.mean((val_p >= 0.5).astype(int) == y_tr.iloc[split:].values)) * 100.0

            rf_full = RandomForestClassifier(n_estimators=70, max_depth=5, random_state=42, n_jobs=1).fit(X_tr, y_tr)
            hgb_full = HistGradientBoostingClassifier(max_iter=55, max_depth=3, random_state=42).fit(X_tr, y_tr)
            ml_p = 0.5 * float(rf_full.predict_proba(feat.iloc[[-1]])[0][1]) + 0.5 * float(hgb_full.predict_proba(feat.iloc[[-1]])[0][1])
            ml_up = 0.55 * ml_p + 0.45 * float(confluence_up.iloc[-1])
    except Exception:
        pass

    active_strats = []
    if ema_stack[-1] > 0:
        active_strats.append("EMA Stack↑")
    elif ema_stack[-1] < 0:
        active_strats.append("EMA Stack↓")
    if 50 < win["RSI"].iloc[-1] < 72:
        active_strats.append("RSI Mom↑")
    elif 28 < win["RSI"].iloc[-1] < 50:
        active_strats.append("RSI Mom↓")
    if win["BB_PctB"].iloc[-1] < 0.2:
        active_strats.append("BB Lower")
    elif win["BB_PctB"].iloc[-1] > 0.8:
        active_strats.append("BB Upper")
    if win["Pattern_Score"].iloc[-1] > 0:
        active_strats.append("Bull Pattern")
    elif win["Pattern_Score"].iloc[-1] < 0:
        active_strats.append("Bear Pattern")

    return ml_up, cv_acc, active_strats or ["Neutral Confluence"]


def build_orders_with_tracking(df: pd.DataFrame, asset_key: str, tf: str, risk_key: str):
    cfg = ASSETS[asset_key]
    pip = cfg["pip_size"]
    r_cfg = RISK_PRESETS[risk_key]
    now_myt = datetime.now(MYT)
    last_close = float(df["Close"].iloc[-1])

    orders = []
    for idx in range(max(30, len(df) - 36), len(df), 6):
        row = df.iloc[idx]
        entry = float(row["Close"])
        atr = float(row["ATR"])
        sl_d = max(pip * 5, atr * r_cfg["atr_mult"])
        tp1_d = sl_d * (r_cfg["rr"] * 0.5)
        tp2_d = sl_d * r_cfg["rr"]
        side = "BUY" if float(row["MACD_Hist"]) >= 0 else "SELL"

        if side == "BUY":
            sl, tp1, tp2 = entry - sl_d, entry + tp1_d, entry + tp2_d
            overrun_sl = sl - sl_d * (SL_OVERRUN_CLOSE_PCT / 100.0)
        else:
            sl, tp1, tp2 = entry + sl_d, entry - tp1_d, entry - tp2_d
            overrun_sl = sl + sl_d * (SL_OVERRUN_CLOSE_PCT / 100.0)

        entry_ts = now_myt - timedelta(seconds=bar_secs * (len(df) - 1 - idx))
        tp1_hit_ts = None
        tp2_hit_ts = None
        status = "OPEN"
        exit_p = last_close
        r_pnl = None

        for j in range(idx + 1, len(df)):
            hi, lo = float(df["High"].iloc[j]), float(df["Low"].iloc[j])
            bar_ts = now_myt - timedelta(seconds=bar_secs * (len(df) - 1 - j))
            ts_str = bar_ts.strftime("%d %b %H:%M")

            if side == "
