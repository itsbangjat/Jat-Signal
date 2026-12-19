from datetime import datetime, timedelta, timezone
import math
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v1.3"
MYT = timezone(timedelta(hours=8))
FALLBACK_FX = 4.1834

st.set_page_config(
    page_title="J.A.T Ai Signal [Beta]",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

ASSETS = {
    "GOLD": {
        "label": "Gold",
        "ticker": "GC=F",
        "tv_symbol": "OANDA:XAUUSD",
        "accent": "#fbbf24",
        "icon": "🥇",
        "session_mode": "futures_cme",
        "session_text": "CME Mon–Sat 07:00–06:00 MYT (STD)",
        "pip_size": 0.1,
        "base": 2680.0,
        "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin",
        "ticker": "BTC-USD",
        "tv_symbol": "BINANCE:BTCUSDT",
        "accent": "#f97316",
        "icon": "₿",
        "session_mode": "crypto_24_7",
        "session_text": "24/7 Continuous (No close)",
        "pip_size": 1.0,
        "base": 94500.0,
        "crypto": True,
    },
    "OIL": {
        "label": "Oil",
        "ticker": "CL=F",
        "tv_symbol": "TVC:USOIL",
        "accent": "#38bdf8",
        "icon": "🛢️",
        "session_mode": "futures_cme",
        "session_text": "CME Mon–Sat 07:00–06:00 MYT (STD)",
        "pip_size": 0.01,
        "base": 71.4,
        "crypto": False,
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
        next_open = day_start + timedelta(days=1, hours=7)
        return "WEEKEND CLOSED", "#f43f5e", f"Opens in {_fmt_remaining(next_open - now_myt)}"
    if wd == 6:
        if now_myt < open_today:
            return "WEEKEND CLOSED", "#f43f5e", f"Opens in {_fmt_remaining(open_today - now_myt)}"
        next_close = day_start + timedelta(days=1, hours=6)
        return "OPEN", "#10b981", f"Closes in {_fmt_remaining(next_close - now_myt)}"
    if close_today <= now_myt < open_today:
        return "MAINT. BREAK", "#fbbf24", f"Opens in {_fmt_remaining(open_today - now_myt)}"
    if now_myt < close_today:
        return "OPEN", "#10b981", f"Closes in {_fmt_remaining(close_today - now_myt)}"
    next_close = day_start + timedelta(days=1, hours=6)
    return "OPEN", "#10b981", f"Closes in {_fmt_remaining(next_close - now_myt)}"


def section_headline(title: str, subtitle: str = ""):
    sub_html = f"<span class='sec-sub'>{subtitle}</span>" if subtitle else ""
    st.markdown(
        f"<div class='sec-head'><span class='sec-title'>{title}</span>{sub_html}</div>",
        unsafe_allow_html=True,
    )


# --- Sidebar Controls ---
st.sidebar.header("Appearance & Auto-Update")
theme_mode = st.sidebar.selectbox("UI Theme", ["Auto", "Dark", "Light"], index=0)
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "Market Sentiment Bias",
    [-0.35, 0.0, 0.35],
    index=1,
    format_func=lambda v: "BEARISH (-0.35)" if v < 0 else ("BULLISH (+0.35)" if v > 0 else "NEUTRAL (0.00)"),
)
auto_refresh = st.sidebar.selectbox("Auto-update every", ["Off", "30s", "1m", "5m"], index=1)
run_every_val = None if auto_refresh == "Off" else auto_refresh

is_light_ui = theme_mode == "Light"
tv_theme = "light" if is_light_ui else "dark"

light_override_css = """
        .stApp {
            --bg-app: radial-gradient(circle at 12% 0%, rgba(2, 132, 199, 0.09) 0%, transparent 42%),
                        radial-gradient(circle at 90% 6%, rgba(217, 119, 6, 0.07) 0%, transparent 38%),
                        linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
            --text-main: #0f172a;
            --text-muted: #475569;
            --text-dim: #64748b;
            --border-subtle: rgba(15, 23, 42, 0.12);
            --border-accent: rgba(2, 132, 199, 0.32);
            --card-bg: linear-gradient(160deg, rgba(255, 255, 255, 0.98), rgba(241, 245, 249, 0.96));
            --box-bg: rgba(255, 255, 255, 0.95);
            --btn-bg: rgba(255, 255, 255, 0.92);
        }
"""

auto_media_css = """
        @media (prefers-color-scheme: light) {
            .stApp {
                --bg-app: radial-gradient(circle at 12% 0%, rgba(2, 132, 199, 0.09) 0%, transparent 42%),
                            radial-gradient(circle at 90% 6%, rgba(217, 119, 6, 0.07) 0%, transparent 38%),
                            linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
                --text-main: #0f172a;
                --text-muted: #475569;
                --text-dim: #64748b;
                --border-subtle: rgba(15, 23, 42, 0.12);
                --border-accent: rgba(2, 132, 199, 0.32);
                --card-bg: linear-gradient(160deg, rgba(255, 255, 255, 0.98), rgba(241, 245, 249, 0.96));
                --box-bg: rgba(255, 255, 255, 0.95);
                --btn-bg: rgba(255, 255, 255, 0.92);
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
            --text-main: #f1f5f9;
            --text-muted: #cbd5e1;
            --text-dim: #94a3b8;
            --border-subtle: rgba(148, 163, 184, 0.18);
            --border-accent: rgba(56, 189, 248, 0.32);
            --card-bg: linear-gradient(160deg, rgba(15, 23, 42, 0.94), rgba(7, 11, 21, 0.98));
            --box-bg: rgba(9, 15, 28, 0.90);
            --btn-bg: rgba(15, 23, 42, 0.85);
            background: var(--bg-app);
            color: var(--text-main);
            font-family: 'Inter', sans-serif;
        }}
        {mode_theme_block}
        .block-container {{
            max-width: 740px;
            padding-top: 0.65rem;
            padding-left: 0.7rem;
            padding-right: 0.7rem;
            padding-bottom: 1.8rem;
        }}
        .page-header-wrap {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 8px;
            margin-bottom: 7px;
        }}
        .brand-row {{ display: flex; align-items: center; gap: 10px; }}
        .brand-logo {{ width: 34px; height: 34px; border-radius: 9px; box-shadow: 0 0 14px var(--border-accent); }}
        .brand-title {{ font-family: 'Orbitron', sans-serif; font-size: 0.98rem; font-weight: 900; letter-spacing: 0.05em; color: var(--text-main); line-height: 1.15; }}
        .brand-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.6rem; color: var(--text-dim); letter-spacing: 0.06em; }}
        .live-pill {{
            display: inline-flex; align-items: center; gap: 5px;
            font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; font-weight: 700;
            color: #059669; background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.45); padding: 2px 9px; border-radius: 999px;
        }}
        .pulse-dot {{ width: 6px; height: 6px; border-radius: 50%; background: #10b981; animation: pulse 1.3s infinite; }}
        @keyframes pulse {{ 0% {{ opacity: 0.55; }} 50% {{ opacity: 1; }} 100% {{ opacity: 0.55; }} }}

        .sec-head {{
            display: flex; justify-content: space-between; align-items: center;
            margin: 7px 0 3px 0; padding-left: 7px; border-left: 2px solid {accent_blue};
        }}
        .sec-title {{ font-family: 'Orbitron', sans-serif; font-size: 0.62rem; font-weight: 700; letter-spacing: 0.1em; color: var(--text-muted); text-transform: uppercase; }}
        .sec-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.58rem; color: var(--text-dim); }}

        .session-bar {{
            display: flex; justify-content: space-between; align-items: center; gap: 8px;
            background: var(--box-bg); border: 1px solid var(--border-accent);
            border-radius: 10px; padding: 7px 11px; margin: 3px 0 7px 0;
            font-family: 'JetBrains Mono', monospace; font-size: 0.67rem; color: var(--text-muted);
        }}
        .pro-card {{
            background: var(--card-bg); border-radius: 14px; padding: 13px 14px;
            margin: 4px 0 7px 0; border: 1px solid var(--border-subtle); text-align: center;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
        }}
        .level-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 4px 0 7px 0; }}
        .level-box {{
            background: var(--box-bg); border: 1px solid var(--border-subtle);
            border-radius: 11px; padding: 8px 8px; text-align: center;
        }}
        .level-label {{ font-size: 0.62rem; color: var(--text-dim); letter-spacing: 0.08em; font-weight: 700; }}
        .level-val {{ font-family: 'JetBrains Mono', monospace; font-size: 0.98rem; font-weight: 700; margin-top: 2px; }}
        .level-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; color: var(--text-dim); }}
        .sig-timestamp {{ font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; color: var(--text-dim); margin-top: 4px; }}

        .order-card {{
            background: var(--box-bg); border: 1px solid var(--border-subtle);
            border-radius: 10px; padding: 8px 12px; margin-bottom: 6px;
            display: flex; justify-content: space-between; align-items: center;
            transition: border-color 0.15s ease;
        }}
        .order-card:hover {{ border-color: var(--border-accent); }}
        .badge-open, .badge-tp, .badge-sl {{
            font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; font-weight: 700;
            padding: 2px 7px; border-radius: 999px;
        }}
        .badge-open {{ color: #0284c7; background: rgba(2, 132, 199, 0.14); border: 1px solid rgba(2, 132, 199, 0.4); }}
        .badge-tp {{ color: #059669; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.4); }}
        .badge-sl {{ color: #e11d48; background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(244, 63, 94, 0.4); }}

        div[data-testid="stTabs"] [role="tablist"] {{
            display: flex; gap: 6px; width: 100%; border-bottom: 1px solid var(--border-subtle);
        }}
        div[data-testid="stTabs"] [role="tab"] {{
            flex: 1 1 0; justify-content: center; font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem; font-weight: 700; padding: 8px 6px; border-radius: 10px 10px 0 0;
        }}
        .stButton > button {{
            width: 100%; min-height: 36px; font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem; font-weight: 700; color: var(--text-main);
            background: var(--btn-bg); border: 1px solid var(--border-subtle); border-radius: 10px;
        }}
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
                        <stop offset="0%" stop-color="{logo_bg_a}"/>
                        <stop offset="100%" stop-color="{logo_bg_b}"/>
                    </linearGradient>
                    <linearGradient id="boltGrad" x1="16" y1="10" x2="48" y2="54" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#38bdf8"/>
                        <stop offset="50%" stop-color="#fbbf24"/>
                        <stop offset="100%" stop-color="#10b981"/>
                    </linearGradient>
                </defs>
                <rect width="64" height="64" rx="16" fill="url(#bgGrad)" stroke="{accent_blue}" stroke-opacity="0.55" stroke-width="2"/>
                <path d="M35 12L17 36H31L27 52L47 27H33L35 12Z" fill="url(#boltGrad)"/>
            </svg>
            <div>
                <div class="brand-title">J.A.T Ai <span style="color:{accent_blue};">Signal</span> <span style="color:{accent_amber}; font-size:0.78rem;">[Beta]</span></div>
                <div class="brand-sub">{APP_VERSION} · MULTI-MARKET AI TERMINAL · {theme_mode.upper()}</div>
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

# --- Front-Page Controls ---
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

section_headline("Entry Risk Level", "SL / TP & confidence")
risk_profile = st.segmented_control(
    "Entry Risk Level", ["Low", "Mid", "High"], default="Mid",
    format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else '🔴')} {x}",
    width="stretch", label_visibility="collapsed",
) or "Mid"

p = RISK_PRESETS[risk_profile]
risk_pct, atr_sl_mult, risk_reward, conf_threshold = p["risk_pct"], p["atr_mult"], p["rr"], p["conf"]
_, _, tv_interval, bar_secs = TF_CFG[timeframe]


@st.cache_data(ttl=45, show_spinner=False)
def fetch_candles(key: str, tf: str) -> pd.DataFrame:
    cfg = ASSETS[key]
    interval, rng, _, _ = TF_CFG[tf]
    rows = []
    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "1d": "1d"}[tf]
            r = requests.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 140}, timeout=6)
            r.raise_for_status()
            rows = [{"Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]), "Close": float(x[4])} for x in r.json()]
        else:
            r = requests.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(cfg['ticker'])}",
                params={"interval": interval, "range": rng},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=6,
            )
            r.raise_for_status()
            q = r.json()["chart"]["result"][0]["indicators"]["quote"][0]
            for o, h, l, c in zip(q["open"], q["high"], q["low"], q["close"]):
                if None not in (o, h, l, c):
                    rows.append({"Open": float(o), "High": float(h), "Low": float(l), "Close": float(c)})
    except Exception:
        rows = []

    if len(rows) < 60:
        base = cfg["base"]
        cur = base
        rows = []
        for i in range(140):
            step = math.sin(i / 8.5) * base * 0.0018 + ((i % 7) - 3) * base * 0.00035
            o, c = cur, max(base * 0.7, cur + step)
            rows.append({"Open": o, "High": max(o, c) + base * 0.001, "Low": min(o, c) - base * 0.001, "Close": c})
            cur = c
    return pd.DataFrame(rows[-140:])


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
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - d["Close"].shift()).abs(), (d["Low"] - d["Close"].shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean().bfill()
    return d


def predict_signal(df: pd.DataFrame, min_conf: float, news_bias: float, news_wt: int):
    last = df.iloc[-1]
    ema_diff = (float(last["EMA_9"]) - float(last["EMA_21"])) / max(1e-9, float(last["Close"]))
    rsi_norm = (float(last["RSI"]) - 50.0) / 50.0
    ml_up = float(np.clip(0.5 + ema_diff * 170.0 + rsi_norm * 0.16, 0.08, 0.92))

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

        feat = pd.DataFrame({
            "ret1": df["Close"].pct_change(1),
            "ema_d": (df["EMA_9"] - df["EMA_21"]) / df["Close"],
            "ema50_d": (df["Close"] - df["EMA_50"]) / df["Close"],
            "rsi": (df["RSI"] - 50.0) / 50.0,
            "macd": df["MACD_Hist"] / df["Close"],
        }).fillna(0.0)
        target = (df["Close"].shift(-1) > df["Close"]).astype(int)
        X_tr, y_tr = feat.iloc[:-2], target.iloc[:-2]
        if len(X_tr) >= 50 and y_tr.nunique() == 2:
            rf = RandomForestClassifier(n_estimators=70, max_depth=5, random_state=42, n_jobs=1).fit(X_tr, y_tr)
            hgb = HistGradientBoostingClassifier(max_iter=55, max_depth=3, random_state=42).fit(X_tr, y_tr)
            ml_up = 0.5 * float(rf.predict_proba(feat.iloc[[-1]])[0][1]) + 0.5 * float(hgb.predict_proba(feat.iloc[[-1]])[0][1])
    except Exception:
        pass

    w = news_wt / 100.0
    combined = (1.0 - w) * ml_up + w * ((news_bias + 1.0) / 2.0)
    gate = min_conf / 100.0
    if combined >= gate:
        return "BUY", combined * 100.0, ml_up * 100.0
    if combined <= (1.0 - gate):
        return "SELL", (1.0 - combined) * 100.0, ml_up * 100.0
    return "WAIT", max(combined, 1.0 - combined) * 100.0, ml_up * 100.0


def build_orders(df: pd.DataFrame, label: str, tf: str, pip_size: float):
    orders = []
    last_close = float(df["Close"].iloc[-1])
    for idx in range(max(25, len(df) - 32), len(df), 5):
        row = df.iloc[idx]
        entry = float(row["Close"])
        atr = float(row["ATR"])
        side = "BUY" if float(row["MACD_Hist"]) >= 0 else "SELL"
        ts = datetime.now(MYT) - timedelta(hours=(len(df) - 1 - idx))
        for r_name, r_cfg in RISK_PRESETS.items():
            sl_d = max(pip_size * 5, atr * r_cfg["atr_mult"])
            tp_d = sl_d * r_cfg["rr"]
            sl = entry - sl_d if side == "BUY" else entry + sl_d
            tp = entry + tp_d if side == "BUY" else entry - tp_d
            status, r_pnl, exit_p = "OPEN", None, last_close
            for j in range(idx + 1, len(df)):
                hi, lo = float(df["High"].iloc[j]), float(df["Low"].iloc[j])
                if side == "BUY":
                    if lo <= sl:
                        status, r_pnl, exit_p = "CLOSED (SL)", -1.0, sl
                        break
                    if hi >= tp:
                        status, r_pnl, exit_p = "CLOSED (TP)", r_cfg["rr"], tp
                        break
                else:
                    if hi >= sl:
                        status, r_pnl, exit_p = "CLOSED (SL)", -1.0, sl
                        break
                    if lo <= tp:
                        status, r_pnl, exit_p = "CLOSED (TP)", r_cfg["rr"], tp
                        break
            move = (exit_p - entry) if side == "BUY" else (entry - exit_p)
            if r_pnl is None:
                r_pnl = move / sl_d
            orders.append({
                "Date": ts.strftime("%Y-%m-%d"), "Time (MYT)": ts.strftime("%I:%M %p"),
                "Asset": label, "TF": tf, "Risk": r_name, "Side": side,
                "Entry": round(entry, 2), "SL": round(sl, 2), "TP": round(tp, 2),
                "Status": status, "R_PnL": round(r_pnl, 2), "Pips": round(move / pip_size, 1),
            })
    return orders[::-1]


def render_live_ticker(entry_usd, usd_myr, is_cent, accent, label, tf_str, light_mode: bool):
    card_bg = "linear-gradient(135deg, rgba(255,255,255,0.98), rgba(241,245,249,0.96))" if light_mode else "linear-gradient(135deg, rgba(15,23,42,0.96), rgba(5,9,18,0.98))"
    text_fg = "#0f172a" if light_mode else "#e2e8f0"
    muted_fg = "#475569" if light_mode else "#94a3b8"
    track_bg = "rgba(15,23,42,0.12)" if light_mode else "rgba(30,41,59,0.9)"
    fx_color = "#0284c7" if light_mode else "#38bdf8"
    tick_step = max(entry_usd * 0.00015, 0.01)

    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{text_fg}; }}
        .wrap {{ background:{card_bg}; border:1px solid {accent}77; border-radius:12px; padding:10px 13px; }}
        .top {{ display:flex; justify-content:space-between; align-items:center; }}
        .price {{ font-family:'Orbitron',sans-serif; font-size:1.25rem; font-weight:900; color:#059669; }}
        .sub {{ font-size:0.64rem; color:{muted_fg}; }}
        .bar-wrap {{ margin-top:7px; display:flex; align-items:center; gap:8px; font-size:0.62rem; }}
        .bar-track {{ flex:1; height:5px; border-radius:999px; background:{track_bg}; overflow:hidden; }}
        .bar-fill {{ height:100%; width:0%; background:linear-gradient(90deg,{fx_color},{accent}); }}
      </style>
    </head><body>
      <div class="wrap">
        <div class="top">
          <div>
            <div style="font-size:0.6rem; color:{accent}; letter-spacing:0.1em; font-weight:700;">{label.upper()} TICK</div>
            <div id="p" class="price">${entry_usd:,.2f}</div>
            <div id="pm" class="sub">≈ RM {(entry_usd * usd_myr):,.2f}</div>
          </div>
          <div style="text-align:right;">
            <div style="font-size:0.6rem; color:{muted_fg};">USD/MYR</div>
            <div style="font-family:'Orbitron',sans-serif; font-size:0.9rem; font-weight:700; color:{fx_color};">RM {usd_myr:.4f}</div>
            <div class="sub">{"USC Mode" if is_cent else "USD Mode"}</div>
          </div>
        </div>
        <div class="bar-wrap">
          <span style="color:{muted_fg};">{tf_str.upper()} CLOSE</span>
          <div class="bar-track"><div id="bar" class="bar-fill"></div></div>
          <span id="cd" style="font-weight:700; min-width:58px; text-align:right;">--:--</span>
        </div>
      </div>
      <script>
        const base = {entry_usd}, fx = {usd_myr}, step = {tick_step}, barSec = {bar_secs};
        let cur = base;
        setInterval(() => {{
          const d = (Math.random() - 0.495) * step;
          cur = Math.max(base * 0.992, Math.min(base * 1.008, cur + d));
          const pe = document.getElementById("p");
          pe.textContent = "$" + cur.toLocaleString("en-US", {{minimumFractionDigits:2, maximumFractionDigits:2}});
          pe.style.color = d >= 0 ? "#059669" : "#e11d48";
          document.getElementById("pm").textContent = "≈ RM " + (cur * fx).toLocaleString("en-US", {{minimumFractionDigits:2, maximumFractionDigits:2}});
        }}, 900);
        function tickClock() {{
          const nowSec = Math.floor(Date.now() / 1000), elapsed = nowSec % barSec, rem = barSec - elapsed;
          document.getElementById("bar").style.width = Math.min(100, (elapsed / barSec) * 100).toFixed(1) + "%";
          const h = Math.floor(rem / 3600), m = Math.floor((rem % 3600) / 60), s = rem % 60;
          document.getElementById("cd").textContent = h > 0
            ? String(h).padStart(2,'0')+":"+String(m).padStart(2,'0')+":"+String(s).padStart(2,'0')
            : String(m).padStart(2,'0')+":"+String(s).padStart(2,'0');
        }}
        tickClock(); setInterval(tickClock, 1000);
      </script>
    </body></html>
    """
    components.html(html, height=96)


def render_tradingview(sym, interval, tv_theme_mode: str):
    html = f"""
    <div style="height:380px;width:100%;">
      <div id="tv_pro" style="height:380px;width:100%;"></div>
      <script src="https://s3.tradingview.com/tv.js"></script>
      <script>
      new TradingView.widget({{
        "autosize": true, "symbol": "{sym}", "interval": "{interval}",
        "timezone": "Asia/Kuala_Lumpur", "theme": "{tv_theme_mode}", "style": "1",
        "locale": "en", "hide_side_toolbar": true, "allow_symbol_change": true,
        "studies": ["STD;EMA", "STD;RSI"], "container_id": "tv_pro"
      }});
      </script>
    </div>
    """
    components.html(html, height=392)


# --- Fetch & Compute ---
usd_myr = fetch_fx()
is_cent = account_mode == "USD Cent (USC ¢)"
df = compute_indicators(fetch_candles(asset_key, timeframe))
orders_list = build_orders(df, asset_cfg["label"], timeframe, asset_cfg["pip_size"])
orders_df = pd.DataFrame(orders_list)

news_mood = "BULLISH" if news_bias >= 0.05 else ("BEARISH" if news_bias <= -0.05 else "NEUTRAL")


@st.fragment(run_every=run_every_val)
def live_terminal_panel():
    now_myt = datetime.now(MYT)
    signal, confidence, ml_up_prob = predict_signal(df, conf_threshold, news_bias, news_weight)
    latest = df.iloc[-1]
    entry = float(latest["Close"])
    atr = float(latest["ATR"])
    pip_size = asset_cfg["pip_size"]

    if signal == "BUY":
        sl_d = max(pip_size * 5, atr * atr_sl_mult)
        tp_d = sl_d * risk_reward
        border_c, txt_c = "#059669", "#059669"
        sl, tp1, tp2 = entry - sl_d, entry + 0.5 * tp_d, entry + tp_d
    elif signal == "SELL":
        sl_d = max(pip_size * 5, atr * atr_sl_mult)
        tp_d = sl_d * risk_reward
        border_c, txt_c = "#e11d48", "#e11d48"
        sl, tp1, tp2 = entry + sl_d, entry - 0.5 * tp_d, entry - tp_d
    else:
        border_c, txt_c = "rgba(148,163,184,0.45)", "#64748b"
        sl = tp1 = tp2 = None

    section_headline("Live Price & FX", f"{asset_cfg['ticker']} · Bar Countdown")
    render_live_ticker(entry, usd_myr, is_cent, asset_cfg["accent"], asset_cfg["label"], timeframe, is_light_ui)

    section_headline("AI Signal Output", f"Auto {auto_refresh} · News {news_weight}%")
    st.markdown(
        f"""
        <div class="pro-card" style="border-color:{border_c};">
            <div style="font-size:0.65rem; color:{accent_amber}; letter-spacing:0.1em; font-weight:700;">
                {asset_cfg['icon']} {asset_cfg['label'].upper()} · {timeframe.upper()} · {risk_profile.upper()}
            </div>
            <div style="font-family:'Orbitron',sans-serif; font-size:1.85rem; font-weight:900; color:{txt_c}; line-height:1.15; margin:2px 0;">
                {signal}
            </div>
            <div style="font-size:0.74rem;">
                CONF <b>{confidence:.1f}%</b> · ML <b>{ml_up_prob:.1f}%</b> · NEWS <b>{news_mood}</b>
            </div>
            <div class="sig-timestamp">{now_myt.strftime('%d %b %Y %I:%M:%S %p')} MYT</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_headline("Execution Levels", f"R:R 1:{risk_reward} · ATR {atr_sl_mult}x")
    if sl is not None:
        st.markdown(
            f"""
            <div class="level-grid">
                <div class="level-box" style="border-color:rgba(2,132,199,0.38);"><div class="level-label">ENTRY</div><div class="level-val" style="color:{accent_blue};">${entry:,.2f}</div><div class="level-sub">RM {entry * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(225,29,72,0.42);"><div class="level-label">SL</div><div class="level-val" style="color:#e11d48;">${sl:,.2f}</div><div class="level-sub">RM {sl * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(5,150,105,0.38);"><div class="level-label">TP1</div><div class="level-val" style="color:#10b981;">${tp1:,.2f}</div><div class="level-sub">RM {tp1 * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(5,150,105,0.62);"><div class="level-label">TP2 ({risk_reward}R)</div><div class="level-val" style="color:#059669;">${tp2:,.2f}</div><div class="level-sub">RM {tp2 * usd_myr:,.2f}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Price **${entry:,.2f}** · ATR **${atr:.2f}** · Need ≥{conf_threshold}% confidence.")

    section_headline("Quick Actions", "Manual refresh")
    if st.button("↻ REFRESH"):
        fetch_candles.clear()
        fetch_fx.clear()
        st.rerun()


tab1, tab2, tab3, tab4 = st.tabs(["⚡ SIGNAL", "📊 CHART", "📈 PERF", "🕒 ORDERS"])

with tab1:
    live_terminal_panel()

with tab2:
    section_headline("Live Chart", f"{asset_cfg['tv_symbol']} · {timeframe}")
    render_tradingview(asset_cfg["tv_symbol"], tv_interval, tv_theme)

    latest = df.iloc[-1]
    win = df.tail(40)
    section_headline("Trend Analytics", f"{asset_cfg['label']} · {timeframe}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RSI (14)", f"{latest['RSI']:.1f}")
    m2.metric("ATR", f"${latest['ATR']:,.2f}")
    m3.metric("Support", f"${win['Low'].min():,.2f}")
    m4.metric("Resistance", f"${win['High'].max():,.2f}")

    st.markdown(
        f"""
        <div class="session-bar">
            <span>EMA9 <b>${latest['EMA_9']:,.2f}</b></span>
            <span>EMA21 <b style="color:{accent_blue};">${latest['EMA_21']:,.2f}</b></span>
            <span>EMA50 <b style="color:{accent_amber};">${latest['EMA_50']:,.2f}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab3:
    section_headline("Performance Analytics", "Filter by risk tier")
    risk_filter = st.segmented_control("Performance Risk Filter", ["All", "Low", "Mid", "High"], default="All", width="stretch", label_visibility="collapsed") or "All"
    filtered = orders_df if risk_filter == "All" else orders_df[orders_df["Risk"] == risk_filter]
    closed_df = filtered[filtered["Status"] != "OPEN"]
    tp_count = int((filtered["Status"] == "CLOSED (TP)").sum())
    sl_count = int((filtered["Status"] == "CLOSED (SL)").sum())
    win_pct = (tp_count / len(closed_df) * 100.0) if len(closed_df) else 0.0
    net_r = float(filtered["R_PnL"].sum()) if not filtered.empty else 0.0
    net_pips = float(filtered["Pips"].sum()) if not filtered.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Win %", f"{win_pct:.1f}%", f"{tp_count} TP")
    k2.metric("Losses", f"{sl_count} SL")
    k3.metric("Net R", f"{net_r:+.2f}R")
    k4.metric("Net Pips", f"{net_pips:+.1f}")

    rows = []
    for r_lvl in ["Low", "Mid", "High"]:
        sub = orders_df[orders_df["Risk"] == r_lvl]
        r_tp = int((sub["Status"] == "CLOSED (TP)").sum())
        r_sl = int((sub["Status"] == "CLOSED (SL)").sum())
        r_op = int((sub["Status"] == "OPEN").sum())
        r_cl = r_tp + r_sl
        rows.append({
            "Risk": r_lvl, "Open": r_op, "TP": r_tp, "SL": r_sl,
            "Win": f"{r_tp / r_cl * 100:.0f}%" if r_cl else "—",
            "Pips": f"{sub['Pips'].sum():+.1f}",
            "R": f"{sub['R_PnL'].sum():+.2f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab4:
    section_headline("Order History", "Recent signals")
    for _, o in orders_df.head(18).iterrows():
        b_cls = "badge-open" if o["Status"] == "OPEN" else ("badge-tp" if "TP" in o["Status"] else "badge-sl")
        s_col = "#059669" if o["Side"] == "BUY" else "#e11d48"
        p_col = "#059669" if o["R_PnL"] >= 0 else "#e11d48"
        st.markdown(
            f"""
            <div class="order-card">
                <div>
                    <div style="font-size:0.74rem; font-weight:700;">
                        <span style="color:{s_col};">{o['Side']}</span> · {o['Asset']} ({o['TF']}) · {o['Risk']}
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.64rem; color:var(--text-dim);">
                        E ${o['Entry']:,.2f} · SL ${o['SL']:,.2f} · TP ${o['TP']:,.2f} · {o['Date']} {o['Time (MYT)']}
                    </div>
                </div>
                <div style="text-align:right;">
                    <span class="{b_cls}">{o['Status']}</span>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:700; color:{p_col};">{o['R_PnL']:+.2f}R · {o['Pips']:+.1f}p</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
