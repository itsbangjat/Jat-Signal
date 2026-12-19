from datetime import datetime, timedelta, timezone
from urllib.parse import quote
import json
import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
import streamlit as st
import streamlit.components.v1 as components
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf

APP_VERSION = "v1.3.1"
MYT = timezone(timedelta(hours=8))

st.set_page_config(
    page_title="J.A.T Ai Signal [Beta]",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- Asset & Risk Configuration ---
ASSETS = {
    "GOLD": {
        "label": "Gold",
        "ticker": "GC=F",
        "tv_symbol": "OANDA:XAUUSD",
        "news_query": "gold price XAUUSD Fed interest rates",
        "accent": "#fbbf24",
        "unit_label": "oz",
        "icon": "🥇",
        "session_mode": "futures_cme",
        "session_text": "CME Mon–Sat 07:00–06:00 MYT (STD)",
        "pip_size": 0.1,
    },
    "BITCOIN": {
        "label": "Bitcoin",
        "ticker": "BTC-USD",
        "tv_symbol": "BINANCE:BTCUSDT",
        "news_query": "bitcoin BTC price crypto market",
        "accent": "#f97316",
        "unit_label": "BTC",
        "icon": "₿",
        "session_mode": "crypto_24_7",
        "session_text": "24/7 Continuous (No close)",
        "pip_size": 1.0,
    },
    "OIL": {
        "label": "Oil",
        "ticker": "CL=F",
        "tv_symbol": "TVC:USOIL",
        "news_query": "crude oil WTI price OPEC supply",
        "accent": "#38bdf8",
        "unit_label": "bbl",
        "icon": "🛢️",
        "session_mode": "futures_cme",
        "session_text": "CME Mon–Sat 07:00–06:00 MYT (STD)",
        "pip_size": 0.01,
    },
}

PIP_SIZE_BY_LABEL = {cfg["label"]: cfg["pip_size"] for cfg in ASSETS.values()}

TIMEFRAMES = ["1m", "5m", "15m", "1h", "1d"]
TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "1d": 86400}

RISK_PRESETS = {
    "Low": {"risk_pct": 0.5, "atr_mult": 1.8, "rr": 2.5, "conf": 58, "color": "#10b981"},
    "Mid": {"risk_pct": 1.0, "atr_mult": 1.5, "rr": 2.0, "conf": 54, "color": "#fbbf24"},
    "High": {"risk_pct": 2.5, "atr_mult": 1.0, "rr": 1.5, "conf": 51, "color": "#f43f5e"},
}


def _fmt_remaining(delta: timedelta) -> str:
    total_mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {mins}m"
    return f"{hours}h {mins}m"


def _fmt_vol(val: float) -> str:
    val = float(val or 0.0)
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if abs(val) >= 1_000:
        return f"{val / 1_000:.1f}K"
    return f"{val:,.0f}"


def trigger_client_alert(title: str, body: str, pattern: list, enable_vibe: bool, enable_push: bool):
    """Triggers browser vibration and/or desktop/mobile push notification via JS."""
    if not enable_vibe and not enable_push:
        return
    t_json = json.dumps(title)
    b_json = json.dumps(body)
    p_json = json.dumps(pattern)
    vibe_js = f"try {{ if (navigator.vibrate) navigator.vibrate({p_json}); }} catch(e) {{}}" if enable_vibe else ""
    push_js = (
        f"""
        try {{
            if ("Notification" in window && Notification.permission === "granted") {{
                new Notification({t_json}, {{ body: {b_json}, tag: {t_json} }});
            }}
        }} catch(e) {{}}
        """
        if enable_push
        else ""
    )
    components.html(f"<script>{vibe_js}{push_js}</script>", height=0, width=0)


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


# --- Sidebar Theme + Alerts + News + Auto-Update ---
st.sidebar.header("1. Appearance, News & Auto-Update")
theme_mode = st.sidebar.selectbox("UI Theme", ["Auto", "Dark", "Light"], index=0)
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
auto_refresh = st.sidebar.selectbox("Auto-update every", ["Off", "30s", "1m", "5m"], index=1)
run_every_val = None if auto_refresh == "Off" else auto_refresh

st.sidebar.divider()
st.sidebar.header("2. Alerts & Haptics")
enable_vibration = st.sidebar.toggle("Vibration Feedback (Entry & TP)", value=True)
enable_push = st.sidebar.toggle("Push Alerts (New Entry & TP)", value=False)
if enable_push:
    components.html(
        """
        <div style="font-family:sans-serif; padding:2px 0;">
          <button id="permBtn" style="width:100%; padding:6px 10px; border-radius:8px; border:1px solid #0284c7; background:#0284c7; color:#fff; font-size:12px; font-weight:700; cursor:pointer;">
            Enable Browser Push Alerts
          </button>
          <div id="permStatus" style="font-size:11px; color:#64748b; margin-top:4px;"></div>
        </div>
        <script>
          const btn = document.getElementById("permBtn");
          const st = document.getElementById("permStatus");
          function upd() {
            if (!("Notification" in window)) { st.textContent = "Not supported in this browser."; btn.disabled = true; return; }
            st.textContent = "Permission: " + Notification.permission;
            if (Notification.permission === "granted") { btn.textContent = "Push Alerts Enabled ✓"; btn.style.background = "#059669"; btn.style.borderColor = "#059669"; }
          }
          btn.onclick = () => { Notification.requestPermission().then(() => { upd(); if (Notification.permission === "granted") new Notification("J.A.T Ai Signal", { body: "Entry & TP push alerts are active." }); }); };
          upd();
        </script>
        """,
        height=64,
    )

is_light_ui = theme_mode == "Light"
tv_theme = "light" if is_light_ui else "dark"
plotly_template = "plotly_white" if is_light_ui else "plotly_dark"
plot_bg = "rgba(248, 250, 252, 0.88)" if is_light_ui else "rgba(10, 16, 30, 0.72)"
grid_color = "rgba(15, 23, 42, 0.12)" if is_light_ui else "rgba(148, 163, 184, 0.18)"

# --- Adaptive Light/Dark CSS Tokens ---
light_override_css = """
        .stApp {
            --bg-app: radial-gradient(circle at 12% 0%, rgba(2, 132, 199, 0.10) 0%, transparent 42%),
                        radial-gradient(circle at 90% 6%, rgba(217, 119, 6, 0.08) 0%, transparent 38%),
                        linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
            --text-main: #0f172a;
            --text-muted: #475569;
            --text-dim: #64748b;
            --border-subtle: rgba(15, 23, 42, 0.14);
            --border-accent: rgba(2, 132, 199, 0.35);
            --card-bg: linear-gradient(160deg, rgba(255, 255, 255, 0.96), rgba(241, 245, 249, 0.96));
            --box-bg: rgba(255, 255, 255, 0.94);
            --btn-bg: rgba(255, 255, 255, 0.92);
            --logo-bg-start: #e2e8f0;
            --logo-bg-end: #cbd5e1;
            --theme-color: #f8fafc;
        }
"""

auto_media_css = """
        @media (prefers-color-scheme: light) {
            .stApp {
                --bg-app: radial-gradient(circle at 12% 0%, rgba(2, 132, 199, 0.10) 0%, transparent 42%),
                            radial-gradient(circle at 90% 6%, rgba(217, 119, 6, 0.08) 0%, transparent 38%),
                            linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
                --text-main: #0f172a;
                --text-muted: #475569;
                --text-dim: #64748b;
                --border-subtle: rgba(15, 23, 42, 0.14);
                --border-accent: rgba(2, 132, 199, 0.35);
                --card-bg: linear-gradient(160deg, rgba(255, 255, 255, 0.96), rgba(241, 245, 249, 0.96));
                --box-bg: rgba(255, 255, 255, 0.94);
                --btn-bg: rgba(255, 255, 255, 0.92);
                --logo-bg-start: #e2e8f0;
                --logo-bg-end: #cbd5e1;
                --theme-color: #f8fafc;
            }
        }
"""

mode_theme_block = light_override_css if theme_mode == "Light" else (auto_media_css if theme_mode == "Auto" else "")

st.markdown(
    f"""
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="default">
    <meta name="apple-mobile-web-app-title" content="J.A.T Ai Signal [Beta]">
    <meta name="mobile-web-app-capable" content="yes">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp {{
            --bg-app: radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.12) 0%, transparent 40%),
                        radial-gradient(circle at 90% 6%, rgba(251, 191, 36, 0.08) 0%, transparent 36%),
                        linear-gradient(180deg, #070b14 0%, #04060c 100%);
            --text-main: #f1f5f9;
            --text-muted: #cbd5e1;
            --text-dim: #94a3b8;
            --border-subtle: rgba(148, 163, 184, 0.22);
            --border-accent: rgba(56, 189, 248, 0.35);
            --card-bg: linear-gradient(160deg, rgba(15, 23, 42, 0.92), rgba(7, 11, 21, 0.96));
            --box-bg: rgba(8, 13, 24, 0.92);
            --btn-bg: rgba(15, 23, 42, 0.85);
            --logo-bg-start: #0f172a;
            --logo-bg-end: #020617;
            --theme-color: #05070d;

            background: var(--bg-app);
            color: var(--text-main);
            font-family: 'Inter', sans-serif;
        }}
        {mode_theme_block}
        .block-container {{
            padding-top: 0.55rem;
            padding-left: 0.65rem;
            padding-right: 0.65rem;
            padding-bottom: 1.6rem;
        }}
        .page-header-wrap {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 7px;
            margin-bottom: 6px;
        }}
        .brand-row {{ display: flex; align-items: center; gap: 9px; }}
        .brand-logo {{ width: 34px; height: 34px; flex-shrink: 0; border-radius: 9px; box-shadow: 0 0 14px var(--border-accent); }}
        .brand-title {{ font-family: 'Orbitron', sans-serif; font-size: 0.98rem; font-weight: 900; letter-spacing: 0.05em; color: var(--text-main); line-height: 1.15; }}
        .brand-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.6rem; color: var(--text-dim); letter-spacing: 0.06em; }}
        .live-pill {{ display: inline-flex; align-items: center; gap: 5px; font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; font-weight: 700; color: #059669; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.45); padding: 2px 8px; border-radius: 999px; }}
        .pulse-dot {{ width: 6px; height: 6px; border-radius: 50%; background: #10b981; box-shadow: 0 0 8px #10b981; animation: pulse 1.2s infinite; }}
        @keyframes pulse {{ 0% {{ transform: scale(0.85); opacity: 0.6; }} 50% {{ transform: scale(1.25); opacity: 1; }} 100% {{ transform: scale(0.85); opacity: 0.6; }} }}
        .sec-head {{ display: flex; justify-content: space-between; align-items: center; margin: 6px 0 3px 0; padding-left: 6px; border-left: 2px solid #0284c7; }}
        .sec-title {{ font-family: 'Orbitron', sans-serif; font-size: 0.62rem; font-weight: 700; letter-spacing: 0.1em; color: var(--text-muted); text-transform: uppercase; }}
        .sec-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.58rem; color: var(--text-dim); }}
        div[data-testid="stSegmentedControl"] {{ margin-bottom: 0.2rem; }}
        div[data-testid="stTabs"] [role="tablist"], div[data-testid="stTabList"] {{ display: flex; justify-content: center; align-items: center; gap: 6px; width: 100%; border-bottom: 1px solid var(--border-subtle); }}
        div[data-testid="stTabs"] [role="tab"], div[data-testid="stTabList"] [role="tab"] {{ flex: 1 1 0; justify-content: center; text-align: center; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700; padding: 8px 6px; border-radius: 10px 10px 0 0; }}
        .stButton > button {{ width: 100%; min-height: 35px; padding: 0.25rem 0.6rem; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em; color: var(--text-main); background: var(--btn-bg); border: 1px solid var(--border-subtle); border-radius: 9px; }}
        .stButton > button:hover {{ border-color: #0284c7; color: #0284c7; }}
        .session-bar {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; background: var(--box-bg); border: 1px solid var(--border-accent); border-radius: 10px; padding: 6px 10px; margin: 2px 0 6px 0; font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; color: var(--text-muted); }}
        .pro-card {{ background: var(--card-bg); border-radius: 14px; padding: 11px 12px; margin: 3px 0 6px 0; border: 1px solid var(--border-subtle); text-align: center; }}
        .level-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 7px; margin: 3px 0 6px 0; }}
        .level-box {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 7px 6px; text-align: center; }}
        .level-label {{ font-size: 0.62rem; color: var(--text-dim); letter-spacing: 0.08em; font-weight: 700; }}
        .level-val {{ font-family: 'JetBrains Mono', monospace; font-size: 0.96rem; font-weight: 700; margin-top: 1px; }}
        .level-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; color: var(--text-dim); }}
        .sig-timestamp {{ font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; color: var(--text-dim); margin-top: 4px; }}
        .order-card {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 8px 11px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
        .badge-open, .badge-tp, .badge-sl {{ font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
        .badge-open {{ color: #0284c7; background: rgba(2, 132, 199, 0.14); border: 1px solid rgba(2, 132, 199, 0.4); }}
        .badge-tp {{ color: #059669; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.4); }}
        .badge-sl {{ color: #e11d48; background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(244, 63, 94, 0.4); }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- 1. Explicit Page Header ---
logo_bg_a = "#e2e8f0" if is_light_ui else "#0f172a"
logo_bg_b = "#cbd5e1" if is_light_ui else "#020617"
accent_blue = "#0284c7" if is_light_ui else "#38bdf8"
accent_amber = "#d97706" if is_light_ui else "#fbbf24"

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

# --- 2. Market Open / Close Timer ---
current_asset_key = st.session_state.get("market_selector", "GOLD") or "GOLD"
top_cfg = ASSETS[current_asset_key]
now_myt_top = datetime.now(MYT)
sess_status, sess_color, sess_countdown = get_market_session_status(top_cfg["session_mode"], now_myt_top)

st.markdown(
    f"""
    <div class="session-bar">
        <div>
            <span style="color:{sess_color}; font-weight:700;">● {sess_status}</span>
            <span> · {top_cfg['label']} ({top_cfg['session_text']})</span>
        </div>
        <div style="font-weight:700;">{sess_countdown}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 3. Front-Page Controls ---
section_headline("Market", "Select asset")
asset_key = st.segmented_control(
    "Market",
    options=list(ASSETS.keys()),
    default="GOLD",
    key="market_selector",
    format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['label']}",
    width="stretch",
    label_visibility="collapsed",
) or "GOLD"
asset_cfg = ASSETS[asset_key]

section_headline("Account Mode", "Default: Standard USD ($)")
account_mode = st.segmented_control(
    "Account Mode",
    options=["Standard USD ($)", "USD Cent (USC ¢)"],
    default="Standard USD ($)",
    width="stretch",
    label_visibility="collapsed",
) or "Standard USD ($)"

section_headline("Timeframe", "Candle interval")
timeframe = st.segmented_control(
    "Timeframe",
    options=TIMEFRAMES,
    default="1h",
    width="stretch",
    label_visibility="collapsed",
) or "1h"

section_headline("Entry Risk Level", "SL / TP & confidence")
risk_profile = st.segmented_control(
    "Entry Risk Level",
    options=["Low", "Mid", "High"],
    default="Mid",
    format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else '🔴')} {x}",
    width="stretch",
    label_visibility="collapsed",
) or "Mid"

p = RISK_PRESETS[risk_profile]
risk_pct, atr_sl_mult, risk_reward, conf_threshold = p["risk_pct"], p["atr_mult"], p["rr"], p["conf"]
ticker = asset_cfg["ticker"]
tv_symbol = asset_cfg["tv_symbol"]
period_map = {"1m": "7d", "5m": "30d", "15m": "60d", "1h": "1y", "1d": "5y"}
period = period_map[timeframe]
tv_interval_map = {"1m": "1", "5m": "5", "15m": "15", "1h": "60", "1d": "D"}
tv_interval = tv_interval_map[timeframe]


# --- Data & FX Functions ---
@st.cache_data(ttl=30)
def fetch_yf_data(sym, per, interval):
    df = yf.download(sym, period=per, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    return df


@st.cache_data(ttl=300)
def fetch_usd_myr_rate():
    try:
        fx = fetch_yf_data("MYR=X", "5d", "1h")
        if not fx.empty:
            return float(fx["Close"].iloc[-1])
    except Exception:
        pass
    return 4.1834


@st.cache_data(ttl=300)
def fetch_macro_context(per, interval):
    macro_interval = "1d" if interval in ["1m", "5m", "15m"] else interval
    dxy = fetch_yf_data("DX-Y.NYB", per, macro_interval)[["Close"]].rename(columns={"Close": "DXY"})
    tnx = fetch_yf_data("^TNX", per, macro_interval)[["Close"]].rename(columns={"Close": "TNX"})
    return dxy, tnx


@st.cache_data(ttl=300)
def fetch_news(query):
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update({
        "rate hike": -2.5, "hawkish": -2.5, "stronger dollar": -2.0, "higher yields": -2.0,
        "falls": -1.5, "slides": -1.8, "sell-off": -2.0, "bearish": -2.0, "crash": -2.5,
        "rate cut": 2.5, "dovish": 2.5, "weaker dollar": 2.0, "safe-haven": 2.2,
        "supply risk": 2.0, "opec cut": 2.2, "breakout": 2.0, "rally": 1.8,
        "surges": 2.0, "bullish": 2.0, "record high": 2.2, "etf inflow": 2.0,
    })
    articles, scores = [], []
    for entry in feed.entries[:12]:
        title = entry.get("title", "")
        comp = analyzer.polarity_scores(title)["compound"]
        label = "BULLISH" if comp >= 0.05 else ("BEARISH" if comp <= -0.05 else "NEUTRAL")
        scores.append(comp)
        articles.append({"Sentiment": label, "Score": round(comp, 2), "Headline": title})
    return pd.DataFrame(articles), float(np.mean(scores)) if scores else 0.0


# --- Sidebar Live News ---
st.sidebar.divider()
st.sidebar.header(f"📰 {asset_cfg['label']} News")
news_df, news_score = fetch_news(asset_cfg["news_query"])
news_mood = "BULLISH" if news_score >= 0.05 else ("BEARISH" if news_score <= -0.05 else "NEUTRAL")
st.sidebar.caption(f"Mood: **{news_mood}** ({news_score:+.3f}) · Weight: **{news_weight}%**")
if news_df.empty:
    st.sidebar.info("No live headlines available.")
else:
    for _, row in news_df.head(8).iterrows():
        c = "#059669" if row["Sentiment"] == "BULLISH" else ("#e11d48" if row["Sentiment"] == "BEARISH" else "#64748b")
        st.sidebar.markdown(
            f"<div style='padding:5px 0; border-bottom:1px solid rgba(148,163,184,0.18); font-size:0.78rem;'>"
            f"<span style='color:{c}; font-weight:700; font-family:JetBrains Mono;'>[{row['Sentiment']} {row['Score']:+.2f}]</span> "
            f"{row['Headline']}</div>",
            unsafe_allow_html=True,
        )

# --- Session State ---
if "orders_log" not in st.session_state:
    st.session_state.orders_log = []
if "last_signal_keys" not in st.session_state:
    st.session_state.last_signal_keys = {}
if "notified_tp_ids" not in st.session_state:
    st.session_state.notified_tp_ids = set()


def add_indicators(df, dxy_df, tnx_df, news_score_val=0.0):
    df = df.copy()
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    macd = df["Close"].ewm(span=12, adjust=False).mean() - df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD_Hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([
        df["High"] - df["Low"],
        np.abs(df["High"] - df["Close"].shift()),
        np.abs(df["Low"] - df["Close"].shift()),
    ], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(window=14).mean()
    df["ATR_Pct"] = (df["ATR"] / df["Close"].replace(0, np.nan)) * 100.0

    vol_series = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0) if "Volume" in df.columns else pd.Series(0.0, index=df.index)
    vol_sma20 = vol_series.rolling(window=20).mean().replace(0, np.nan)
    df["Vol_Ratio20"] = (vol_series / vol_sma20).fillna(1.0).clip(0.0, 5.0)
    df["Vol_Chg_1"] = vol_series.pct_change(1).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-1.0, 3.0)

    hi40 = df["High"].rolling(window=40).max()
    lo40 = df["Low"].rolling(window=40).min()
    span40 = (hi40 - lo40).replace(0, np.nan)
    df["Range_Pos40"] = ((df["Close"] - lo40) / span40).fillna(0.5)

    df["Return_1"] = df["Close"].pct_change(1)
    df["Return_3"] = df["Close"].pct_change(3)
    df["EMA_Diff"] = (df["EMA_9"] - df["EMA_21"]) / df["Close"]
    df["Price_vs_EMA50"] = (df["Close"] - df["EMA_50"]) / df["Close"]

    if dxy_df is not None and not dxy_df.empty and tnx_df is not None and not tnx_df.empty:
        df_idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        dxy_idx = dxy_df.index.tz_localize(None) if dxy_df.index.tz is not None else dxy_df.index
        tnx_idx = tnx_df.index.tz_localize(None) if tnx_df.index.tz is not None else tnx_df.index
        df["DXY_Ret"] = pd.Series(dxy_df["DXY"].values, index=dxy_idx).reindex(df_idx, method="ffill").bfill().pct_change(1).values
        df["TNX_Ret"] = pd.Series(tnx_df["TNX"].values, index=tnx_idx).reindex(df_idx, method="ffill").bfill().pct_change(1).values
    else:
        df["DXY_Ret"] = 0.0
        df["TNX_Ret"] = 0.0

    clipped_news = float(np.clip(news_score_val, -1.0, 1.0))
    df["News_Score"] = clipped_news
    df["News_Abs"] = abs(clipped_news)
    df["News_Aligned"] = np.sign(df["Return_1"].fillna(0.0)) * np.sign(clipped_news)

    next_move = df["Close"].shift(-1) - df["Close"]
    noise_band = 0.25 * df["ATR"]
    df["Target"] = (next_move > 0).astype(int)
    df["Sample_Weight"] = np.where(np.abs(next_move) >= noise_band, 1.35, 0.65)
    df.dropna(inplace=True)
    return df


FEATURES = [
    "RSI", "Return_1", "Return_3", "EMA_Diff", "Price_vs_EMA50", "MACD_Hist",
    "ATR_Pct", "Vol_Ratio20", "Vol_Chg_1", "Range_Pos40",
    "DXY_Ret", "TNX_Ret", "News_Score", "News_Abs", "News_Aligned",
]


def _make_ensemble():
    rf = RandomForestClassifier(
        n_estimators=220, max_depth=6, min_samples_leaf=5,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.05, max_depth=4, min_samples_leaf=20,
        l2_regularization=1.0, random_state=42,
    )
    return rf, hgb


def predict_signal(df, min_conf, news_score_val, news_wt_pct):
    X_all = df[FEATURES]
    y_all = df["Target"]
    w_base = df["Sample_Weight"].values

    X_train, y_train = X_all.iloc[:-1], y_all.iloc[:-1]
    n_train = len(X_train)
    decay = np.linspace(0.45, 1.0, n_train)
    sample_weights = w_base[:-1] * decay

    cv_acc = 50.0
    if n_train >= 120:
        tscv = TimeSeriesSplit(n_splits=4)
        accs = []
        for tr_idx, va_idx in tscv.split(X_train):
            if len(tr_idx) < 40 or len(va_idx) < 10:
                continue
            rf_cv, hgb_cv = _make_ensemble()
            rf_cv.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx], sample_weight=sample_weights[tr_idx])
            hgb_cv.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx], sample_weight=sample_weights[tr_idx])
            p_va = 0.5 * rf_cv.predict_proba(X_train.iloc[va_idx])[:, 1] + 0.5 * hgb_cv.predict_proba(X_train.iloc[va_idx])[:, 1]
            accs.append(float(np.mean((p_va >= 0.5).astype(int) == y_train.iloc[va_idx].values)))
        if accs:
            cv_acc = float(np.mean(accs)) * 100.0

    rf, hgb = _make_ensemble()
    rf.fit(X_train, y_train, sample_weight=sample_weights)
    hgb.fit(X_train, y_train, sample_weight=sample_weights)

    x_last = X_all.iloc[[-1]]
    ml_prob_up = 0.5 * float(rf.predict_proba(x_last)[0][1]) + 0.5 * float(hgb.predict_proba(x_last)[0][1])

    news_prob_up = (news_score_val + 1.0) / 2.0
    w = news_wt_pct / 100.0
    combined = (1.0 - w) * ml_prob_up + w * news_prob_up
    thresh = min_conf / 100.0

    if combined >= thresh:
        return "BUY", combined * 100.0, ml_prob_up * 100.0, cv_acc
    elif combined <= (1.0 - thresh):
        return "SELL", (1.0 - combined) * 100.0, ml_prob_up * 100.0, cv_acc
    return "WAIT", max(combined, 1.0 - combined) * 100.0, ml_prob_up * 100.0, cv_acc


def compute_smart_sl_distance(df, idx, direction, atr_mult, pip_size=0.1):
    row = df.iloc[idx]
    entry = float(row["Close"])
    atr = float(row["ATR"])
    if atr <= 0:
        return max(pip_size * 5, entry * 0.002)

    atr_dist = atr * atr_mult
    win = df.iloc[max(0, idx - 20):idx + 1]
    buffer_dist = max(0.25 * atr, pip_size * 2)

    if direction == "BUY":
        swing_low = float(win["Low"].min())
        struct_dist = max(0.0, (entry - swing_low) + buffer_dist)
    else:
        swing_high = float(win["High"].max())
        struct_dist = max(0.0, (swing_high - entry) + buffer_dist)

    blended = 0.65 * atr_dist + 0.35 * struct_dist
    return float(np.clip(blended, 0.80 * atr, 2.50 * atr))


def analyze_current_trend(df):
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    close = float(latest["Close"])
    ema9, ema21, ema50 = float(latest["EMA_9"]), float(latest["EMA_21"]), float(latest["EMA_50"])
    rsi = float(latest["RSI"])
    macd_h, prev_macd_h = float(latest["MACD_Hist"]), float(prev["MACD_Hist"])
    atr = float(latest["ATR"])
    atr_pct = (atr / close) * 100.0 if close > 0 else 0.0

    vol_series = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0) if "Volume" in df.columns else pd.Series(0.0, index=df.index)
    vol_curr = float(vol_series.iloc[-1])
    vol_prev = float(vol_series.iloc[-2])
    vol_sma20 = float(vol_series.tail(20).mean()) if len(vol_series) >= 1 else 0.0
    vol_chg_pct = ((vol_curr - vol_prev) / vol_prev) * 100.0 if vol_prev > 0 else 0.0
    if vol_sma20 <= 0 and vol_curr <= 0:
        vol_status = "No Feed"
    elif vol_curr >= vol_sma20 * 1.5:
        vol_status = "Spike"
    elif vol_curr >= vol_sma20 * 1.1:
        vol_status = "Elevated"
    elif vol_curr <= vol_sma20 * 0.6:
        vol_status = "Dry"
    else:
        vol_status = "Normal"

    window = df.tail(40)
    swing_high, swing_low = float(window["High"].max()), float(window["Low"].min())
    dist_res_pct = ((swing_high - close) / close) * 100.0
    dist_sup_pct = ((close - swing_low) / close) * 100.0

    if close > ema9 > ema21 > ema50:
        regime, reg_color, bias = "STRONG UPTREND", "#10b981", "BULLISH"
    elif close > ema21 and ema9 >= ema21:
        regime, reg_color, bias = "BULLISH RECOVERY", "#34d399", "BULLISH"
    elif close < ema9 < ema21 < ema50:
        regime, reg_color, bias = "STRONG DOWNTREND", "#f43f5e", "BEARISH"
    elif close < ema21 and ema9 <= ema21:
        regime, reg_color, bias = "BEARISH PULLBACK", "#fb7185", "BEARISH"
    else:
        regime, reg_color, bias = "SIDEWAYS / CHOP", "#f59e0b", "NEUTRAL"

    if macd_h > 0 and macd_h > prev_macd_h:
        mom_text = "Accelerating Bullish"
    elif macd_h > 0:
        mom_text = "Cooling Bullish"
    elif macd_h < 0 and macd_h < prev_macd_h:
        mom_text = "Accelerating Bearish"
    else:
        mom_text = "Easing Bearish"

    if regime == "STRONG UPTREND":
        if rsi >= 70:
            strat_name, strat_risk = "Wait for Pullback (Overbought)", "Low"
            strat_note = f"Trend is bullish, but RSI ({rsi:.1f}) is stretched. Avoid chasing highs; look for BUY entries near EMA21 (${ema21:,.2f}) or support (${swing_low:,.2f})."
        else:
            strat_name, strat_risk = "Buy the Dip (Trend Continuation)", "Mid"
            strat_note = f"Price is stacked above EMA9/21/50 with {mom_text.lower()} momentum. Favor BUY setups on pullbacks toward EMA9 (${ema9:,.2f})–EMA21 (${ema21:,.2f})."
    elif regime == "STRONG DOWNTREND":
        if rsi <= 30:
            strat_name, strat_risk = "Caution: Oversold Downtrend", "Low"
            strat_note = f"Downtrend is intact, but RSI ({rsi:.1f}) is oversold—watch for sharp relief bounces. Avoid chasing shorts into support (${swing_low:,.2f})."
        else:
            strat_name, strat_risk = "Sell the Rally (Trend Continuation)", "Mid"
            strat_note = f"Price is below EMA9/21/50 with {mom_text.lower()} momentum. Favor SELL entries on retests of EMA9 (${ema9:,.2f})–EMA21 (${ema21:,.2f})."
    elif regime in ("BULLISH RECOVERY", "BEARISH PULLBACK"):
        strat_name, strat_risk = "Breakout / Confirmation Entry", "Low"
        target_lvl = swing_high if bias == "BULLISH" else swing_low
        strat_note = f"Mixed EMA alignment ({regime.title()}). Wait for a candle close beyond ${target_lvl:,.2f} or align with your AI SIGNAL tab before sizing up."
    else:
        strat_name, strat_risk = "Range Fade / Stand Aside", "Low"
        strat_note = f"Market is consolidating between ${swing_low:,.2f} and ${swing_high:,.2f}. Keep risk at Low or WAIT for a clean breakout above/below the range."

    if atr_pct >= 1.5:
        strat_note += f" High volatility (ATR {atr_pct:.2f}%): use structure-aware ATR stops."

    return {
        "regime": regime, "reg_color": reg_color, "bias": bias, "mom_text": mom_text,
        "rsi": rsi, "atr": atr, "atr_pct": atr_pct, "ema9": ema9, "ema21": ema21, "ema50": ema50,
        "swing_high": swing_high, "swing_low": swing_low, "dist_res_pct": dist_res_pct, "dist_sup_pct": dist_sup_pct,
        "strat_name": strat_name, "strat_risk": strat_risk, "strat_note": strat_note,
        "vol_curr": vol_curr, "vol_prev": vol_prev, "vol_chg_pct": vol_chg_pct, "vol_sma20": vol_sma20,
        "vol_status": vol_status, "vol_series": vol_series,
    }


@st.cache_data(ttl=10)
def fetch_binance_l2_book(symbol: str = "BTCUSDT", limit: int = 1000):
    try:
        resp = requests.get("https://api.binance.com/api/v3/depth", params={"symbol": symbol, "limit": limit}, timeout=6)
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"
        data = resp.json()
        return {"bids": [(float(p), float(q)) for p, q in data.get("bids", [])], "asks": [(float(p), float(q)) for p, q in data.get("asks", [])]}, None
    except Exception as exc:
        return None, str(exc)


@st.cache_data(ttl=120)
def compute_mtf_sr_zones(sym: str, lookback_bars: int = 40):
    specs = [("15m", "5d", "15m"), ("1h", "1mo", "1h"), ("1d", "6mo", "1d")]
    zones = []
    for label, per, interval in specs:
        try:
            d = fetch_yf_data(sym, per, interval)
            if d is None or len(d) < 10:
                continue
            w = d.tail(lookback_bars)
            zones.append({"TF": label, "Type": "SUPPORT", "Level": float(w["Low"].min())})
            zones.append({"TF": label, "Type": "RESISTANCE", "Level": float(w["High"].max())})
        except Exception:
            continue
    return zones


def map_resting_liquidity_to_zones(zones, book, band_pct: float = 0.25):
    rows = []
    for z in zones:
        lvl = z["Level"]
        lo, hi = lvl * (1 - band_pct / 100.0), lvl * (1 + band_pct / 100.0)
        bid_qty = sum(q for p, q in book["bids"] if lo <= p <= hi)
        ask_qty = sum(q for p, q in book["asks"] if lo <= p <= hi)
        total = bid_qty + ask_qty
        rows.append({
            "TF": z["TF"], "Zone": z["Type"], "Price ($)": round(lvl, 2),
            "Resting Bids (BUY)": round(bid_qty, 4), "Resting Asks (SELL)": round(ask_qty, 4),
            "Bid Share %": round((bid_qty / total * 100.0) if total > 0 else 0.0, 1),
        })
    return pd.DataFrame(rows)


def build_risk_orders_from_history(df, asset_label, tf_str):
    orders = []
    sample_indices = list(range(max(20, len(df) - 36), len(df) - 1, 6)) + [len(df) - 1]
    pip_size = PIP_SIZE_BY_LABEL.get(asset_label, 0.1)

    for idx in sample_indices:
        row = df.iloc[idx]
        entry = float(row["Close"])
        atr = float(row["ATR"])
        if atr <= 0:
            continue
        direction = "BUY" if float(row["MACD_Hist"]) >= 0 else "SELL"
        ts_myt = datetime.now(MYT) - timedelta(hours=(len(df) - 1 - idx))

        for r_name, r_cfg in RISK_PRESETS.items():
            sl_dist = compute_smart_sl_distance(df, idx, direction, r_cfg["atr_mult"], pip_size=pip_size)
            tp_dist = sl_dist * r_cfg["rr"]
            sl = entry - sl_dist if direction == "BUY" else entry + sl_dist
            tp = entry + tp_dist if direction == "BUY" else entry - tp_dist

            status, r_pnl, exit_price = "OPEN", 0.0, float(df.iloc[-1]["Close"])
            for j in range(idx + 1, len(df)):
                hi, lo = float(df.iloc[j]["High"]), float(df.iloc[j]["Low"])
                if direction == "BUY":
                    if lo <= sl:
                        status, r_pnl, exit_price = "CLOSED (SL)", -1.0, sl
                        break
                    if hi >= tp:
                        status, r_pnl, exit_price = "CLOSED (TP)", r_cfg["rr"], tp
                        break
                else:
                    if hi >= sl:
                        status, r_pnl, exit_price = "CLOSED (SL)", -1.0, sl
                        break
                    if lo <= tp:
                        status, r_pnl, exit_price = "CLOSED (TP)", r_cfg["rr"], tp
                        break

            move = (exit_price - entry) if direction == "BUY" else (entry - exit_price)
            if status == "OPEN":
                r_pnl = round(move / sl_dist, 2)
            pips_val = round(move / pip_size, 1)

            orders.append({
                "id": f"{asset_label}_{tf_str}_{r_name}_{idx}",
                "Date": ts_myt.strftime("%Y-%m-%d"),
                "Time (MYT)": ts_myt.strftime("%I:%M %p"),
                "Asset": asset_label,
                "TF": tf_str,
                "Risk": r_name,
                "Side": direction,
                "Entry": round(entry, 2),
                "SL": round(sl, 2),
                "TP": round(tp, 2),
                "Status": status,
                "R_PnL": round(r_pnl, 2),
                "Pips": pips_val,
                "Risk_Pct": r_cfg["risk_pct"],
            })
    return orders


def render_live_ticker(entry_usd, usd_myr, is_cent, accent, label, tf_str, light_mode: bool):
    tick_step = max(entry_usd * 0.00018, 0.01)
    bar_secs = TF_SECONDS.get(tf_str, 3600)
    card_bg = "linear-gradient(135deg, rgba(255,255,255,0.97), rgba(241,245,249,0.97))" if light_mode else "linear-gradient(135deg, rgba(15,23,42,0.96), rgba(5,9,18,0.96))"
    text_fg = "#0f172a" if light_mode else "#e2e8f0"
    muted_fg = "#475569" if light_mode else "#94a3b8"
    track_bg = "rgba(15,23,42,0.12)" if light_mode else "rgba(30,41,59,0.9)"
    fx_color = "#0284c7" if light_mode else "#38bdf8"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; padding:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{text_fg}; }}
        .wrap {{ background:{card_bg}; border:1px solid {accent}88; border-radius:12px; padding:9px 12px; }}
        .top {{ display:flex; justify-content:space-between; align-items:center; }}
        .price {{ font-family:'Orbitron',sans-serif; font-size:1.25rem; font-weight:900; }}
        .sub {{ font-size:0.64rem; color:{muted_fg}; }}
        .bar-wrap {{ margin-top:7px; display:flex; align-items:center; gap:8px; font-size:0.62rem; }}
        .bar-track {{ flex:1; height:5px; border-radius:999px; background:{track_bg}; overflow:hidden; }}
        .bar-fill {{ height:100%; width:0%; background:linear-gradient(90deg,{fx_color},{accent}); transition:width 0.25s linear; }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div class="top">
          <div>
            <div style="font-size:0.6rem; color:{accent}; letter-spacing:0.1em; font-weight:700;">{label.upper()} TICK</div>
            <div id="p" class="price" style="color:#059669;">${entry_usd:,.2f}</div>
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
          <span id="cd" style="color:{text_fg}; font-weight:700; min-width:58px; text-align:right;">--:--</span>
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
        }}, 850);

        function fmtSec(s) {{
          s = Math.max(0, Math.floor(s));
          const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
          if (h > 0) return String(h).padStart(2,'0') + ":" + String(m).padStart(2,'0') + ":" + String(sec).padStart(2,'0');
          return String(m).padStart(2,'0') + ":" + String(sec).padStart(2,'0');
        }}
        function tickClock() {{
          const nowSec = Math.floor(Date.now() / 1000), elapsed = nowSec % barSec, rem = barSec - elapsed;
          document.getElementById("bar").style.width = Math.min(100, Math.max(0, (elapsed / barSec) * 100)).toFixed(1) + "%";
          document.getElementById("cd").textContent = fmtSec(rem);
        }}
        tickClock();
        setInterval(tickClock, 1000);
      </script>
    </body>
    </html>
    """
    components.html(html, height=96)


def render_tradingview(sym, interval, tv_theme_mode: str):
    html = f"""
    <div style="height:390px;width:100%;">
      <div id="tv_pro" style="height:390px;width:100%;"></div>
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
    components.html(html, height=402)


# --- Fetch Core Market Data ---
usd_myr = fetch_usd_myr_rate()
is_cent = account_mode == "USD Cent (USC ¢)"
raw_df = fetch_yf_data(ticker, period, timeframe)

if len(raw_df) < 80:
    st.error("Not enough candles returned right now. Try switching timeframe or refreshing.")
    st.stop()

dxy_df, tnx_df = fetch_macro_context(period, timeframe)
df = add_indicators(raw_df, dxy_df, tnx_df, news_score_val=news_score)

seeded_orders = build_risk_orders_from_history(df, asset_cfg["label"], timeframe)
existing_ids = {o["id"] for o in st.session_state.orders_log}
for o in seeded_orders:
    if o["id"] not in existing_ids:
        st.session_state.orders_log.append(o)


# --- Auto-Updating Signal Fragment ---
@st.fragment(run_every=run_every_val)
def live_terminal_panel():
    now_myt = datetime.now(MYT)
    signal, confidence, ml_up_prob, cv_acc = predict_signal(df, conf_threshold, news_score, news_weight)

    last_idx = len(df) - 1
    latest = df.iloc[last_idx]
    candle_str = str(df.index[last_idx])
    entry = float(latest["Close"])
    atr = float(latest["ATR"])
    pip_size = asset_cfg["pip_size"]

    # Check open orders for live TP hit and trigger vibration/push
    for o in st.session_state.orders_log:
        if o["Status"] == "OPEN" and o["Asset"] == asset_cfg["label"]:
            hit_tp = (o["Side"] == "BUY" and entry >= float(o["TP"])) or (o["Side"] == "SELL" and entry <= float(o["TP"]))
            if hit_tp and o["id"] not in st.session_state.notified_tp_ids:
                o["Status"] = "CLOSED (TP)"
                o["R_PnL"] = round(RISK_PRESETS.get(o["Risk"], {}).get("rr", 2.0), 2)
                st.session_state.notified_tp_ids.add(o["id"])
                tp_msg = f"{o['Side']} {o['Asset']} ({o['Risk']}) hit TP @ ${o['TP']:,.2f}"
                st.toast(f"🎯 TP HIT · {tp_msg}", icon="🎯")
                trigger_client_alert("TP HIT 🎯", tp_msg, [180, 80, 180, 80, 260], enable_vibration, enable_push)

    if signal == "BUY":
        sl_dist = compute_smart_sl_distance(df, last_idx, "BUY", atr_sl_mult, pip_size=pip_size)
        tp_dist = sl_dist * risk_reward
        border_c, txt_c = "#059669", "#059669"
        sl, tp1, tp2 = entry - sl_dist, entry + tp_dist * 0.5, entry + tp_dist
    elif signal == "SELL":
        sl_dist = compute_smart_sl_distance(df, last_idx, "SELL", atr_sl_mult, pip_size=pip_size)
        tp_dist = sl_dist * risk_reward
        border_c, txt_c = "#e11d48", "#e11d48"
        sl, tp1, tp2 = entry + sl_dist, entry - tp_dist * 0.5, entry - tp_dist
    else:
        border_c, txt_c = "rgba(148,163,184,0.45)", "#64748b"
        sl = tp1 = tp2 = None

    state_key = f"{asset_key}_{timeframe}_{risk_profile}"
    cur_sig_id = f"{signal}_{candle_str}"
    if signal in ["BUY", "SELL"] and st.session_state.last_signal_keys.get(state_key) != cur_sig_id:
        st.session_state.last_signal_keys[state_key] = cur_sig_id
        order_id = f"LIVE_{asset_key}_{timeframe}_{risk_profile}_{candle_str}"
        if all(o["id"] != order_id for o in st.session_state.orders_log):
            st.session_state.orders_log.insert(0, {
                "id": order_id, "Date": now_myt.strftime("%Y-%m-%d"), "Time (MYT)": now_myt.strftime("%I:%M %p"),
                "Asset": asset_cfg["label"], "TF": timeframe, "Risk": risk_profile, "Side": signal,
                "Entry": round(entry, 2), "SL": round(sl, 2), "TP": round(tp2, 2),
                "Status": "OPEN", "R_PnL": 0.0, "Pips": 0.0, "Risk_Pct": risk_pct,
            })
            entry_msg = f"{signal} {asset_cfg['label']} ({risk_profile}) @ ${entry:,.2f} | SL ${sl:,.2f} | TP ${tp2:,.2f}"
            st.toast(f"NEW {signal} ({risk_profile}) · {asset_cfg['label']} @ ${entry:,.2f}", icon="⚡")
            trigger_client_alert(f"NEW {signal} ENTRY ⚡", entry_msg, [140, 60, 140], enable_vibration, enable_push)

    section_headline("Live Price & FX", f"{asset_cfg['ticker']} · Bar Countdown")
    render_live_ticker(entry, usd_myr, is_cent, asset_cfg["accent"], asset_cfg["label"], timeframe, is_light_ui)

    section_headline("AI Signal Output", f"Auto {auto_refresh} · CV {cv_acc:.1f}%")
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
            <div class="sig-timestamp">
                WF-CV {cv_acc:.1f}% · {now_myt.strftime('%d %b %Y %I:%M:%S %p')} MYT
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_headline("Execution Levels", f"R:R 1:{risk_reward} · Smart SL ({atr_sl_mult}x ATR+S/R)")
    if sl is not None:
        st.markdown(
            f"""
            <div class="level-grid">
                <div class="level-box" style="border-color:rgba(2,132,199,0.4);"><div class="level-label">ENTRY</div><div class="level-val" style="color:{accent_blue};">${entry:,.2f}</div><div class="level-sub">RM {entry * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(225,29,72,0.45);"><div class="level-label">SL (SMART)</div><div class="level-val" style="color:#e11d48;">${sl:,.2f}</div><div class="level-sub">RM {sl * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(5,150,105,0.4);"><div class="level-label">TP1</div><div class="level-val" style="color:#10b981;">${tp1:,.2f}</div><div class="level-sub">RM {tp1 * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(5,150,105,0.65);"><div class="level-label">TP2 ({risk_reward}R)</div><div class="level-val" style="color:#059669;">${tp2:,.2f}</div><div class="level-sub">RM {tp2 * usd_myr:,.2f}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Price **${entry:,.2f}** (RM {entry*usd_myr:,.2f}) · ATR **${atr:.2f}** · Need ≥{conf_threshold}% conf.")

    section_headline("Quick Actions", "Manual refresh")
    if st.button("↻ REFRESH"):
        st.cache_data.clear()
        st.rerun()


# --- Pro Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["⚡ SIGNAL", "📊 CHART", "📈 PERF", "🕒 ORDERS"])

with tab1:
    live_terminal_panel()

with tab2:
    section_headline("Live Chart", f"{tv_symbol} · {timeframe} · {sess_status}")
    render_tradingview(tv_symbol, tv_interval, tv_theme)

    section_headline("Live Resting Liquidity (M-TF S/R)", "BUY = Resting Bids · SELL = Resting Asks (Separate from Executed Flow)")
    band_pct = st.slider("Liquidity Band Around Each S/R Zone (±%)", 0.10, 1.00, 0.25, 0.05, key="liq_band_pct")
    mtf_zones = compute_mtf_sr_zones(asset_cfg["ticker"])

    if asset_key == "BITCOIN":
        book, book_err = fetch_binance_l2_book("BTCUSDT", limit=1000)
        if book_err or not book:
            st.warning(f"Live L2 order book unavailable right now: {book_err}")
        elif not mtf_zones:
            st.info("Could not compute multi-timeframe S/R zones right now.")
        else:
            liq_df = map_resting_liquidity_to_zones(mtf_zones, book, band_pct=band_pct)
            tot_bids, tot_asks = float(liq_df["Resting Bids (BUY)"].sum()), float(liq_df["Resting Asks (SELL)"].sum())
            pressure = (tot_bids / (tot_bids + tot_asks)) if (tot_bids + tot_asks) > 0 else 0.5
            l1, l2, l3 = st.columns(3)
            l1.metric("Total Resting Bids (BUY)", f"{tot_bids:,.3f} BTC", "Limit Buy Depth")
            l2.metric("Total Resting Asks (SELL)", f"{tot_asks:,.3f} BTC", "Limit Sell Depth")
            l3.metric("Book Pressure (Bid Ratio)", f"{pressure:.2f}", "0 = Ask · 1 = Bid")
            st.dataframe(liq_df, use_container_width=True, hide_index=True)
            liq_labels = [f"{r['TF']} {r['Zone'][:3]} ${r['Price ($)']:,.0f}" for _, r in liq_df.iterrows()]
            liq_fig = go.Figure([
                go.Bar(name="Resting Bids (BUY)", x=liq_labels, y=liq_df["Resting Bids (BUY)"], marker_color="#10b981"),
                go.Bar(name="Resting Asks (SELL)", x=liq_labels, y=liq_df["Resting Asks (SELL)"], marker_color="#f43f5e"),
            ])
            liq_fig.update_layout(
                barmode="group", template=plotly_template, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg,
                height=190, margin=dict(l=6, r=6, t=14, b=6),
                legend=dict(orientation="h", y=1.16, x=1, xanchor="right", font=dict(size=10)), yaxis_title="BTC Depth",
            )
            st.plotly_chart(liq_fig, use_container_width=True)
            st.caption("Source: Binance Spot L2 Depth (`BTCUSDT`, top 1,000 levels). Separate from executed volume below.")
    else:
        st.info(
            f"**{asset_cfg['label']} (`{asset_cfg['ticker']}`) has no live Level 2 resting order book in `yfinance`.** "
            "Below are multi-timeframe S/R price zones only; see **Executed Flow (Volume Analysis)** underneath."
        )
        if mtf_zones:
            st.dataframe(pd.DataFrame(mtf_zones), use_container_width=True, hide_index=True)

    ta = analyze_current_trend(df)

    section_headline("Executed Flow (Volume Analysis)", f"{asset_cfg['label']} · Current vs Previous")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Current Vol", _fmt_vol(ta["vol_curr"]), ta["vol_status"])
    v2.metric("Previous Vol", _fmt_vol(ta["vol_prev"]), f"SMA20 {_fmt_vol(ta['vol_sma20'])}")
    v3.metric("Δ vs Prev", f"{ta['vol_chg_pct']:+.1f}%", "Higher" if ta["vol_chg_pct"] >= 0 else "Lower")
    v4.metric("Vol Ratio", f"{(ta['vol_curr'] / ta['vol_sma20']):.2f}x" if ta["vol_sma20"] > 0 else "—", "vs 20-bar avg")

    vol_tail = ta["vol_series"].tail(20)
    close_tail = df["Close"].tail(20)
    v_colors = ["#10b981" if c >= p else "#f43f5e" for c, p in zip(close_tail, close_tail.shift(1).fillna(close_tail))]
    vol_fig = go.Figure(data=[go.Bar(
        x=list(range(1, len(vol_tail) + 1)), y=vol_tail.values, marker_color=v_colors,
        hovertemplate="<b>Bar -%{customdata}</b><br>Volume: <b>%{y:,.0f}</b><extra></extra>",
        customdata=list(range(len(vol_tail), 0, -1)),
    )])
    if ta["vol_sma20"] > 0:
        vol_fig.add_hline(y=ta["vol_sma20"], line_dash="dot", line_color=accent_blue, annotation_text="SMA20", annotation_position="top left")
    vol_fig.update_layout(
        template=plotly_template, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg,
        height=155, margin=dict(l=6, r=6, t=12, b=6), xaxis_title="Last 20 Bars", yaxis_title="Vol",
    )
    st.plotly_chart(vol_fig, use_container_width=True)

    section_headline("Trend Analytics", f"{asset_cfg['label']} · {timeframe} · Live Snapshot")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Trend", ta["bias"], ta["regime"].replace("STRONG ", ""))
    m2.metric("RSI (14)", f"{ta['rsi']:.1f}", "Overbought" if ta["rsi"] >= 70 else ("Oversold" if ta["rsi"] <= 30 else "Neutral"))
    m3.metric("ATR Volatility", f"${ta['atr']:,.2f}", f"{ta['atr_pct']:.2f}% / bar")
    m4.metric("Momentum", "Bull" if "Bullish" in ta["mom_text"] else "Bear", ta["mom_text"].split()[0])

    st.markdown(
        f"""
        <div class="level-grid">
            <div class="level-box" style="border-color:rgba(16,185,129,0.4);"><div class="level-label">SWING SUPPORT (40 BAR)</div><div class="level-val" style="color:#059669;">${ta['swing_low']:,.2f}</div><div class="level-sub">-{ta['dist_sup_pct']:.2f}% from price</div></div>
            <div class="level-box" style="border-color:rgba(225,29,72,0.4);"><div class="level-label">SWING RESISTANCE (40 BAR)</div><div class="level-val" style="color:#e11d48;">${ta['swing_high']:,.2f}</div><div class="level-sub">+{ta['dist_res_pct']:.2f}% from price</div></div>
        </div>
        <div class="session-bar">
            <span>EMA9 <b>${ta['ema9']:,.2f}</b></span>
            <span>EMA21 <b style="color:{accent_blue};">${ta['ema21']:,.2f}</b></span>
            <span>EMA50 <b style="color:{accent_amber};">${ta['ema50']:,.2f}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_headline("Recommended Strategy", f"Suggested Risk: {ta['strat_risk']}")
    st.markdown(
        f"""
        <div class="pro-card" style="border-color:{ta['reg_color']}; text-align:left; padding:10px 12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                <span style="font-family:'Orbitron',sans-serif; font-size:0.86rem; font-weight:800; color:{ta['reg_color']};">{ta['strat_name']}</span>
                <span class="badge-open">{ta['strat_risk'].upper()} RISK</span>
            </div>
            <div style="font-size:0.78rem; line-height:1.45;">{ta['strat_note']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab3:
    section_headline("Performance Analytics", "Filter by risk tier")
    orders_df = pd.DataFrame(st.session_state.orders_log)

    if not orders_df.empty and "Pips" not in orders_df.columns:
        orders_df["Pips"] = 0.0
    elif not orders_df.empty:
        orders_df["Pips"] = pd.to_numeric(orders_df["Pips"], errors="coerce").fillna(0.0)

    risk_filter = st.segmented_control("Performance Risk Filter", options=["All", "Low", "Mid", "High"], default="All", width="stretch", label_visibility="collapsed") or "All"
    filtered = orders_df if risk_filter == "All" else orders_df[orders_df["Risk"] == risk_filter]
    if filtered.empty:
        st.info("No orders in this filter yet.")
    else:
        closed_df = filtered[filtered["Status"] != "OPEN"]
        open_df = filtered[filtered["Status"] == "OPEN"]
        tp_df = filtered[filtered["Status"] == "CLOSED (TP)"]
        sl_df = filtered[filtered["Status"] == "CLOSED (SL)"]

        total_orders, closed_count = len(filtered), len(closed_df)
        tp_count, sl_count, open_count = len(tp_df), len(sl_df), len(open_df)
        win_pct = (tp_count / closed_count * 100.0) if closed_count else 0.0
        loss_pct = (sl_count / closed_count * 100.0) if closed_count else 0.0
        total_r = filtered["R_PnL"].sum()
        closed_r = closed_df["R_PnL"].sum() if closed_count else 0.0

        pips_gained = float(filtered.loc[filtered["Pips"] > 0, "Pips"].sum())
        pips_lost = float(filtered.loc[filtered["Pips"] < 0, "Pips"].sum())
        net_pips = float(filtered["Pips"].sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Win %", f"{win_pct:.1f}%", f"{tp_count} TP")
        k2.metric("Loss %", f"{loss_pct:.1f}%", f"{sl_count} SL")
        k3.metric("Open/Cl", f"{open_count}/{closed_count}", f"{total_orders}")
        k4.metric("Net R", f"{total_r:+.2f}R", f"{closed_r:+.2f}R")

        section_headline("Pips Breakdown", "Previous signals gain / loss")
        p1, p2, p3 = st.columns(3)
        p1.metric("Pips Gained", f"+{pips_gained:,.1f}", "Winning moves")
        p2.metric("Pips Lost", f"{pips_lost:,.1f}", "Losing moves")
        p3.metric("Net Pips", f"{net_pips:+,.1f}", "Cumulative")

        tp_s, sl_s, op_s = tp_count / total_orders * 100, sl_count / total_orders * 100, open_count / total_orders * 100
        st.markdown(
            f"""
            <div style="margin:6px 0 10px 0;">
                <div style="display:flex; justify-content:space-between; font-family:'JetBrains Mono',monospace; font-size:0.64rem; margin-bottom:3px;">
                    <span style="color:#059669;">TP {tp_s:.0f}%</span>
                    <span style="color:#e11d48;">SL {sl_s:.0f}%</span>
                    <span style="color:{accent_blue};">OPEN {op_s:.0f}%</span>
                </div>
                <div style="display:flex; height:6px; border-radius:999px; overflow:hidden; background:{grid_color};">
                    <div style="width:{tp_s:.1f}%; background:#10b981;"></div>
                    <div style="width:{sl_s:.1f}%; background:#f43f5e;"></div>
                    <div style="width:{op_s:.1f}%; background:#38bdf8;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        eq = filtered.sort_values(["Date", "Time (MYT)"]).reset_index(drop=True).copy()
        eq["Trade_No"] = eq.index + 1
        eq["Cum_R"] = eq["R_PnL"].cumsum()

        fig = go.Figure()
        fig.add_hline(y=0, line_dash="dot", line_color=grid_color)
        fig.add_trace(go.Scatter(x=eq["Trade_No"], y=eq["Cum_R"], mode="lines", line=dict(color="#64748b", width=2), hoverinfo="skip", showlegend=False))
        for status_key, label, color, symbol in [
            ("CLOSED (TP)", "TP", "#10b981", "diamond"),
            ("CLOSED (SL)", "SL", "#f43f5e", "x"),
            ("OPEN", "Open", "#38bdf8", "circle"),
        ]:
            sub = eq[eq["Status"] == status_key]
            if not sub.empty:
                fig.add_trace(go.Scatter(
                    x=sub["Trade_No"], y=sub["Cum_R"], mode="markers",
                    marker=dict(color=color, size=8, symbol=symbol), name=label,
                    customdata=np.stack([sub["Asset"], sub["Side"], sub["Risk"], sub["R_PnL"], sub["Pips"], sub["Entry"], sub["SL"], sub["TP"]], axis=-1),
                    hovertemplate="<b>%{customdata[0]} · %{customdata[1]} (%{customdata[2]})</b><br>E $%{customdata[5]:,.2f} · SL $%{customdata[6]:,.2f} · TP $%{customdata[7]:,.2f}<br>P/L %{customdata[3]:+.2f}R (<b>%{customdata[4]:+.1f} pips</b>) · Cum %{y:+.2f}R<extra></extra>",
                ))
        fig.update_layout(
            template=plotly_template, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg,
            height=230, margin=dict(l=6, r=6, t=26, b=6),
            legend=dict(orientation="h", y=1.12, x=1, xanchor="right", font=dict(size=10)),
        )
        st.plotly_chart(fig, use_container_width=True)

        section_headline("Pips Per Signal", "Green = Gain · Red = Loss")
        bar_colors = ["#10b981" if v >= 0 else "#f43f5e" for v in eq["Pips"]]
        pip_fig = go.Figure(data=[go.Bar(
            x=eq["Trade_No"], y=eq["Pips"], marker_color=bar_colors,
            customdata=np.stack([eq["Asset"], eq["Side"], eq["Risk"], eq["Status"]], axis=-1),
            hovertemplate="<b>#%{x} %{customdata[0]} · %{customdata[1]} (%{customdata[2]})</b><br>Status: %{customdata[3]}<br><b>%{y:+.1f} pips</b><extra></extra>",
        )])
        pip_fig.add_hline(y=0, line_dash="dot", line_color=grid_color)
        pip_fig.update_layout(
            template=plotly_template, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg,
            height=190, margin=dict(l=6, r=6, t=10, b=6), yaxis_title="Pips", xaxis_title="Signal #",
        )
        st.plotly_chart(pip_fig, use_container_width=True)

        c_left, c_right = st.columns([1, 1.4])
        with c_left:
            donut = go.Figure(data=[go.Pie(
                labels=["TP", "SL", "Open"], values=[tp_count, sl_count, open_count], hole=0.64,
                marker=dict(colors=["#10b981", "#f43f5e", "#38bdf8"]), textinfo="percent", textfont=dict(size=10),
            )])
            donut.update_layout(
                template=plotly_template, paper_bgcolor="rgba(0,0,0,0)", height=185,
                margin=dict(l=2, r=2, t=6, b=2), showlegend=False,
                annotations=[dict(text=f"{win_pct:.0f}%", x=0.5, y=0.5, font_size=13, showarrow=False, font_color="#059669")],
            )
            st.plotly_chart(donut, use_container_width=True)
        with c_right:
            rows = []
            for r_lvl in ["Low", "Mid", "High"]:
                sub = orders_df[orders_df["Risk"] == r_lvl]
                if sub.empty:
                    continue
                r_tp, r_sl, r_op = (sub["Status"] == "CLOSED (TP)").sum(), (sub["Status"] == "CLOSED (SL)").sum(), (sub["Status"] == "OPEN").sum()
                r_cl = r_tp + r_sl
                rows.append({
                    "Risk": r_lvl, "Op": int(r_op), "TP": int(r_tp), "SL": int(r_sl),
                    "Win": f"{r_tp/r_cl*100:.0f}%" if r_cl else "—",
                    "Pips": f"{sub['Pips'].sum():+.1f}",
                    "R": f"{sub['R_PnL'].sum():+.2f}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab4:
    section_headline("Order History", "Filter by state & risk")
    orders_df = pd.DataFrame(st.session_state.orders_log)
    if not orders_df.empty and "Pips" not in orders_df.columns:
        orders_df["Pips"] = 0.0
    f1, f2 = st.columns(2)
    status_tab = f1.selectbox("State", ["All", "OPEN", "CLOSED (TP)", "CLOSED (SL)"], label_visibility="collapsed")
    risk_tab = f2.selectbox("Risk", ["All", "Low", "Mid", "High"], label_visibility="collapsed")

    view = orders_df.copy()
    if status_tab != "All":
        view = view[view["Status"] == status_tab]
    if risk_tab != "All":
        view = view[view["Risk"] == risk_tab]

    for _, o in view.head(20).iterrows():
        b_cls = "badge-open" if o["Status"] == "OPEN" else ("badge-tp" if "TP" in o["Status"] else "badge-sl")
        s_col = "#059669" if o["Side"] == "BUY" else "#e11d48"
        p_col = "#059669" if o["R_PnL"] >= 0 else "#e11d48"
        pips_val = float(o.get("Pips", 0.0))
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
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:700; color:{p_col};">{o['R_PnL']:+.2f}R · {pips_val:+.1f}p</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
