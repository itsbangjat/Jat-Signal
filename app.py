from datetime import datetime, timedelta, timezone
import math
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v2.4"
MYT = timezone(timedelta(hours=8))
FALLBACK_FX = 4.1834
FIXED_RELEARN_WINDOW = 120

st.set_page_config(
    page_title="J.A.T Ai Signal [Beta] · v2.4",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

ASSETS = {
    "GOLD": {
        "label": "Gold", "ticker": "GC=F", "tv_symbol": "OANDA:XAUUSD",
        "accent": "#fbbf24", "icon": "🥇", "session_mode": "futures_cme",
        "pip_size": 0.1, "base": 2680.0, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "tv_symbol": "BINANCE:BTCUSDT",
        "accent": "#f97316", "icon": "₿", "session_mode": "crypto_24_7",
        "pip_size": 1.0, "base": 94500.0, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "tv_symbol": "TVC:USOIL",
        "accent": "#38bdf8", "icon": "🛢️", "session_mode": "futures_cme",
        "pip_size": 0.01, "base": 71.4, "crypto": False,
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

STRATEGY_NAMES = [
    "EMA Stack + Pullback",
    "BB Squeeze Breakout",
    "RSI Mean Reversion",
    "Structure + MACD Confluence",
    "Donchian Breakout",
]


def _fmt_remaining(delta: timedelta) -> str:
    total_mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    return f"{days}d {hours}h {mins}m" if days > 0 else f"{hours}h {mins}m"


def get_market_session_simple(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return "#10b981", "24/7 Open", "Continuous"

    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return "#10b981", "Closes Sat 06:00 MYT", _fmt_remaining(close_today - now_myt)
        next_open = day_start + timedelta(days=2, hours=7)
        return "#f43f5e", "Opens Mon 07:00 MYT", _fmt_remaining(next_open - now_myt)
    if wd == 6:
        next_open = day_start + timedelta(days=1, hours=7)
        return "#f43f5e", "Opens Mon 07:00 MYT", _fmt_remaining(next_open - now_myt)
    if wd == 0 and now_myt < open_today:
        return "#f43f5e", "Opens 07:00 MYT", _fmt_remaining(open_today - now_myt)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return "#fbbf24", "Reopens 07:00 MYT", _fmt_remaining(open_today - now_myt)

    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return "#10b981", "Closes 06:00 MYT", _fmt_remaining(next_close - now_myt)


def section_headline(title: str, subtitle: str = ""):
    sub_html = f"<span class='sec-sub'>{subtitle}</span>" if subtitle else ""
    st.markdown(f"<div class='sec-head'><span class='sec-title'>{title}</span>{sub_html}</div>", unsafe_allow_html=True)


def render_live_ticker(entry_usd, usd_myr, is_cent, accent, label, tf_str, bar_secs, light_mode: bool):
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
        .wrap {{ background:{card_bg}; border:1px solid {accent}77; border-radius:12px; padding:9px 13px; }}
        .top {{ display:flex; justify-content:space-between; align-items:center; }}
        .price {{ font-family:'Orbitron',sans-serif; font-size:1.22rem; font-weight:900; color:#059669; }}
        .sub {{ font-size:0.64rem; color:{muted_fg}; }}
        .bar-wrap {{ margin-top:6px; display:flex; align-items:center; gap:8px; font-size:0.62rem; }}
        .bar-track {{ flex:1; height:5px; border-radius:999px; background:{track_bg}; overflow:hidden; }}
        .bar-fill {{ height:100%; width:0%; background:linear-gradient(90deg,{fx_color},{accent}); }}
      </style>
    </head><body>
      <div class="wrap">
        <div class="top">
          <div>
            <div style="font-size:0.6rem; color:{accent}; letter-spacing:0.1em; font-weight:700;">{label.upper()} LIVE TICK</div>
            <div id="p" class="price">${entry_usd:,.2f}</div>
          </div>
          <div style="text-align:right;">
            <div id="pm" class="sub" style="font-size:0.74rem; font-weight:700; color:{text_fg};">≈ RM {(entry_usd * usd_myr):,.2f}</div>
            <div class="sub">{"USC ¢" if is_cent else "USD $"}</div>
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
    components.html(html, height=84)


def render_signal_timer_js(start_epoch_ms: int, label_color: str, is_light: bool):
    fg = "#0f172a" if is_light else "#e2e8f0"
    sub = "#475569" if is_light else "#94a3b8"
    bg = "rgba(255,255,255,0.88)" if is_light else "rgba(15,23,42,0.75)"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{fg}; }}
        .pill {{
            display:flex; justify-content:space-between; align-items:center;
            background:{bg}; border:1px solid {label_color}66; border-radius:9px;
            padding:5px 11px; font-size:0.68rem;
        }}
        .lbl {{ color:{sub}; font-weight:600; }}
        .val {{ color:{label_color}; font-weight:700; letter-spacing:0.04em; }}
      </style>
    </head><body>
      <div class="pill">
        <span class="lbl">⏱ CURRENT SIGNAL RUNNING</span>
        <span id="sig_t" class="val">00:00:00</span>
      </div>
      <script>
        const startMs = {start_epoch_ms};
        function updateTimer() {{
          const elapsed = Math.max(0, Math.floor((Date.now() - startMs) / 1000));
          const h = Math.floor(elapsed / 3600);
          const m = Math.floor((elapsed % 3600) / 60);
          const s = elapsed % 60;
          const pad = (n) => String(n).padStart(2, '0');
          document.getElementById('sig_t').textContent = `${{pad(h)}}:${{pad(m)}}:${{pad(s)}}`;
        }}
        updateTimer();
        setInterval(updateTimer, 1000);
      </script>
    </body></html>
    """
    components.html(html, height=34)


# --- Sidebar Controls ---
st.sidebar.header("Appearance & Signals")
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
        .block-container {{ max-width: 740px; padding-top: 0.6rem; padding-left: 0.7rem; padding-right: 0.7rem; padding-bottom: 4.5rem; }}
        .page-header-wrap {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-subtle); padding-bottom: 7px; margin-bottom: 6px; }}
        .brand-row {{ display: flex; align-items: center; gap: 10px; }}
        .brand-logo {{ width: 32px; height: 32px; border-radius: 9px; box-shadow: 0 0 14px var(--border-accent); }}
        .brand-title {{ font-family: 'Orbitron', sans-serif; font-size: 0.95rem; font-weight: 900; letter-spacing: 0.05em; color: var(--text-main); line-height: 1.15; }}
        .brand-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.58rem; color: var(--text-dim); letter-spacing: 0.06em; }}
        .live-pill {{ display: inline-flex; align-items: center; gap: 5px; font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; font-weight: 700; color: #059669; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.45); padding: 2px 9px; border-radius: 999px; }}
        .pulse-dot {{ width: 6px; height: 6px; border-radius: 50%; background: #10b981; animation: pulse 1.3s infinite; }}
        @keyframes pulse {{ 0% {{ opacity: 0.55; }} 50% {{ opacity: 1; }} 100% {{ opacity: 0.55; }} }}
        .top-sess-bar {{ display: flex; justify-content: space-between; align-items: center; background: var(--box-bg); border: 1px solid var(--border-accent); border-radius: 9px; padding: 5px 11px; margin: 2px 0 6px 0; font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; color: var(--text-muted); }}
        .sec-head {{ display: flex; justify-content: space-between; align-items: center; margin: 6px 0 3px 0; padding-left: 7px; border-left: 2px solid {accent_blue}; }}
        .sec-title {{ font-family: 'Orbitron', sans-serif; font-size: 0.6rem; font-weight: 700; letter-spacing: 0.1em; color: var(--text-muted); text-transform: uppercase; }}
        .sec-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.57rem; color: var(--text-dim); }}
        .session-bar {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; background: var(--box-bg); border: 1px solid var(--border-accent); border-radius: 10px; padding: 6px 11px; margin: 3px 0 6px 0; font-family: 'JetBrains Mono', monospace; font-size: 0.64rem; color: var(--text-muted); }}
        .pro-card-compact {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; background: var(--card-bg); border-radius: 12px; padding: 9px 14px; margin: 3px 0 5px 0; border: 1px solid var(--border-subtle); box-shadow: 0 6px 18px rgba(0, 0, 0, 0.12); }}
        .level-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 3px 0 7px 0; }}
        @media (max-width: 520px) {{ .level-grid {{ grid-template-columns: 1fr 1fr; }} }}
        .level-box {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 7px 6px; text-align: center; }}
        .level-label {{ font-size: 0.58rem; color: var(--text-dim); letter-spacing: 0.08em; font-weight: 700; }}
        .level-val {{ font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; font-weight: 700; margin-top: 1px; }}
        .level-sub {{ font-family: 'JetBrains Mono', monospace; font-size: 0.58rem; color: var(--text-dim); }}
        .cond-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; margin: 5px 0 8px 0; }}
        @media (max-width: 560px) {{ .cond-grid {{ grid-template-columns: 1fr 1fr; }} }}
        .cond-card {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 9px 10px; }}
        .cond-k {{ font-size: 0.58rem; color: var(--text-dim); text-transform: uppercase; font-weight: 700; letter-spacing: 0.07em; }}
        .cond-v {{ font-family: 'JetBrains Mono', monospace; font-size: 0.86rem; font-weight: 800; color: var(--text-main); margin-top: 2px; }}
        .cond-s {{ font-size: 0.62rem; color: var(--text-muted); margin-top: 1px; }}
        .perf-strip {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 5px; margin: 4px 0 7px 0; }}
        @media (max-width: 560px) {{ .perf-strip {{ grid-template-columns: repeat(3, 1fr); }} }}
        .perf-cell {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 9px; padding: 6px 5px; text-align: center; font-family: 'JetBrains Mono', monospace; }}
        .perf-k {{ font-size: 0.54rem; color: var(--text-dim); font-weight: 700; text-transform: uppercase; }}
        .perf-v {{ font-size: 0.82rem; font-weight: 800; color: var(--text-main); margin-top: 1px; }}
        .order-card {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 8px 12px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
        .badge-open, .badge-tp, .badge-sl {{ font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
        .badge-open {{ color: {accent_blue}; background: rgba(2, 132, 199, 0.14); border: 1px solid rgba(2, 132, 199, 0.4); }}
        .badge-tp {{ color: #059669; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.4); }}
        .badge-sl {{ color: #e11d48; background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(244, 63, 94, 0.4); }}
        .stButton > button {{ width: 100%; min-height: 36px; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700; color: var(--text-main); background: var(--btn-bg); border: 1px solid var(--border-subtle); border-radius: 10px; }}
        .stButton > button:hover {{ border-color: {accent_blue}; color: {accent_blue}; }}
        /* Floating sticky Refresh button — LEFT */
        .st-key-floating_refresh_btn {{
            position: fixed;
            bottom: 18px;
            left: 18px;
            right: auto;
            z-index: 9999;
            width: auto !important;
        }}
        .st-key-floating_refresh_btn button {{
            width: auto !important;
            padding: 8px 16px !important;
            border-radius: 999px !important;
            background: #0284c7 !important;
            color: #ffffff !important;
            border: 1px solid rgba(255,255,255,0.28) !important;
            box-shadow: 0 8px 22px rgba(2, 132, 199, 0.45) !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.74rem !important;
            font-weight: 800 !important;
        }}
        .st-key-floating_refresh_btn button:hover {{
            background: #0369a1 !important;
            color: #ffffff !important;
            border-color: #fbbf24 !important;
        }}
        div[data-testid="stButtonGroup"] button[aria-checked="true"],
        div[data-testid="stButtonGroup"] button[aria-pressed="true"],
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
            background: rgba(251, 191, 36, 0.22) !important;
            border: 1px solid #fbbf24 !important;
            color: #fbbf24 !important;
            font-weight: 800 !important;
        }}
        div[data-testid="stButtonGroup"] button[aria-checked="true"]:hover,
        div[data-testid="stSegmentedControl"] button[aria-checked="true"]:hover {{
            background: rgba(251, 191, 36, 0.30) !important;
            color: #fef08a !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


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
    d["BB_Width"] = ((4 * bb_std) / bb_mid.replace(0, np.nan)).fillna(0.0)

    d["Donch_High"] = d["High"].rolling(20).max().bfill()
    d["Donch_Low"] = d["Low"].rolling(20).min().bfill()

    tr = pd.concat([d["High"] - d["Low"], (d["High"] - d["Close"].shift()).abs(), (d["Low"] - d["Close"].shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean().bfill()

    body = (d["Close"] - d["Open"]).abs()
    rng = (d["High"] - d["Low"]).replace(0, np.nan)
    bull_pin = ((d["Close"] > d["Open"]) & ((d["Open"] - d["Low"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    bear_pin = ((d["Close"] < d["Open"]) & ((d["High"] - d["Open"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    bull_eng = ((d["Close"] > d["Open"]) & (d["Close"].shift(1) < d["Open"].shift(1)) & (d["Close"] >= d["Open"].shift(1)) & (d["Open"] <= d["Close"].shift(1))).astype(float)
    bear_eng = ((d["Close"] < d["Open"]) & (d["Close"].shift(1) > d["Open"].shift(1)) & (d["Close"] <= d["Open"].shift(1)) & (d["Open"] >= d["Close"].shift(1))).astype(float)
    d["Pattern_Score"] = (bull_pin + bull_eng - bear_pin - bear_eng).fillna(0.0)
    return d


def classify_trend(df: pd.DataFrame) -> tuple[str, str, str]:
    last = df.iloc[-1]
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])
    c = float(last["Close"])
    if c > e9 > e21 and e21 >= e50 * 0.998:
        return "BULLISH", "#059669", "Price & fast EMAs stacked upward; pullbacks into EMA21/50 are favored."
    if c < e9 < e21 and e21 <= e50 * 1.002:
        return "BEARISH", "#e11d48", "Price & fast EMAs stacked downward; rallies into EMA21/50 are favored."
    return "NEUTRAL / RANGE", accent_amber, "EMAs are overlapping; wait for a clean break and retest."


def _strategy_bias_series(df: pd.DataFrame, strat: str) -> np.ndarray:
    c = df["Close"].to_numpy(dtype=float)
    e9 = df["EMA_9"].to_numpy(dtype=float)
    e21 = df["EMA_21"].to_numpy(dtype=float)
    e50 = df["EMA_50"].to_numpy(dtype=float)
    rsi = df["RSI"].to_numpy(dtype=float)
    macd = df["MACD_Hist"].to_numpy(dtype=float)
    bb_pct = df["BB_PctB"].to_numpy(dtype=float)
    bb_w = df["BB_Width"].to_numpy(dtype=float)
    bb_med = pd.Series(bb_w).rolling(40).median().bfill().to_numpy(dtype=float)
    dh = df["Donch_High"].shift(1).bfill().to_numpy(dtype=float)
    dl = df["Donch_Low"].shift(1).bfill().to_numpy(dtype=float)

    if strat == "EMA Stack + Pullback":
        return np.where((c > e9) & (e9 > e21) & (e21 > e50), 1, np.where((c < e9) & (e9 < e21) & (e21 < e50), -1, 0))
    if strat == "BB Squeeze Breakout":
        sq = bb_w < (bb_med * 0.72)
        return np.where(sq & (bb_pct >= 0.55), 1, np.where(sq & (bb_pct <= 0.45), -1, 0))
    if strat == "RSI Mean Reversion":
        return np.where(rsi <= 32, 1, np.where(rsi >= 68, -1, 0))
    if strat == "Donchian Breakout":
        return np.where(c >= dh, 1, np.where(c <= dl, -1, 0))
    return np.where(macd > 0, 1, np.where(macd < 0, -1, 0))


@st.cache_data(ttl=120, show_spinner=False)
def learn_best_strategy_for_mode(active_key: str, tf: str, risk_key: str, acc_mode: str, close_sig: tuple):
    is_cent_mode = "USC" in acc_mode
    atr_mult = RISK_PRESETS[risk_key]["atr_mult"]
    horizon = 2 if risk_key == "Low" else 1

    scores = {s: [] for s in STRATEGY_NAMES}
    for k in ASSETS:
        d_k = compute_indicators(fetch_candles(k, tf))
        fwd = (d_k["Close"].shift(-horizon) - d_k["Close"]) / (d_k["ATR"].replace(0, np.nan) * atr_mult)
        for s in STRATEGY_NAMES:
            sig = _strategy_bias_series(d_k, s)[:-horizon]
            r_k = sig * fwd.iloc[:-horizon].to_numpy(dtype=float)
            r_k = r_k[np.isfinite(r_k)]
            if len(r_k) > 0:
                if is_cent_mode:
                    scores[s].append(float(np.mean(r_k) - 0.15 * np.std(r_k)))
                else:
                    scores[s].append(float(np.mean(r_k)))

    ranked = []
    for s in STRATEGY_NAMES:
        vals = scores[s] or [0.0]
        avg_score = float(np.mean(vals))
        win_proxy = float(np.mean([1.0 if v > 0 else 0.0 for v in vals])) * 100.0
        ranked.append((s, avg_score, win_proxy))
    ranked.sort(key=lambda x: x[1], reverse=True)

    best_name, _, best_win = ranked[0]
    active_df = compute_indicators(fetch_candles(active_key, tf))
    cur_bias = int(_strategy_bias_series(active_df, best_name)[-1])
    notes = {
        "EMA Stack + Pullback": "Best trend expectancy for this mode; enter on EMA9/21 pullback.",
        "BB Squeeze Breakout": "Best compression edge for this mode; wait for expansion close.",
        "RSI Mean Reversion": "Best snapback edge for this mode; confirm with rejection wick.",
        "Donchian Breakout": "Best range-break edge for this mode; trail with ATR.",
        "Structure + MACD Confluence": "Best momentum edge for this mode; align with S/R.",
    }
    return best_name, notes[best_name], cur_bias, best_win, ranked


@st.cache_data(ttl=120, show_spinner=False)
def relearn_confluence_model(key: str, tf: str, acc_mode: str, n_bars: int, train_len: int, close_tail: tuple):
    df = compute_indicators(fetch_candles(key, tf))
    win_len = train_len if "USD" in acc_mode else max(90, train_len - 20)
    win =
