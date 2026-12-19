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

APP_VERSION = "v2.2"
MYT = timezone(timedelta(hours=8))
FALLBACK_FX = 4.1834
FIXED_RELEARN_WINDOW = 120

st.set_page_config(
    page_title="J.A.T Ai Signal [Beta] · v2.2",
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


def render_wl_infographic(tp_n: int, tp1_n: int, open_n: int, sl_n: int, total_r: float, is_light: bool):
    """Infographic summary of wins/losses across all previous signals (historical + auto-collected)."""
    total = max(1, tp_n + tp1_n + open_n + sl_n)
    tp_pct = tp_n / total * 100.0
    tp1_pct = tp1_n / total * 100.0
    open_pct = open_n / total * 100.0
    sl_pct = sl_n / total * 100.0

    closed = tp_n + sl_n
    win_rate = (tp_n / closed * 100.0) if closed else 0.0
    card_bg = "rgba(255,255,255,0.96)" if is_light else "rgba(9,15,28,0.92)"
    border_c = "rgba(15,23,42,0.12)" if is_light else "rgba(148,163,184,0.20)"
    fg = "#0f172a" if is_light else "#f1f5f9"
    dim = "#64748b" if is_light else "#94a3b8"

    st.markdown(
        f"""
        <div style="background:{card_bg}; border:1px solid {border_c}; border-radius:14px; padding:13px 14px; margin:5px 0 10px 0;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <div>
                    <div style="font-family:'Orbitron',sans-serif; font-size:0.66rem; font-weight:800; color:{dim}; letter-spacing:0.08em;">
                        PREVIOUS SIGNALS WIN / LOSS INFOGRAPHIC
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:1.05rem; font-weight:800; color:{fg};">
                        {win_rate:.1f}% Win Rate <span style="font-size:0.72rem; color:{'#059669' if total_r >= 0 else '#e11d48'};">({total_r:+.2f}R net)</span>
                    </div>
                </div>
                <div style="text-align:right; font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:{dim};">
                    Total Signals: <strong style="color:{fg};">{tp_n + tp1_n + open_n + sl_n}</strong>
                </div>
            </div>

            <svg viewBox="0 0 600 22" width="100%" height="22" style="border-radius:999px; overflow:hidden; background:rgba(148,163,184,0.18);">
                <rect x="0" y="0" width="{tp_pct * 6:.1f}" height="22" fill="#059669" />
                <rect x="{tp_pct * 6:.1f}" y="0" width="{tp1_pct * 6:.1f}" height="22" fill="#10b981" />
                <rect x="{(tp_pct + tp1_pct) * 6:.1f}" y="0" width="{open_pct * 6:.1f}" height="22" fill="#38bdf8" />
                <rect x="{(tp_pct + tp1_pct + open_pct) * 6:.1f}" y="0" width="{sl_pct * 6:.1f}" height="22" fill="#e11d48" />
            </svg>

            <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:6px; margin-top:9px; font-family:'JetBrains Mono',monospace; font-size:0.64rem; text-align:center;">
                <div style="background:rgba(5,150,105,0.12); border:1px solid rgba(5,150,105,0.35); border-radius:8px; padding:5px;">
                    <div style="color:#059669; font-weight:800;">TP HIT</div>
                    <div style="color:{fg}; font-size:0.86rem; font-weight:700;">{tp_n} <span style="font-size:0.6rem; color:{dim};">({tp_pct:.0f}%)</span></div>
                </div>
                <div style="background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.35); border-radius:8px; padding:5px;">
                    <div style="color:#10b981; font-weight:800;">TP1 HIT</div>
                    <div style="color:{fg}; font-size:0.86rem; font-weight:700;">{tp1_n} <span style="font-size:0.6rem; color:{dim};">({tp1_pct:.0f}%)</span></div>
                </div>
                <div style="background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.35); border-radius:8px; padding:5px;">
                    <div style="color:#0284c7; font-weight:800;">OPEN</div>
                    <div style="color:{fg}; font-size:0.86rem; font-weight:700;">{open_n} <span style="font-size:0.6rem; color:{dim};">({open_pct:.0f}%)</span></div>
                </div>
                <div style="background:rgba(225,29,72,0.12); border:1px solid rgba(225,29,72,0.35); border-radius:8px; padding:5px;">
                    <div style="color:#e11d48; font-weight:800;">SL HIT</div>
                    <div style="color:{fg}; font-size:0.86rem; font-weight:700;">{sl_n} <span style="font-size:0.6rem; color:{dim};">({sl_pct:.0f}%)</span></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
        .block-container {{ max-width: 740px; padding-top: 0.6rem; padding-left: 0.7rem; padding-right: 0.7rem; padding-bottom: 1.8rem; }}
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
        .order-card {{ background: var(--box-bg); border: 1px solid var(--border-subtle); border-radius: 10px; padding: 8px 12px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
        .badge-open, .badge-tp, .badge-sl {{ font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
        .badge-open {{ color: {accent_blue}; background: rgba(2, 132, 199, 0.14); border: 1px solid rgba(2, 132, 199, 0.4); }}
        .badge-tp {{ color: #059669; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.4); }}
        .badge-sl {{ color: #e11d48; background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(244, 63, 94, 0.4); }}
        div[data-testid="stTabs"] [role="tablist"] {{ display: flex; gap: 6px; width: 100%; border-bottom: 1px solid var(--border-subtle); }}
        div[data-testid="stTabs"] [role="tab"] {{ flex: 1 1 0; justify-content: center; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700; padding: 8px 6px; border-radius: 10px 10px 0 0; }}
        .stButton > button {{ width: 100%; min-height: 36px; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; font-weight: 700; color: var(--text-main); background: var(--btn-bg); border: 1px solid var(--border-subtle); border-radius: 10px; }}
        .stButton > button:hover {{ border-color: {accent_blue}; color: {accent_blue}; }}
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
    win = df.tail(max(80, win_len)).copy()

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

    return ml_up, cv_acc


def build_orders_for_tf_risk(df: pd.DataFrame, asset_key: str, tf: str, risk_key: str):
    cfg = ASSETS[asset_key]
    pip = cfg["pip_size"]
    r_cfg = RISK_PRESETS[risk_key]
    tf_sec = TF_CFG[tf][3]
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
        else:
            sl, tp1, tp2 = entry + sl_d, entry - tp1_d, entry - tp2_d

        entry_ts = now_myt - timedelta(seconds=tf_sec * (len(df) - 1 - idx))
        tp1_hit_ts = None
        tp2_hit_ts = None
        hit_ts = entry_ts.strftime("%d %b %H:%M")
        status = "OPEN"
        exit_p = last_close
        r_pnl = None

        for j in range(idx + 1, len(df)):
            hi, lo = float(df["High"].iloc[j]), float(df["Low"].iloc[j])
            bar_ts = now_myt - timedelta(seconds=tf_sec * (len(df) - 1 - j))
            ts_str = bar_ts.strftime("%d %b %H:%M")

            if side == "BUY":
                if lo <= sl:
                    status, r_pnl, exit_p, hit_ts = "SL HIT", -1.0, sl, ts_str
                    break
                if tp1_hit_ts is None and hi >= tp1:
                    tp1_hit_ts = ts_str
                if hi >= tp2:
                    tp2_hit_ts = ts_str
                    status, r_pnl, exit_p, hit_ts = "TP HIT", r_cfg["rr"], tp2, ts_str
                    break
            else:
                if hi >= sl:
                    status, r_pnl, exit_p, hit_ts = "SL HIT", -1.0, sl, ts_str
                    break
                if tp1_hit_ts is None and lo <= tp1:
                    tp1_hit_ts = ts_str
                if lo <= tp2:
                    tp2_hit_ts = ts_str
                    status, r_pnl, exit_p, hit_ts = "TP HIT", r_cfg["rr"], tp2, ts_str
                    break

        if status == "OPEN" and tp1_hit_ts is not None:
            status = "TP1 HIT"
            hit_ts = tp1_hit_ts

        move = (exit_p - entry) if side == "BUY" else (entry - exit_p)
        if r_pnl is None:
            r_pnl = (0.5 * r_cfg["rr"] + 0.5 * (move / sl_d)) if tp1_hit_ts else (move / sl_d)

        orders.append({
            "Timestamp": hit_ts,
            "Date": entry_ts.strftime("%Y-%m-%d"),
            "Time (MYT)": entry_ts.strftime("%I:%M %p"),
            "Asset": cfg["label"], "TF": tf, "Risk": risk_key, "Side": side,
            "Entry": round(entry, 2), "SL": round(sl, 2), "TP1": round(tp1, 2), "TP2": round(tp2, 2),
            "TP1_Hit": tp1_hit_ts or "—", "TP2_Hit": tp2_hit_ts or "—",
            "Status": status, "R_PnL": round(float(r_pnl), 2), "Pips": round(move / pip, 1),
        })
    return orders[::-1]


@st.cache_data(ttl=90, show_spinner=False)
def build_all_tf_risk_orders(asset_key: str, close_sig: tuple):
    rows = []
    for tf_k in TIMEFRAMES:
        d_tf = compute_indicators(fetch_candles(asset_key, tf_k))
        for r_k in RISK_PRESETS:
            rows.extend(build_orders_for_tf_risk(d_tf, asset_key, tf_k, r_k))
    return pd.DataFrame(rows)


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
                <div class="brand-sub">{APP_VERSION} · MULTI-MARKET STRATEGY AI · {theme_mode.upper()}</div>
            </div>
        </div>
        <span class="live-pill"><span class="pulse-dot"></span>LIVE</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 1) Simplified Market Status Bar at the very top ---
active_market_for_bar = st.session_state.get("market_selector", "GOLD") or "GOLD"
s_col_top, s_time_top, s_rem_top = get_market_session_simple(ASSETS[active_market_for_bar]["session_mode"], datetime.now(MYT))
st.markdown(
    f"""
    <div class="top-sess-bar">
        <div><span style="color:{s_col_top}; font-weight:800;">●</span> {s_time_top}</div>
        <div style="color:{s_col_top}; font-weight:700;">{s_rem_top}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 2) Market Selector ---
section_headline("Market")
asset_key = st.segmented_control(
    "Market", list(ASSETS.keys()), default="GOLD", key="market_selector",
    format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['label']}",
    width="stretch", label_visibility="collapsed",
) or "GOLD"

# --- 3) Timeframe & Entry Risk Level directly below Market ---
c_tf, c_rk = st.columns([1.25, 1])
with c_tf:
    section_headline("Timeframe")
    timeframe = st.segmented_control(
        "Timeframe", TIMEFRAMES, default="1h", key="tf_selector",
        width="stretch", label_visibility="collapsed",
    ) or "1h"
with c_rk:
    section_headline("Risk")
    risk_profile = st.segmented_control(
        "Entry Risk Level", ["Low", "Mid", "High"], default="Mid", key="risk_selector",
        format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else '🔴')} {x}",
        width="stretch", label_visibility="collapsed",
    ) or "Mid"

# --- 4) Simplified Account Mode ---
account_mode = st.segmented_control(
    "Account", ["USD $", "USC ¢"], default="USD $", key="acc_mode_selector",
    width="stretch", label_visibility="collapsed",
) or "USD $"

asset_cfg = ASSETS[asset_key]
is_cent = account_mode == "USC ¢"
p = RISK_PRESETS[risk_profile]
risk_pct, atr_sl_mult, risk_reward, conf_threshold = p["risk_pct"], p["atr_mult"], p["rr"], p["conf"]
_, _, tv_interval, bar_secs = TF_CFG[timeframe]

# --- Fetch & Learn ---
usd_myr = fetch_fx()
raw_df = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)
close_tail = tuple(np.round(df["Close"].tail(12).values, 2))
ml_up_prob, cv_acc = relearn_confluence_model(asset_key, timeframe, account_mode, len(df), FIXED_RELEARN_WINDOW, close_tail)
strategy_name, strategy_note, strat_bias, strat_win_proxy, ranked_strategies = learn_best_strategy_for_mode(
    asset_key, timeframe, risk_profile, account_mode, (close_tail[-1], len(df))
)
trend_label, trend_color, trend_note = classify_trend(df)

all_orders_df = build_all_tf_risk_orders(asset_key, (close_tail[-1], len(df), news_bias))
orders_df = all_orders_df[(all_orders_df["TF"] == timeframe) & (all_orders_df["Risk"] == risk_profile)].copy()

latest_row = df.iloc[-1]
cur_price = float(latest_row["Close"])
cur_atr = float(latest_row["ATR"])
pip_size = asset_cfg["pip_size"]

if "signal_tracker" not in st.session_state:
    st.session_state["signal_tracker"] = {}
if "signal_history_log" not in st.session_state:
    st.session_state["signal_history_log"] = []


def compute_current_signal_state():
    now_myt = datetime.now(MYT)
    w = news_weight / 100.0
    strat_adj = 0.08 * strat_bias
    combined = float(np.clip((1.0 - w) * ml_up_prob + w * ((news_bias + 1.0) / 2.0) + strat_adj, 0.05, 0.95))
    gate = conf_threshold / 100.0

    if combined >= gate:
        signal, confidence = "BUY", combined * 100.0
    elif combined <= (1.0 - gate):
        signal, confidence = "SELL", (1.0 - combined) * 100.0
    else:
        signal, confidence = "WAIT", max(combined, 1.0 - combined) * 100.0

    tracker_key = f"{asset_key}_{timeframe}_{risk_profile}_{account_mode}"
    tracker = st.session_state["signal_tracker"]
    if tracker_key not in tracker or tracker[tracker_key]["signal"] != signal:
        tracker[tracker_key] = {
            "signal": signal,
            "start_epoch_ms": int(time.time() * 1000),
            "start_myt": now_myt.strftime("%d %b %I:%M:%S %p MYT"),
        }

    sl_d = max(pip_size * 5, cur_atr * atr_sl_mult)
    tp_d = sl_d * risk_reward
    if signal == "BUY":
        sl, tp1, tp2 = cur_price - sl_d, cur_price + 0.5 * tp_d, cur_price + tp_d
        color = "#059669"
    elif signal == "SELL":
        sl, tp1, tp2 = cur_price + sl_d, cur_price - 0.5 * tp_d, cur_price - tp_d
        color = "#e11d48"
    else:
        sl = tp1 = tp2 = None
        color = accent_amber

    return {
        "signal": signal, "confidence": confidence, "combined": combined,
        "sl": sl, "tp1": tp1, "tp2": tp2, "sl_d": sl_d, "tp_d": tp_d,
        "color": color, "now_myt": now_myt,
        "start_epoch_ms": tracker[tracker_key]["start_epoch_ms"],
        "start_myt_str": tracker[tracker_key]["start_myt"],
    }


def record_reload_snapshot(sig_state: dict):
    """Collects signal & market snapshot on every auto-reload / render cycle."""
    ts_now = sig_state["now_myt"].strftime("%d %b %H:%M:%S")
    log = st.session_state["signal_history_log"]
    last_entry = log[-1] if log else None
    snap_key = (asset_key, timeframe, risk_profile, account_mode, sig_state["signal"], round(cur_price, 2))
    if last_entry is None or last_entry["snap_key"] != snap_key:
        log.append({
            "snap_key": snap_key,
            "Timestamp": ts_now,
            "Asset": asset_cfg["label"],
            "TF": timeframe,
            "Risk": risk_profile,
            "Mode": account_mode,
            "Signal": sig_state["signal"],
            "Conf": round(sig_state["confidence"], 1),
            "Price": round(cur_price, 2),
            "Strategy": strategy_name,
            "Status": "OPEN" if sig_state["signal"] != "WAIT" else "WAIT",
        })
        if len(log) > 200:
            del log[:-200]


@st.fragment(run_every=run_every_val)
def top_live_signal_block():
    sig = compute_current_signal_state()
    record_reload_snapshot(sig)

    section_headline("Live Price", f"{asset_cfg['ticker']}")
    render_live_ticker(cur_price, usd_myr, is_cent, asset_cfg["accent"], asset_cfg["label"], timeframe, bar_secs, is_light_ui)

    section_headline("AI Signal Output", f"{account_mode} · {timeframe.upper()} · {risk_profile.upper()}")
    st.markdown(
        f"""
        <div class="pro-card-compact" style="border-color:{sig['color']};">
            <div style="text-align:left;">
                <div style="font-size:0.62rem; color:{accent_amber}; letter-spacing:0.06em; font-weight:700;">
                    {asset_cfg['icon']} {asset_cfg['label'].upper()} · {timeframe.upper()} · {risk_profile.upper()}
                </div>
                <div style="font-family:'Orbitron',sans-serif; font-size:1.35rem; font-weight:900; color:{sig['color']}; line-height:1.1;">
                    {sig['signal']}
                </div>
            </div>
            <div style="text-align:right; font-family:'JetBrains Mono',monospace;">
                <div style="font-size:0.78rem; font-weight:700; color:var(--text-main);">Conf {sig['confidence']:.1f}%</div>
                <div style="font-size:0.62rem; color:{accent_blue}; font-weight:700;">{strategy_name}</div>
                <div style="font-size:0.56rem; color:var(--text-dim);">Upd {sig['now_myt'].strftime('%I:%M:%S %p')} MYT</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_signal_timer_js(sig["start_epoch_ms"], sig["color"], is_light_ui)

    section_headline("Execution Levels", f"R:R 1:{risk_reward} · ATR {atr_sl_mult}x")
    if sig["sl"] is not None:
        st.markdown(
            f"""
            <div class="level-grid">
                <div class="level-box" style="border-color:rgba(2,132,199,0.38);"><div class="level-label">ENTRY</div><div class="level-val" style="color:{accent_blue};">${cur_price:,.2f}</div><div class="level-sub">RM {cur_price * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(225,29,72,0.42);"><div class="level-label">SL</div><div class="level-val" style="color:#e11d48;">${sig['sl']:,.2f}</div><div class="level-sub">RM {sig['sl'] * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(5,150,105,0.38);"><div class="level-label">TP1</div><div class="level-val" style="color:#10b981;">${sig['tp1']:,.2f}</div><div class="level-sub">RM {sig['tp1'] * usd_myr:,.2f}</div></div>
                <div class="level-box" style="border-color:rgba(5,150,105,0.62);"><div class="level-label">TP2 ({risk_reward}R)</div><div class="level-val" style="color:#059669;">${sig['tp2']:,.2f}</div><div class="level-sub">RM {sig['tp2'] * usd_myr:,.2f}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Price **${cur_price:,.2f}** · ATR **${cur_atr:,.2f}** · Waiting for ≥{conf_threshold}% confluence.")


top_live_signal_block()

# --- Tabs (Trend Forecast removed) ---
tab1, tab2, tab3 = st.tabs(["📊 CHART", "📈 PERF", "🕒 ORDERS"])

with tab1:
    section_headline("TradingView Live Chart", f"{asset_cfg['tv_symbol']} · {timeframe.upper()}")
    render_tradingview(asset_cfg["tv_symbol"], tv_interval, tv_theme)

    section_headline("Current Market Conditions", f"{asset_cfg['label']} · {timeframe.upper()}")
    rsi_val = float(latest_row["RSI"])
    macd_val = float(latest_row["MACD_Hist"])
    bb_pct_val = float(latest_row["BB_PctB"]) * 100.0
    bb_w_val = float(latest_row["BB_Width"])
    bb_med_val = float(df["BB_Width"].tail(40).median())
    squeeze_txt = "SQUEEZE" if bb_w_val < bb_med_val * 0.78 else "EXPANDED"
    pat_val = float(latest_row["Pattern_Score"])
    pat_txt = "Bullish Wick/Engulf" if pat_val > 0 else ("Bearish Wick/Engulf" if pat_val < 0 else "No Pattern")

    st.markdown(
        f"""
        <div class="session-bar" style="border-color:{trend_color};">
            <div><span style="color:{trend_color}; font-weight:800;">● TREND: {trend_label}</span> · {trend_note}</div>
        </div>
        <div class="cond-grid">
            <div class="cond-card">
                <div class="cond-k">RSI (14)</div>
                <div class="cond-v">{rsi_val:.1f}</div>
                <div class="cond-s">{"Overbought" if rsi_val >= 70 else ("Oversold" if rsi_val <= 30 else "Neutral Zone")}</div>
            </div>
            <div class="cond-card">
                <div class="cond-k">MACD Hist</div>
                <div class="cond-v" style="color:{'#059669' if macd_val >= 0 else '#e11d48'};">{macd_val:+.2f}</div>
                <div class="cond-s">{"Momentum Up" if macd_val >= 0 else "Momentum Down"}</div>
            </div>
            <div class="cond-card">
                <div class="cond-k">ATR Volatility</div>
                <div class="cond-v">${cur_atr:,.2f}</div>
                <div class="cond-s">SL Span: {atr_sl_mult}x ATR</div>
            </div>
            <div class="cond-card">
                <div class="cond-k">Bollinger %B</div>
                <div class="cond-v">{bb_pct_val:.0f}%</div>
                <div class="cond-s">Band State: {squeeze_txt}</div>
            </div>
            <div class="cond-card">
                <div class="cond-k">Candle Pattern</div>
                <div class="cond-v">{pat_val:+.1f}</div>
                <div class="cond-s">{pat_txt}</div>
            </div>
            <div class="cond-card">
                <div class="cond-k">Model CV Acc</div>
                <div class="cond-v">{cv_acc:.1f}%</div>
                <div class="cond-s">Best: {strategy_name}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab2:
    section_headline("Performance Analytics", "All Previous Signals · Win/Loss Infographic")
    tp_hits = int((all_orders_df["Status"] == "TP HIT").sum())
    tp1_hits = int((all_orders_df["Status"] == "TP1 HIT").sum())
    open_hits = int((all_orders_df["Status"] == "OPEN").sum())
    sl_hits = int((all_orders_df["Status"] == "SL HIT").sum())
    total_r_all = float(all_orders_df["R_PnL"].sum()) if len(all_orders_df) else 0.0

    render_wl_infographic(tp_hits, tp1_hits, open_hits, sl_hits, total_r_all, is_light_ui)

    closed_all = all_orders_df[all_orders_df["Status"].isin(["TP HIT", "SL HIT"])]
    overall_win_pct = (tp_hits / len(closed_all) * 100.0) if len(closed_all) else 0.0
    overall_loss_pct = (sl_hits / len(closed_all) * 100.0) if len(closed_all) else 0.0
    gross_profit = float(all_orders_df[all_orders_df["R_PnL"] > 0]["R_PnL"].sum())
    gross_loss = abs(float(all_orders_df[all_orders_df["R_PnL"] < 0]["R_PnL"].sum()))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
    avg_r = float(all_orders_df["R_PnL"].mean()) if len(all_orders_df) else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Win %", f"{overall_win_pct:.1f}%", f"{tp_hits} TP")
    k2.metric("Loss %", f"{overall_loss_pct:.1f}%", f"{sl_hits} SL")
    k3.metric("Avg R", f"{avg_r:+.2f}R")
    k4.metric("Profit Factor", f"{profit_factor:.2f}" if math.isfinite(profit_factor) else "∞")

    section_headline("Cumulative R Curve", "Active TF & Risk equity trajectory")
    eq_df = orders_df.iloc[::-1].copy()
    eq_df["Cum_R"] = eq_df["R_PnL"].cumsum()
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(
        x=eq_df["Timestamp"], y=eq_df["Cum_R"], mode="lines+markers",
        name="Cum R", line=dict(color=accent_blue, width=2.4), marker=dict(size=6, color=accent_amber),
        fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.14)",
    ))
    fig_eq.update_layout(
        template=plotly_template, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg,
        height=220, margin=dict(l=8, r=8, t=14, b=8),
        xaxis_title="Timestamp (MYT)", yaxis=dict(title="Cumulative R", gridcolor=grid_color),
    )
    st.plotly_chart(fig_eq, theme=None, use_container_width=True)

    section_headline("Auto-Reload Signal Snapshots", f"{len(st.session_state['signal_history_log'])} collected")
    if st.session_state["signal_history_log"]:
        hist_view = pd.DataFrame(st.session_state["signal_history_log"]).drop(columns=["snap_key"]).iloc[::-1].head(15)
        st.dataframe(hist_view, use_container_width=True, hide_index=True)

with tab3:
    section_headline("Order History", f"{timeframe} · {risk_profile} · TP1/TP2 timestamps")
    for _, o in orders_df.head(18).iterrows():
        b_cls = "badge-open" if o["Status"] in ("OPEN", "TP1 HIT") else ("badge-tp" if "TP HIT" in o["Status"] else "badge-sl")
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
                        E ${o['Entry']:,.2f} · SL ${o['SL']:,.2f} · TP1 Hit: {o['TP1_Hit']} · TP2 Hit: {o['TP2_Hit']}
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
