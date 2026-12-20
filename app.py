from datetime import datetime, timedelta, timezone
import math
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v2.10-alpha"
MYT = timezone(timedelta(hours=8))
FALLBACK_FX = 4.1834
FIXED_RELEARN_WINDOW = 160
LEARNING_TTL = 1800  # 30-minute AI learning cycle

st.set_page_config(
    page_title="Multi-Market Signal · v2.10-alpha",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

ASSETS = {
    "GOLD": {
        "label": "Gold", "ticker": "GC=F", "tv_symbol": "OANDA:XAUUSD",
        "mt5_symbol": "XAUUSD", "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 33,
        "accent": "#fcee0a", "icon": "🥇", "session_mode": "futures_cme",
        "pip_size": 0.1, "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "tv_symbol": "BINANCE:BTCUSDT",
        "mt5_symbol": "BTCUSD", "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "accent": "#fcee0a", "icon": "₿", "session_mode": "crypto_24_7",
        "pip_size": 1.0, "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "tv_symbol": "TVC:USOIL",
        "mt5_symbol": "USOIL", "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "accent": "#fcee0a", "icon": "🛢️", "session_mode": "futures_cme",
        "pip_size": 0.01, "base": 71.40, "crypto": False,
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
    "Low": {"risk_pct": 0.5, "atr_mult": 1.8, "rr": 2.5, "conf": 57, "horizon": 2, "pullback": 0.35},
    "Mid": {"risk_pct": 1.0, "atr_mult": 1.5, "rr": 2.0, "conf": 53, "horizon": 1, "pullback": 0.25},
    "High": {"risk_pct": 2.5, "atr_mult": 1.0, "rr": 1.5, "conf": 50, "horizon": 1, "pullback": 0.15},
    "Scalper": {"risk_pct": 0.75, "atr_mult": 0.65, "rr": 1.35, "conf": 55, "horizon": 1, "pullback": 0.12},
}

STRATEGY_NAMES = [
    "EMA Stack + Pullback",
    "BB Squeeze Breakout",
    "RSI Mean Reversion",
    "ADX + MACD Trend",
    "Stoch/CCI Reversal",
    "Donchian Breakout",
    "Scalp Micro-Sweep",
    "Scalp VWAP/EMA Snap",
]

INDICATOR_COLS = [
    "EMA_Spread", "EMA_200_Dist", "RSI", "MACD_Hist", "BB_PctB",
    "BB_Width", "ADX", "Stoch_K", "CCI", "OBV_Slope", "Pattern_Score",
]


def round_mt5(val: float, digits: int = 2) -> float:
    return round(float(val), digits)


def fmt_mt5(val: float, digits: int = 2) -> str:
    """Exact MT5 chart/quotes price format: plain digits + 2 decimals, no commas (e.g. 3658.03)."""
    return f"{float(val):.{digits}f}"


def fmt_mt5_mobile(val: float, digits: int = 2, color: str = "inherit", scale: float = 1.0) -> str:
    """MT5 mobile Quotes typography: smaller integer + dot, larger last 2 decimals."""
    s = fmt_mt5(val, digits)
    if "." in s:
        head, tail = s.split(".", 1)
        return (
            f"<span style='color:{color};font-family:JetBrains Mono,monospace;font-variant-numeric:tabular-nums;'>"
            f"<span style='font-size:{0.76 * scale:.2f}em;font-weight:600;'>{head}.</span>"
            f"<span style='font-size:{1.12 * scale:.2f}em;font-weight:800;'>{tail}</span></span>"
        )
    return f"<span style='color:{color};font-weight:800;'>{s}</span>"


def _fmt_remaining(delta: timedelta) -> str:
    total_mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    return f"{days}d {hours}h {mins}m" if days > 0 else f"{hours}h {mins}m"


def get_market_session_simple(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return "#00e5a0", "24/7 OPEN", "CONTINUOUS"

    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return "#00e5a0", "CLOSES SAT 06:00 MYT", _fmt_remaining(close_today - now_myt)
        next_open = day_start + timedelta(days=2, hours=7)
        return "#ff2a6d", "OPENS MON 07:00 MYT", _fmt_remaining(next_open - now_myt)
    if wd == 6:
        next_open = day_start + timedelta(days=1, hours=7)
        return "#ff2a6d", "OPENS MON 07:00 MYT", _fmt_remaining(next_open - now_myt)
    if wd == 0 and now_myt < open_today:
        return "#ff2a6d", "OPENS 07:00 MYT", _fmt_remaining(open_today - now_myt)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return "#fcee0a", "REOPENS 07:00 MYT", _fmt_remaining(open_today - now_myt)

    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return "#00e5a0", "CLOSES 06:00 MYT", _fmt_remaining(next_close - now_myt)


def hud_label(code: str, title: str, meta: str = ""):
    meta_html = f"<span class='cp-meta'>{meta}</span>" if meta else ""
    st.markdown(
        f"<div class='cp-sec'><span class='cp-code'>{code}</span><span class='cp-title'>{title}</span>{meta_html}</div>",
        unsafe_allow_html=True,
    )


def render_live_ticker(bid_usd, low_usd, high_usd, usd_myr, is_cent, accent, mt5_symbol, digits, point_sz, spread_pts, tf_str, bar_secs, light_mode: bool):
    bg = "linear-gradient(135deg, rgba(255,255,255,0.96), rgba(241,245,249,0.96))" if light_mode else "linear-gradient(135deg, rgba(13,18,30,0.96), rgba(6,9,16,0.98))"
    fg = "#0b1120" if light_mode else "#e6edf7"
    muted = "#475569" if light_mode else "#8b9bb4"
    track = "rgba(15,23,42,0.14)" if light_mode else "rgba(252,238,10,0.16)"
    tick_step = max(bid_usd * 0.00015, point_sz)
    spread_price = spread_pts * point_sz
    ask_init = bid_usd + spread_price

    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=JetBrains+Mono:wght@600;700;800&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{fg}; font-variant-numeric:tabular-nums; }}
        .hud {{ background:{bg}; border-left:3px solid {accent}; border-top:1px solid rgba(252,238,10,0.28); border-right:1px solid rgba(252,238,10,0.16); border-bottom:1px solid rgba(252,238,10,0.16); clip-path:polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 12px 100%, 0 calc(100% - 12px)); padding:8px 12px; }}
        .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }}
        .tag {{ font-size:0.58rem; color:{accent}; letter-spacing:0.12em; font-weight:700; margin-bottom:2px; }}
        .qrow {{ display:flex; align-items:baseline; gap:14px; }}
        .qcol {{ display:flex; flex-direction:column; }}
        .qlbl {{ font-size:0.52rem; color:{muted}; letter-spacing:0.08em; }}
        .qnum {{ line-height:1.05; }}
        .qnum .int {{ font-size:0.86rem; font-weight:600; }}
        .qnum .dec {{ font-size:1.22rem; font-weight:800; }}
        .lh {{ font-size:0.58rem; color:{muted}; margin-top:2px; }}
        .sub {{ font-size:0.62rem; color:{muted}; text-align:right; }}
        .mt5-badge {{ display:inline-block; background:#1fa187; color:#04100d; font-size:0.56rem; font-weight:800; padding:1px 6px; border-radius:2px; margin-top:3px; }}
        .bar {{ margin-top:6px; display:flex; align-items:center; gap:8px; font-size:0.6rem; color:{muted}; }}
        .track {{ flex:1; height:3px; background:{track}; overflow:hidden; }}
        .fill {{ height:100%; width:0%; background:#1fa187; }}
      </style>
    </head><body>
      <div class="hud">
        <div class="top">
          <div>
            <div class="tag">// MT5 MOBILE QUOTES · {mt5_symbol}</div>
            <div class="qrow">
              <div class="qcol">
                <span class="qlbl">BID</span>
                <span id="bid_box" class="qnum" style="color:#e6edf7;"></span>
                <span class="lh">L: {fmt_mt5(low_usd, digits)}</span>
              </div>
              <div class="qcol">
                <span class="qlbl">ASK</span>
                <span id="ask_box" class="qnum" style="color:#e6edf7;"></span>
                <span class="lh">H: {fmt_mt5(high_usd, digits)}</span>
              </div>
            </div>
          </div>
          <div class="sub">
            <div id="pm" style="font-weight:700; color:{fg};">≈ RM {(bid_usd * usd_myr):.2f}</div>
            <div>SPR {spread_pts} pts</div>
            <div id="cd_badge" class="mt5-badge">00:00</div>
          </div>
        </div>
        <div class="bar">
          <span>{tf_str.upper()}</span>
          <div class="track"><div id="bar" class="fill"></div></div>
          <span style="color:{fg}; font-weight:700;">{"USC ¢" if is_cent else "USD $"}</span>
        </div>
      </div>
      <script>
        const base={bid_usd}, fx={usd_myr}, step={tick_step}, barSec={bar_secs}, digits={digits}, spr={spread_price};
        let cur=base;
        function renderQ(elId, v, col){{
          const s = Number(v).toFixed(digits);
          const parts = s.split(".");
          const el = document.getElementById(elId);
          el.style.color = col;
          el.innerHTML = `<span class="int">${{parts[0]}}.</span><span class="dec">${{parts[1]||""}}</span>`;
        }}
        renderQ("bid_box", base, "#e6edf7");
        renderQ("ask_box", base + spr, "#e6edf7");
        setInterval(()=>{{
          const d=(Math.random()-0.495)*step;
          cur=Math.max(base*0.992,Math.min(base*1.008,cur+d));
          const col = d>=0 ? "#1fa187" : "#ef4444";
          renderQ("bid_box", cur, col);
          renderQ("ask_box", cur + spr, col);
          document.getElementById("pm").textContent="≈ RM "+(cur*fx).toFixed(2);
        }},900);
        function tick(){{
          const now=Math.floor(Date.now()/1000), el=now%barSec, rem=barSec-el;
          document.getElementById("bar").style.width=Math.min(100,(el/barSec)*100).toFixed(1)+"%";
          const h=Math.floor(rem/3600),m=Math.floor((rem%3600)/60),s=rem%60;
          const txt=h>0?String(h).padStart(2,'0')+":"+String(m).padStart(2,'0')+":"+String(s).padStart(2,'0'):String(m).padStart(2,'0')+":"+String(s).padStart(2,'0');
          document.getElementById("cd_badge").textContent=txt;
        }}
        tick(); setInterval(tick,1000);
      </script>
    </body></html>
    """
    components.html(html, height=112)


def render_signal_timer_js(start_epoch_ms: int, label_color: str, is_light: bool):
    muted = "#475569" if is_light else "#8b9bb4"
    bg = "rgba(255,255,255,0.9)" if is_light else "rgba(10,14,24,0.86)"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .strip {{ display:flex; justify-content:space-between; align-items:center; background:{bg}; border-left:2px solid {label_color}; border-top:1px solid rgba(252,238,10,0.22); border-right:1px solid rgba(252,238,10,0.16); border-bottom:1px solid rgba(252,238,10,0.16); padding:4px 10px; font-size:0.62rem; color:{muted}; }}
        .val {{ color:{label_color}; font-weight:700; letter-spacing:0.06em; }}
      </style>
    </head><body>
      <div class="strip">
        <span>SIGNAL UPTIME</span>
        <span id="sig_t" class="val">00:00:00</span>
      </div>
      <script>
        const startMs={start_epoch_ms};
        function up(){{
          const e=Math.max(0,Math.floor((Date.now()-startMs)/1000));
          const h=Math.floor(e/3600),m=Math.floor((e%3600)/60),s=e%60;
          const p=(n)=>String(n).padStart(2,'0');
          document.getElementById('sig_t').textContent=`${{p(h)}}:${{p(m)}}:${{p(s)}}`;
        }}
        up(); setInterval(up,1000);
      </script>
    </body></html>
    """
    components.html(html, height=30)


# --- Sidebar Controls ---
st.sidebar.header("Terminal Config")
theme_mode = st.sidebar.selectbox("Theme", ["Auto", "Dark", "Light"], index=1)
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "Sentiment Bias",
    [-0.35, 0.0, 0.35],
    index=1,
    format_func=lambda v: "BEARISH (-0.35)" if v < 0 else ("BULLISH (+0.35)" if v > 0 else "NEUTRAL (0.00)"),
)
auto_refresh = st.sidebar.selectbox("Auto-Sync", ["Off", "30s", "1m", "5m"], index=1)
run_every_val = None if auto_refresh == "Off" else auto_refresh

is_light_ui = theme_mode == "Light"
tv_theme = "light" if is_light_ui else "dark"

light_css = """
        .stApp {
            --cp-bg: linear-gradient(180deg, #f3f6fb 0%, #e7edf6 100%);
            --cp-panel: rgba(255, 255, 255, 0.94);
            --cp-ink: #0b1120; --cp-muted: #475569;
            --cp-line: rgba(180, 83, 9, 0.28);
            --cp-yellow: #b45309; --cp-tp: #059669; --cp-sl: #e11d48;
        }
"""
auto_light_css = """
        @media (prefers-color-scheme: light) {
            .stApp {
                --cp-bg: linear-gradient(180deg, #f3f6fb 0%, #e7edf6 100%);
                --cp-panel: rgba(255, 255, 255, 0.94);
                --cp-ink: #0b1120; --cp-muted: #475569;
                --cp-line: rgba(180, 83, 9, 0.28);
                --cp-yellow: #b45309; --cp-tp: #059669; --cp-sl: #e11d48;
            }
        }
"""
mode_css = light_css if theme_mode == "Light" else (auto_light_css if theme_mode == "Auto" else "")
c_yellow = "#b45309" if is_light_ui else "#fcee0a"
c_tp = "#059669" if is_light_ui else "#00e5a0"
c_sl = "#e11d48" if is_light_ui else "#ff2a6d"

st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700;800&display=swap" rel="stylesheet">
    <style>
        .stApp {{
            --cp-bg: radial-gradient(circle at 8% 0%, rgba(252, 238, 10, 0.09) 0%, transparent 40%),
                     radial-gradient(circle at 92% 4%, rgba(252, 238, 10, 0.06) 0%, transparent 35%),
                     repeating-linear-gradient(0deg, rgba(255,255,255,0.015) 0px, rgba(255,255,255,0.015) 1px, transparent 1px, transparent 3px),
                     linear-gradient(180deg, #070a12 0%, #04060b 100%);
            --cp-panel: rgba(12, 17, 29, 0.92);
            --cp-ink: #e6edf7; --cp-muted: #8b9bb4;
            --cp-line: rgba(252, 238, 10, 0.24);
            --cp-yellow: #fcee0a; --cp-tp: #00e5a0; --cp-sl: #ff2a6d;
            background: var(--cp-bg); color: var(--cp-ink);
            font-family: 'Inter', sans-serif; font-variant-numeric: tabular-nums;
        }}
        {mode_css}
        .block-container {{ max-width: 720px; padding: 0.45rem 0.7rem 4.4rem 0.7rem; }}
        .cp-hdr {{
            display:flex; justify-content:space-between; align-items:center;
            background: var(--cp-panel); border-left:4px solid var(--cp-yellow);
            border-bottom:1px solid var(--cp-line); padding:9px 13px;
            clip-path: polygon(0 0, calc(100% - 16px) 0, 100% 16px, 100% 100%, 0 100%);
        }}
        .cp-gap-down {{ height: 6px; margin-bottom: 4px; }}
        .cp-brand {{ font-family:'Orbitron',sans-serif; font-size:0.95rem; font-weight:900; letter-spacing:0.06em; }}
        .cp-ver {{ font-family:'JetBrains Mono',monospace; font-size:0.58rem; color:var(--cp-yellow); letter-spacing:0.08em; }}
        .cp-live {{ display:inline-flex; align-items:center; gap:5px; font-family:'JetBrains Mono',monospace; font-size:0.62rem; font-weight:800; color:#00e5a0; background:rgba(0,229,160,0.12); border:1px solid #00e5a0; padding:2px 8px; letter-spacing:0.08em; }}
        .cp-dot {{ width:6px; height:6px; border-radius:50%; background:#00e5a0; }}
        .cp-sess {{ display:flex; justify-content:space-between; align-items:center; background:var(--cp-panel); border:1px solid var(--cp-line); padding:5px 10px; margin-bottom:5px; font-family:'JetBrains Mono',monospace; font-size:0.63rem; color:var(--cp-muted); }}
        .cp-quotes {{ display:grid; grid-template-columns:repeat(3,1fr); gap:5px; margin-bottom:6px; font-family:'JetBrains Mono',monospace; }}
        @media (max-width:600px) {{ .cp-quotes {{ grid-template-columns:1fr; }} }}
        .cp-qcard {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:6px 8px; display:flex; justify-content:space-between; align-items:center; }}
        .cp-qsym {{ font-size:0.64rem; font-weight:800; color:var(--cp-ink); }}
        .cp-qlh {{ font-size:0.52rem; color:var(--cp-muted); }}
        .cp-qba {{ text-align:right; line-height:1.15; }}
        .cp-sec {{ display:flex; align-items:baseline; gap:7px; margin:10px 0 4px 0; }}
        .cp-code {{ font-family:'JetBrains Mono',monospace; font-size:0.6rem; font-weight:700; color:var(--cp-yellow); }}
        .cp-title {{ font-family:'Orbitron',sans-serif; font-size:0.65rem; font-weight:800; letter-spacing:0.1em; text-transform:uppercase; }}
        .cp-meta {{ margin-left:auto; font-family:'JetBrains Mono',monospace; font-size:0.56rem; color:var(--cp-muted); }}
        .cp-sig {{
            display:flex; justify-content:space-between; align-items:center; gap:10px;
            background:var(--cp-panel); border-left:4px solid var(--cp-yellow);
            border-top:1px solid var(--cp-yellow); border-right:1px solid var(--cp-line); border-bottom:1px solid var(--cp-line);
            padding:10px 12px; margin:3px 0 4px 0;
            clip-path: polygon(0 0, 100% 0, 100% calc(100% - 10px), calc(100% - 10px) 100%, 0 100%);
        }}
        .cp-ai-strip {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:var(--cp-muted); padding:2px 2px 4px 2px; }}
        .cp-golden {{
            display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;
            background:rgba(252,238,10,0.08); border:1px solid var(--cp-yellow);
            padding:7px 11px; margin:4px 0 5px 0; font-family:'JetBrains Mono',monospace; font-size:0.64rem;
        }}
        .cp-levels {{ display:grid; grid-template-columns:repeat(6,1fr); gap:5px; margin:4px 0 8px 0; }}
        @media (max-width:640px) {{ .cp-levels {{ grid-template-columns:repeat(2,1fr); }} }}
        .cp-lvl {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:6px 5px; text-align:center; }}
        .cp-lvl-exec {{ border:1px solid var(--cp-yellow); background:rgba(252,238,10,0.09); }}
        .cp-lvl-tp {{ border-color:rgba(0,229,160,0.35); }}
        .cp-lvl-sl {{ border-color:rgba(255,42,109,0.35); }}
        .cp-lvl-k {{ font-family:'JetBrains Mono',monospace; font-size:0.54rem; color:var(--cp-muted); letter-spacing:0.08em; }}
        .cp-lvl-v {{ font-family:'JetBrains Mono',monospace; font-size:0.82rem; font-weight:700; margin-top:1px; }}
        .cp-lvl-s {{ font-family:'JetBrains Mono',monospace; font-size:0.54rem; color:var(--cp-muted); }}
        .cp-perf {{ display:grid; grid-template-columns:repeat(6,1fr); gap:5px; margin:3px 0 8px 0; }}
        @media (max-width:560px) {{ .cp-perf {{ grid-template-columns:repeat(3,1fr); }} }}
        .cp-cell {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:6px 4px; text-align:center; font-family:'JetBrains Mono',monospace; }}
        .cp-cell-k {{ font-size:0.54rem; color:var(--cp-muted); letter-spacing:0.08em; }}
        .cp-cell-v {{ font-size:0.86rem; font-weight:800; margin-top:1px; }}
        .cp-trend {{ background:var(--cp-panel); border-left:3px solid var(--cp-yellow); border-top:1px solid var(--cp-line); border-right:1px solid var(--cp-line); border-bottom:1px solid var(--cp-line); padding:6px 10px; margin:4px 0 6px 0; font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:var(--cp-muted); }}
        .cp-conds {{ display:grid; grid-template-columns:repeat(3,1fr); gap:5px; margin-bottom:8px; }}
        @media (max-width:560px) {{ .cp-conds {{ grid-template-columns:repeat(2,1fr); }} }}
        .cp-cond {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:7px 9px; }}
        .cp-cond-k {{ font-family:'JetBrains Mono',monospace; font-size:0.55rem; color:var(--cp-muted); letter-spacing:0.08em; }}
        .cp-cond-v {{ font-family:'JetBrains Mono',monospace; font-size:0.84rem; font-weight:800; margin-top:1px; }}
        .cp-cond-s {{ font-size:0.59rem; color:var(--cp-muted); margin-top:1px; }}
        .cp-order {{ display:flex; justify-content:space-between; align-items:center; gap:8px; background:var(--cp-panel); border:1px solid var(--cp-line); padding:7px 10px; margin-bottom:5px; }}
        .cp-badge {{ font-family:'JetBrains Mono',monospace; font-size:0.58rem; font-weight:700; padding:2px 6px; border:1px solid currentColor; }}
        .cp-foot {{ text-align:center; font-family:'JetBrains Mono',monospace; font-size:0.56rem; color:var(--cp-muted); margin:12px 0 4px 0; letter-spacing:0.06em; }}
        div[data-testid="stSegmentedControl"] button {{ border-radius:0 !important; font-family:'JetBrains Mono',monospace !important; font-size:0.68rem !important; border-color: var(--cp-line) !important; padding: 0.28rem 0.5rem !important; }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
            background: {c_yellow} !important;
            border: 1px solid {c_yellow} !important;
            color: #070a12 !important;
            font-weight: 800 !important;
        }}
        .st-key-floating_refresh_btn {{ position:fixed; bottom:16px; left:16px; z-index:9999; width:auto !important; }}
        .st-key-floating_refresh_btn button {{
            width:auto !important; padding:7px 14px !important; border-radius:0 !important;
            background:{c_yellow} !important; color:#070a12 !important;
            border:1px solid {c_yellow} !important; font-family:'Orbitron',sans-serif !important;
            font-size:0.68rem !important; font-weight:900 !important; letter-spacing:0.08em !important;
            clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=25, show_spinner=False)
def fetch_candles(key: str, tf: str) -> pd.DataFrame:
    cfg = ASSETS[key]
    interval, rng, _, _ = TF_CFG[tf]
    rows = []
    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "1d": "1d"}[tf]
            r = requests.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 260}, timeout=6)
            r.raise_for_status()
            rows = [{"Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]), "Close": float(x[4]), "Vol": float(x[5])} for x in r.json()]
        else:
            r = requests.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(cfg['ticker'])}",
                params={"interval": interval, "range": rng}, headers={"User-Agent": "Mozilla/5.0"}, timeout=6,
            )
            r.raise_for_status()
            q = r.json()["chart"]["result"][0]["indicators"]["quote"][0]
            vols = q.get("volume") or [1.0] * len(q["close"])
            for o, h, l, c, v in zip(q["open"], q["high"], q["low"], q["close"], vols):
                if None not in (o, h, l, c):
                    rows.append({"Open": float(o), "High": float(h), "Low": float(l), "Close": float(c), "Vol": float(v or 1.0)})
    except Exception:
        rows = []

    if len(rows) < 80:
        base = cfg["base"]
        cur = base
        rows = []
        for i in range(260):
            step = math.sin(i / 8.5) * base * 0.0018 + ((i % 7) - 3) * base * 0.00035
            o, c = cur, max(base * 0.7, cur + step)
            rows.append({"Open": o, "High": max(o, c) + base * 0.001, "Low": min(o, c) - base * 0.001, "Close": c, "Vol": 100.0 + (i % 15) * 12.0})
            cur = c
    df_out = pd.DataFrame(rows[-260:])
    digits = cfg["mt5_digits"]
    for col in ("Open", "High", "Low", "Close"):
        df_out[col] = df_out[col].astype(float).round(digits)
    return df_out


@st.cache_data(ttl=180, show_spinner=False)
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
    if "Vol" not in d.columns:
        d["Vol"] = 1.0

    d["EMA_9"] = d["Close"].ewm(span=9, adjust=False).mean()
    d["EMA_21"] = d["Close"].ewm(span=21, adjust=False).mean()
    d["EMA_50"] = d["Close"].ewm(span=50, adjust=False).mean()
    d["EMA_200"] = d["Close"].ewm(span=min(200, max(30, len(d))), adjust=False).mean()
    d["EMA_Spread"] = ((d["EMA_9"] - d["EMA_21"]) / d["Close"].replace(0, np.nan)).fillna(0.0)
    d["EMA_200_Dist"] = ((d["Close"] - d["EMA_200"]) / d["Close"].replace(0, np.nan)).fillna(0.0)

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    d["RSI"] = (100 - (100 / (1 + gain / loss))).fillna(50.0)

    macd = d["Close"].ewm(span=12, adjust=False).mean() - d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD_Hist"] = (macd - macd.ewm(span=9, adjust=False).mean()).fillna(0.0)

    bb_mid = d["Close"].rolling(20).mean().bfill()
    bb_std = d["Close"].rolling(20).std().bfill().replace(0, np.nan)
    d["BB_PctB"] = ((d["Close"] - (bb_mid - 2 * bb_std)) / (4 * bb_std)).clip(0.0, 1.0).fillna(0.5)
    d["BB_Width"] = ((4 * bb_std) / bb_mid.replace(0, np.nan)).fillna(0.0)

    d["Donch_High"] = d["High"].rolling(20).max().bfill()
    d["Donch_Low"] = d["Low"].rolling(20).min().bfill()
    d["Swing_High"] = d["High"].rolling(10).max().bfill()
    d["Swing_Low"] = d["Low"].rolling(10).min().bfill()

    tr = pd.concat([d["High"] - d["Low"], (d["High"] - d["Close"].shift()).abs(), (d["Low"] - d["Close"].shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean().bfill()

    up_move = d["High"].diff()
    down_move = -d["Low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_safe = d["ATR"].replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=d.index).rolling(14).mean() / atr_safe
    minus_di = 100.0 * pd.Series(minus_dm, index=d.index).rolling(14).mean() / atr_safe
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    d["ADX"] = dx.rolling(14).mean().fillna(20.0)

    low_14 = d["Low"].rolling(14).min().bfill()
    high_14 = d["High"].rolling(14).max().bfill()
    stoch_k = (100.0 * (d["Close"] - low_14) / (high_14 - low_14).replace(0, np.nan)).clip(0.0, 100.0).fillna(50.0)
    d["Stoch_K"] = stoch_k
    d["Stoch_D"] = stoch_k.rolling(3).mean().fillna(50.0)

    tp = (d["High"] + d["Low"] + d["Close"]) / 3.0
    tp_sma = tp.rolling(20).mean().bfill()
    tp_mad = (tp - tp_sma).abs().rolling(20).mean().bfill().replace(0, np.nan)
    d["CCI"] = ((tp - tp_sma) / (0.015 * tp_mad)).clip(-250.0, 250.0).fillna(0.0)

    sign = np.sign(d["Close"].diff().fillna(0.0))
    obv = (sign * d["Vol"].fillna(1.0)).cumsum()
    d["OBV_Slope"] = obv.diff(5).fillna(0.0)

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
    adx = float(last["ADX"])
    c = float(last["Close"])
    if c > e9 > e21 and e21 >= e50 * 0.998:
        return "BULLISH", c_tp, f"ADX {adx:.0f} · EMA stack ascending; pullbacks favored."
    if c < e9 < e21 and e21 <= e50 * 1.002:
        return "BEARISH", c_sl, f"ADX {adx:.0f} · EMA stack descending; rallies favored."
    return "RANGE", c_yellow, f"ADX {adx:.0f} · Chop/transition; wait for confluence."


def _strategy_bias_series(df: pd.DataFrame, strat: str) -> np.ndarray:
    c = df["Close"].to_numpy(dtype=float)
    e9 = df["EMA_9"].to_numpy(dtype=float)
    e21 = df["EMA_21"].to_numpy(dtype=float)
    e50 = df["EMA_50"].to_numpy(dtype=float)
    rsi = df["RSI"].to_numpy(dtype=float)
    macd = df["MACD_Hist"].to_numpy(dtype=float)
    adx = df["ADX"].to_numpy(dtype=float)
    sk = df["Stoch_K"].to_numpy(dtype=float)
    cci = df["CCI"].to_numpy(dtype=float)
    obv_s = df["OBV_Slope"].to_numpy(dtype=float)
    pat = df["Pattern_Score"].to_numpy(dtype=float)
    bb_pct = df["BB_PctB"].to_numpy(dtype=float)
    bb_w = df["BB_Width"].to_numpy(dtype=float)
    bb_med = pd.Series(bb_w).rolling(40).median().bfill().to_numpy(dtype=float)
    dh = df["Donch_High"].shift(1).bfill().to_numpy(dtype=float)
    dl = df["Donch_Low"].shift(1).bfill().to_numpy(dtype=float)

    if strat == "EMA Stack + Pullback":
        return np.where((c > e9) & (e9 > e21) & (e21 > e50) & (bb_pct <= 0.78), 1, np.where((c < e9) & (e9 < e21) & (e21 < e50) & (bb_pct >= 0.22), -1, 0))
    if strat == "BB Squeeze Breakout":
        sq = bb_w < (bb_med * 0.80)
        return np.where(sq & (bb_pct >= 0.55) & (obv_s >= 0), 1, np.where(sq & (bb_pct <= 0.45) & (obv_s <= 0), -1, 0))
    if strat == "RSI Mean Reversion":
        return np.where((rsi <= 34) & (pat >= 0), 1, np.where((rsi >= 66) & (pat <= 0), -1, 0))
    if strat == "ADX + MACD Trend":
        return np.where((adx >= 22) & (macd > 0) & (e9 >= e21), 1, np.where((adx >= 22) & (macd < 0) & (e9 <= e21), -1, 0))
    if strat == "Stoch/CCI Reversal":
        return np.where((sk <= 26) & (cci <= -85), 1, np.where((sk >= 74) & (cci >= 85), -1, 0))
    if strat == "Donchian Breakout":
        return np.where((c >= dh) & (obv_s >= 0) & (adx >= 20), 1, np.where((c <= dl) & (obv_s <= 0) & (adx >= 20), -1, 0))
    if strat == "Scalp Micro-Sweep":
        return np.where((pat > 0) & (sk <= 38), 1, np.where((pat < 0) & (sk >= 62), -1, 0))
    return np.where((c > e9) & (macd > 0) & (bb_pct <= 0.75), 1, np.where((c < e9) & (macd < 0) & (bb_pct >= 0.25), -1, 0))


@st.cache_data(ttl=LEARNING_TTL, show_spinner=False)
def learn_30m_matrix(active_key: str, tf: str, risk_key: str, news_bias_val: float, epoch_30m: int):
    best_by_combo = {}
    mtf_biases = []
    acc_modes = ["USD $", "USC ¢"]

    for k, cfg_k in ASSETS.items():
        spread_px_k = cfg_k["mt5_spread_pts"] * cfg_k["mt5_point"]
        for tf_scan in TIMEFRAMES:
            d_scan = compute_indicators(fetch_candles(k, tf_scan))
            if k == active_key:
                mtf_biases.append(float(np.sign(float(d_scan["EMA_Spread"].iloc[-1]) + 0.002 * (float(d_scan["RSI"].iloc[-1]) - 50.0) / 50.0)))
            for rk, r_preset in RISK_PRESETS.items():
                h_r = r_preset["horizon"]
                m_r = r_preset["atr_mult"]
                atr_safe = d_scan["ATR"].replace(0, np.nan)
                fwd_r = ((d_scan["Close"].shift(-h_r) - d_scan["Close"]).abs() - spread_px_k) / (atr_safe * m_r)
                fwd_dir = (d_scan["Close"].shift(-h_r) - d_scan["Close"]) / (atr_safe * m_r)
                pool = [s for s in STRATEGY_NAMES if s.startswith("Scalp")] + STRATEGY_NAMES if rk == "Scalper" else STRATEGY_NAMES

                win_s = d_scan.tail(FIXED_RELEARN_WINDOW)
                fwd_ret_s = (win_s["Close"].shift(-h_r) - win_s["Close"]) / win_s["Close"].replace(0, np.nan)
                ind_corrs = {}
                for col in INDICATOR_COLS:
                    ser = win_s[col].astype(float)
                    med = float(ser.median())
                    mad = float((ser - med).abs().median())
                    vote = np.tanh(((ser - med) / (mad * 1.4826 + 1e-9)).clip(-3.0, 3.0).to_numpy(dtype=float))
                    corr = float(np.corrcoef(vote[:-h_r], fwd_ret_s.iloc[:-h_r].fillna(0.0).to_numpy(dtype=float))[0, 1]) if len(win_s) > 25 else 0.0
                    ind_corrs[col] = abs(corr) if np.isfinite(corr) else 0.0
                best_ind = max(ind_corrs, key=ind_corrs.get)

                for am in acc_modes:
                    is_cent = "USC" in am
                    scored = []
                    for s in pool:
                        sig = _strategy_bias_series(d_scan, s)[:-h_r]
                        r_k = sig * fwd_dir.iloc[:-h_r].to_numpy(dtype=float)
                        edge_k = np.abs(sig) * fwd_r.iloc[:-h_r].to_numpy(dtype=float)
                        mask = np.isfinite(r_k) & np.isfinite(edge_k)
                        r_k, edge_k = r_k[mask], edge_k[mask]
                        if len(r_k) > 0:
                            active_rate = float(np.mean(sig != 0))
                            score = float(np.mean(r_k) + 0.12 * np.mean(edge_k) + 0.15 * active_rate - (0.14 * np.std(r_k) if is_cent else 0.05 * np.std(r_k)))
                            hit = float(np.mean(r_k >= 0.35)) * 100.0
                            scored.append((s, score, hit))
                    scored.sort(key=lambda x: x[1], reverse=True)
                    top_s, _, top_hit = scored[0] if scored else (pool[0], 0.0, 50.0)
                    best_by_combo[(k, tf_scan, rk, am)] = (top_s, top_hit, best_ind)

    best_strat, best_hit, best_entry_ind = best_by_combo.get(
        (active_key, tf, risk_key, "USD $"), (STRATEGY_NAMES[0], 50.0, "EMA_Spread")
    )

    df = compute_indicators(fetch_candles(active_key, tf))
    win = df.tail(FIXED_RELEARN_WINDOW).copy()
    horizon = RISK_PRESETS[risk_key]["horizon"]
    fwd_ret = (win["Close"].shift(-horizon) - win["Close"]) / win["Close"].replace(0, np.nan)

    ind_weights, ind_votes = {}, []
    for col in INDICATOR_COLS:
        series = win[col].astype(float)
        med = float(series.median())
        mad = float((series - med).abs().median())
        vote = np.tanh(((series - med) / (mad * 1.4826 + 1e-9)).clip(-3.0, 3.0).to_numpy(dtype=float))
        corr = float(np.corrcoef(vote[:-horizon], fwd_ret.iloc[:-horizon].fillna(0.0).to_numpy(dtype=float))[0, 1]) if len(win) > 25 else 0.0
        if not np.isfinite(corr):
            corr = 0.0
        w_col = max(0.15, abs(corr) + 0.35)
        ind_weights[col] = w_col
        ind_votes.append(w_col * vote[-1])

    ind_prob = float(np.clip(0.5 + 0.34 * np.tanh(sum(ind_votes) / (sum(ind_weights.values()) or 1.0)), 0.06, 0.94))
    top_indicators = [k for k, _ in sorted(ind_weights.items(), key=lambda x: x[1], reverse=True)[:3]]

    ml_up, cv_acc = ind_prob, 54.0
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

        feat = pd.DataFrame({
            "ema_s": win["EMA_Spread"], "ema200": win["EMA_200_Dist"],
            "rsi": (win["RSI"] - 50.0) / 50.0, "macd": win["MACD_Hist"] / (win["ATR"].replace(0, np.nan) + 1e-9),
            "bb": win["BB_PctB"] - 0.5, "adx": (win["ADX"] - 25.0) / 25.0,
            "sk": (win["Stoch_K"] - 50.0) / 50.0, "cci": win["CCI"] / 150.0,
            "obv": np.tanh(win["OBV_Slope"] / (win["OBV_Slope"].abs().rolling(20).mean().replace(0, np.nan) + 1e-9)),
            "pat": win["Pattern_Score"],
        }).fillna(0.0)
        target = (win["Close"].shift(-horizon) > win["Close"]).astype(int)
        X_tr, y_tr = feat.iloc[:-horizon], target.iloc[:-horizon]
        if len(X_tr) >= 60 and y_tr.nunique() == 2:
            split = int(len(X_tr) * 0.75)
            rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=1).fit(X_tr.iloc[:split], y_tr.iloc[:split])
            hgb = HistGradientBoostingClassifier(max_iter=80, max_depth=3, random_state=42).fit(X_tr.iloc[:split], y_tr.iloc[:split])
            val_p = 0.5 * rf.predict_proba(X_tr.iloc[split:])[:, 1] + 0.5 * hgb.predict_proba(X_tr.iloc[split:])[:, 1]
            cv_acc = float(np.mean((val_p >= 0.5).astype(int) == y_tr.iloc[split:].values)) * 100.0

            rf_full = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=1).fit(X_tr, y_tr)
            hgb_full = HistGradientBoostingClassifier(max_iter=80, max_depth=3, random_state=42).fit(X_tr, y_tr)
            ml_p = 0.5 * float(rf_full.predict_proba(feat.iloc[[-1]])[0][1]) + 0.5 * float(hgb_full.predict_proba(feat.iloc[[-1]])[0][1])
            ml_up = 0.58 * ml_p + 0.42 * ind_prob
    except Exception:
        pass

    mtf_align = float(np.mean(mtf_biases)) if mtf_biases else 0.0
    news_align = float(np.clip(news_bias_val / 0.35, -1.0, 1.0)) if news_bias_val != 0 else 0.0
    adx_bonus = float(np.clip((float(df["ADX"].iloc[-1]) - 18.0) * 0.35, 0.0, 10.0))
    entry_quality_score = float(
        np.clip(50.0 + abs(ml_up - 0.5) * 82.0 + (best_hit - 50.0) * 0.45 + mtf_align * 8.0 + news_align * 6.0 + adx_bonus, 35.0, 99.0)
    )
    return best_by_combo, ml_up, cv_acc, entry_quality_score, top_indicators, mtf_align, best_entry_ind


def build_orders_for_tf_risk(df: pd.DataFrame, asset_key: str, tf: str, risk_key: str):
    cfg = ASSETS[asset_key]
    digits = cfg["mt5_digits"]
    point_sz = cfg["mt5_point"]
    spread_px = cfg["mt5_spread_pts"] * point_sz
    pip = cfg["pip_size"]
    r_cfg = RISK_PRESETS[risk_key]
    tf_sec = TF_CFG[tf][3]
    now_myt = datetime.now(MYT)
    last_bid = round_mt5(float(df["Close"].iloc[-1]), digits)
    last_ask = round_mt5(last_bid + spread_px, digits)

    orders = []
    step_bars = 4 if risk_key == "Scalper" else 6
    for idx in range(max(30, len(df) - 36), len(df), step_bars):
        row = df.iloc[idx]
        bar_bid = round_mt5(float(row["Close"]), digits)
        bar_ask = round_mt5(bar_bid + spread_px, digits)
        atr = float(row["ATR"])
        sl_d = max(point_sz * 25, atr * r_cfg["atr_mult"])
        tp1_d = sl_d * (r_cfg["rr"] * 0.5)
        tp2_d = sl_d * r_cfg["rr"]
        tp3_d = sl_d * (r_cfg["rr"] * 1.5)
        side = "BUY" if (float(row["MACD_Hist"]) + (float(row["RSI"]) - 50.0) * 0.05) >= 0 else "SELL"

        if side == "BUY":
            entry = bar_ask
            sl = round_mt5(bar_bid - sl_d, digits)
            tp1 = round_mt5(bar_bid + tp1_d, digits)
            tp2 = round_mt5(bar_bid + tp2_d, digits)
            tp3 = round_mt5(bar_bid + tp3_d, digits)
        else:
            entry = bar_bid
            sl = round_mt5(bar_ask + sl_d, digits)
            tp1 = round_mt5(bar_ask - tp1_d, digits)
            tp2 = round_mt5(bar_ask - tp2_d, digits)
            tp3 = round_mt5(bar_ask - tp3_d, digits)

        entry_ts = now_myt - timedelta(seconds=tf_sec * (len(df) - 1 - idx))
        tp1_hit_ts = None
        hit_ts = entry_ts.strftime("%d %b %H:%M")
        status = "OPEN"
        exit_p = last_bid if side == "BUY" else last_ask
        r_pnl = None

        for j in range(idx + 1, len(df)):
            bar_hi_bid = float(df["High"].iloc[j])
            bar_lo_bid = float(df["Low"].iloc[j])
            bar_hi_ask = bar_hi_bid + spread_px
            bar_lo_ask = bar_lo_bid + spread_px
            bar_ts = now_myt - timedelta(seconds=tf_sec * (len(df) - 1 - j))
            ts_str = bar_ts.strftime("%d %b %H:%M")

            if side == "BUY":
                if bar_lo_bid <= sl:
                    status, r_pnl, exit_p, hit_ts = "SL HIT", -1.0, sl, ts_str
                    break
                if tp1_hit_ts is None and bar_hi_bid >= tp1:
                    tp1_hit_ts = ts_str
                if bar_hi_bid >= tp3:
                    status, r_pnl, exit_p, hit_ts = "TP HIT", r_cfg["rr"] * 1.5, tp3, ts_str
                    break
            else:
                if bar_hi_ask >= sl:
                    status, r_pnl, exit_p, hit_ts = "SL HIT", -1.0, sl, ts_str
                    break
                if tp1_hit_ts is None and bar_lo_ask <= tp1:
                    tp1_hit_ts = ts_str
                if bar_lo_ask <= tp3:
                    status, r_pnl, exit_p, hit_ts = "TP HIT", r_cfg["rr"] * 1.5, tp3, ts_str
                    break

        if status == "OPEN" and tp1_hit_ts is not None:
            status = "TP1 HIT"
            hit_ts = tp1_hit_ts

        move = (exit_p - entry) if side == "BUY" else (entry - exit_p)
        if r_pnl is None:
            r_pnl = (0.5 * r_cfg["rr"] + 0.5 * (move / sl_d)) if tp1_hit_ts else (move / sl_d)

        orders.append({
            "Timestamp": hit_ts,
            "Asset": cfg["mt5_symbol"], "TF": tf, "Risk": risk_key, "Side": side,
            "Entry": entry, "SL": sl, "TP1": tp1, "TP2": tp2, "TP3": tp3,
            "Status": status, "R_PnL": round(float(r_pnl), 2), "Pips": round(move / pip, 1),
        })
    return orders[::-1]


@st.cache_data(ttl=60, show_spinner=False)
def build_all_tf_risk_orders(asset_key: str, close_sig: tuple):
    rows = []
    for tf_k in TIMEFRAMES:
        d_tf = compute_indicators(fetch_candles(asset_key, tf_k))
        for r_k in RISK_PRESETS:
            rows.extend(build_orders_for_tf_risk(d_tf, asset_key, tf_k, r_k))
    return pd.DataFrame(rows)


def render_tradingview(sym, interval, tv_theme_mode: str):
    html = f"""
    <div style="height:340px;width:100%;border:1px solid rgba(252,238,10,0.28);overflow:hidden;">
      <div id="tv_pro" style="height:340px;width:100%;"></div>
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
    components.html(html, height=350)


# --- Header + LIVE Badge ---
st.markdown(
    f"""
    <div class="cp-hdr">
        <div>
            <div class="cp-brand">Multi-Market Signal</div>
            <div class="cp-ver">{APP_VERSION} · MT5 MOBILE QUOTES · {theme_mode.upper()}</div>
        </div>
        <div class="cp-live"><span class="cp-dot"></span>LIVE</div>
    </div>
    <div class="cp-gap-down"></div>
    """,
    unsafe_allow_html=True,
)

# --- Session Strip ---
active_market_for_bar = st.session_state.get("market_selector", "GOLD") or "GOLD"
s_col_top, s_time_top, s_rem_top = get_market_session_simple(ASSETS[active_market_for_bar]["session_mode"], datetime.now(MYT))
st.markdown(
    f"""
    <div class="cp-sess">
        <span><b style="color:{s_col_top};">■</b> {s_time_top}</span>
        <span style="color:{s_col_top}; font-weight:700;">{s_rem_top}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- MT5 Mobile Quotes Strip (XAUUSD / BTCUSD / USOIL) ---
tf_for_quotes = st.session_state.get("tf_selector", "1m") or "1m"
quote_cards = []
for k_q, cfg_q in ASSETS.items():
    df_q = fetch_candles(k_q, tf_for_quotes)
    d_q = cfg_q["mt5_digits"]
    spr_q = cfg_q["mt5_spread_pts"] * cfg_q["mt5_point"]
    bid_q = round_mt5(float(df_q["Close"].iloc[-1]), d_q)
    ask_q = round_mt5(bid_q + spr_q, d_q)
    lo_q = round_mt5(float(df_q["Low"].min()), d_q)
    hi_q = round_mt5(float(df_q["High"].max()), d_q)
    chg_q = bid_q - float(df_q["Open"].iloc[-1])
    col_q = "#00e5a0" if chg_q >= 0 else "#ef4444"
    quote_cards.append(
        f"<div class='cp-qcard'>"
        f"<div><div class='cp-qsym'>{cfg_q['icon']} {cfg_q['mt5_symbol']}</div>"
        f"<div class='cp-qlh'>L: {fmt_mt5(lo_q, d_q)} · H: {fmt_mt5(hi_q, d_q)}</div></div>"
        f"<div class='cp-qba'>{fmt_mt5_mobile(bid_q, d_q, col_q, 0.85)} &nbsp; {fmt_mt5_mobile(ask_q, d_q, col_q, 0.85)}</div>"
        f"</div>"
    )
st.markdown(f"<div class='cp-quotes'>{''.join(quote_cards)}</div>", unsafe_allow_html=True)

# --- Separated Selector Sections ---
hud_label("01", "Market")
asset_key = st.segmented_control(
    "Market", list(ASSETS.keys()), default="GOLD", key="market_selector",
    format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['mt5_symbol']}",
    width="stretch", label_visibility="collapsed",
) or "GOLD"

hud_label("02", "Timeframe")
timeframe = st.segmented_control(
    "Timeframe", TIMEFRAMES, default="1m", key="tf_selector",
    width="stretch", label_visibility="collapsed",
) or "1m"

hud_label("03", "Risk Level")
risk_profile = st.segmented_control(
    "Risk Level", ["Low", "Mid", "High", "Scalper"], default="Scalper", key="risk_selector",
    format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else ('🔴' if x == 'High' else '⚡'))} {x}",
    width="stretch", label_visibility="collapsed",
) or "Scalper"

hud_label("04", "Account Mode")
account_mode = st.segmented_control(
    "Account Mode", ["USD $", "USC ¢"], default="USD $", key="acc_mode_selector",
    width="stretch", label_visibility="collapsed",
) or "USD $"

asset_cfg = ASSETS[asset_key]
mt5_symbol = asset_cfg["mt5_symbol"]
mt5_digits = asset_cfg["mt5_digits"]
mt5_point = asset_cfg["mt5_point"]
mt5_spread_pts = asset_cfg["mt5_spread_pts"]
mt5_spread_px = mt5_spread_pts * mt5_point
is_cent = account_mode == "USC ¢"
p = RISK_PRESETS[risk_profile]
_, atr_sl_mult, risk_reward, conf_threshold, _, pullback_mult = (
    p["risk_pct"], p["atr_mult"], p["rr"], p["conf"], p["horizon"], p["pullback"]
)
_, _, tv_interval, bar_secs = TF_CFG[timeframe]

# --- Data & 30-Minute Dual-Account AI Engine ---
now_epoch = int(time.time())
epoch_30m = now_epoch // LEARNING_TTL
next_learn_mins = max(1, int(((epoch_30m + 1) * LEARNING_TTL - now_epoch) // 60))

usd_myr = fetch_fx()
raw_df = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)
close_tail = tuple(np.round(df["Close"].tail(12).values, mt5_digits))

best_by_combo, ml_up_prob, cv_acc, golden_score, top_indicators, mtf_align, _ = (
    learn_30m_matrix(asset_key, timeframe, risk_profile, news_bias, epoch_30m)
)
strategy_name, best_hit_rate, best_entry_ind = best_by_combo.get(
    (asset_key, timeframe, risk_profile, account_mode), (STRATEGY_NAMES[0], 50.0, "EMA_Spread")
)
strat_bias = int(_strategy_bias_series(df, strategy_name)[-1])
trend_label, trend_color, trend_note = classify_trend(df)

all_orders_df = build_all_tf_risk_orders(asset_key, (close_tail[-1], len(df), news_bias))
orders_df = all_orders_df[(all_orders_df["TF"] == timeframe) & (all_orders_df["Risk"] == risk_profile)].copy()

if "ai_adaptive_memory" not in st.session_state:
    st.session_state["ai_adaptive_memory"] = {"cycles": 0, "prior_bias": 0.0}
mem = st.session_state["ai_adaptive_memory"]
mem["cycles"] += 1
tp_n = int((orders_df["Status"] == "TP HIT").sum())
sl_n = int((orders_df["Status"] == "SL HIT").sum())
hist_edge = ((tp_n - sl_n) / max(1, tp_n + sl_n)) * 0.06
mem["prior_bias"] = float(np.clip(0.75 * mem["prior_bias"] + 0.25 * hist_edge, -0.08, 0.08))

latest_row = df.iloc[-1]
bid_price = round_mt5(float(latest_row["Close"]), mt5_digits)
ask_price = round_mt5(bid_price + mt5_spread_px, mt5_digits)
low_price = round_mt5(float(df["Low"].min()), mt5_digits)
high_price = round_mt5(float(df["High"].max()), mt5_digits)
cur_atr = float(latest_row["ATR"])
swing_hi = float(latest_row["Swing_High"])
swing_lo = float(latest_row["Swing_Low"])
adx_now = float(latest_row["ADX"])

if "signal_tracker" not in st.session_state:
    st.session_state["signal_tracker"] = {}


def compute_current_signal_state():
    now_myt = datetime.now(MYT)
    w = news_weight / 100.0
    combined = float(
        np.clip((1.0 - w) * ml_up_prob + w * ((news_bias + 1.0) / 2.0) + 0.09 * strat_bias + 0.04 * mtf_align + mem["prior_bias"], 0.05, 0.95)
    )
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
        tracker[tracker_key] = {"signal": signal, "start_epoch_ms": int(time.time() * 1000)}

    adx_scale = 0.82 if adx_now >= 30 else (1.15 if adx_now < 20 else 1.0)
    raw_sl_d = max(mt5_point * 25, cur_atr * atr_sl_mult * adx_scale)
    pull_d = cur_atr * pullback_mult * (0.85 if adx_now >= 28 else 1.05)

    if signal == "BUY":
        quote_side = "ASK"
        normal_entry = ask_price
        golden_entry = round_mt5(ask_price - pull_d, mt5_digits)
        struct_sl = min(swing_lo - mt5_point * 10, golden_entry - mt5_spread_px - raw_sl_d * 0.7)
        sl = round_mt5(max(golden_entry - mt5_spread_px - raw_sl_d * 1.45, struct_sl), mt5_digits)
        sl_d = max(mt5_point * 25, (golden_entry - mt5_spread_px) - sl)
        tp_d = sl_d * risk_reward
        tp1 = round_mt5(golden_entry + 0.5 * tp_d, mt5_digits)
        tp2 = round_mt5(golden_entry + tp_d, mt5_digits)
        tp3 = round_mt5(golden_entry + 1.5 * tp_d, mt5_digits)
    elif signal == "SELL":
        quote_side = "BID"
        normal_entry = bid_price
        golden_entry = round_mt5(bid_price + pull_d, mt5_digits)
        struct_sl = max(swing_hi + mt5_point * 10, golden_entry + mt5_spread_px + raw_sl_d * 0.7)
        sl = round_mt5(min(golden_entry + mt5_spread_px + raw_sl_d * 1.45, struct_sl), mt5_digits)
        sl_d = max(mt5_point * 25, sl - (golden_entry + mt5_spread_px))
        tp_d = sl_d * risk_reward
        tp1 = round_mt5(golden_entry - 0.5 * tp_d, mt5_digits)
        tp2 = round_mt5(golden_entry - tp_d, mt5_digits)
        tp3 = round_mt5(golden_entry - 1.5 * tp_d, mt5_digits)
    else:
        quote_side = "ASK" if mtf_align >= 0 else "BID"
        normal_entry = ask_price if quote_side == "ASK" else bid_price
        golden_entry = round_mt5(normal_entry - pull_d if quote_side == "ASK" else normal_entry + pull_d, mt5_digits)
        sl = tp1 = tp2 = tp3 = None

    sl_pts = int(round(abs(golden_entry - sl) / mt5_point)) if sl is not None else 0
    tp3_pts = int(round(abs(tp3 - golden_entry) / mt5_point)) if tp3 is not None else 0

    return {
        "signal": signal, "quote_side": quote_side, "confidence": confidence,
        "golden_entry": golden_entry, "normal_entry": normal_entry,
        "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "sl_pts": sl_pts, "tp3_pts": tp3_pts,
        "now_myt": now_myt, "start_epoch_ms": tracker[tracker_key]["start_epoch_ms"],
    }


@st.fragment(run_every=run_every_val)
def live_feed_section():
    hud_label("05", "Live Feed", f"MT5 {mt5_symbol} · {timeframe.upper()}")
    render_live_ticker(
        bid_price, low_price, high_price, usd_myr, is_cent, asset_cfg["accent"],
        mt5_symbol, mt5_digits, mt5_point, mt5_spread_pts,
        timeframe, bar_secs, is_light_ui,
    )


@st.fragment(run_every=run_every_val)
def signal_section():
    sig = compute_current_signal_state()
    hud_label("06", "Signal", f"MT5 {mt5_symbol} · {sig['quote_side']} FEED")

    st.markdown(
        f"""
        <div class="cp-sig">
            <div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.58rem; color:var(--cp-muted);">{mt5_symbol} · {sig['quote_side']} · {risk_profile.upper()}</div>
                <div style="font-family:'Orbitron',sans-serif; font-size:1.3rem; font-weight:900; color:var(--cp-yellow); line-height:1.1;">{sig['signal']}</div>
            </div>
            <div style="text-align:right; font-family:'JetBrains Mono',monospace;">
                <div style="font-size:0.74rem; font-weight:700; color:var(--cp-yellow);">{sig['confidence']:.1f}% · ENTRY {golden_score:.0f}/100</div>
                <div style="font-size:0.6rem; color:var(--cp-ink);">{strategy_name}</div>
                <div style="font-size:0.55rem; color:var(--cp-muted);">{sig['now_myt'].strftime('%I:%M:%S %p')} MYT</div>
            </div>
        </div>
        <div class="cp-golden">
            <span>★ GOLDEN ({sig['quote_side']}): {fmt_mt5_mobile(sig['golden_entry'], mt5_digits, c_yellow, 0.92)} · NORMAL: {fmt_mt5_mobile(sig['normal_entry'], mt5_digits, c_yellow, 0.92)}</span>
            <span style="color:var(--cp-yellow); font-weight:700;">SL {sig['sl_pts']} pts · TP3 {sig['tp3_pts']} pts</span>
        </div>
        <div class="cp-ai-strip">
            <span>BID {fmt_mt5(bid_price, mt5_digits)} / ASK {fmt_mt5(ask_price, mt5_digits)} · SPR {mt5_spread_pts} pts</span>
            <span>30M AI: next in {next_learn_mins}m · IND {best_entry_ind} · CV {cv_acc:.1f}%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_signal_timer_js(sig["start_epoch_ms"], c_yellow, is_light_ui)

    if sig["sl"] is not None:
        sl_side = "BID" if sig["signal"] == "BUY" else "ASK"
        st.markdown(
            f"""
            <div class="cp-levels">
                <div class="cp-lvl cp-lvl-exec"><div class="cp-lvl-k">GOLDEN</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['golden_entry'], mt5_digits, c_yellow, 0.95)}</div><div class="cp-lvl-s">MT5 {sig['quote_side']}</div></div>
                <div class="cp-lvl cp-lvl-exec"><div class="cp-lvl-k">NORMAL</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['normal_entry'], mt5_digits, c_yellow, 0.95)}</div><div class="cp-lvl-s">MKT {sig['quote_side']}</div></div>
                <div class="cp-lvl cp-lvl-sl"><div class="cp-lvl-k">SMART SL</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['sl'], mt5_digits, c_sl, 0.95)}</div><div class="cp-lvl-s">{sl_side} · {sig['sl_pts']}p</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP1</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['tp1'], mt5_digits, c_tp, 0.95)}</div><div class="cp-lvl-s">{sig['quote_side']} · 0.5R</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP2</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['tp2'], mt5_digits, c_tp, 0.95)}</div><div class="cp-lvl-s">{sig['quote_side']} · {risk_reward}R</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP3</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['tp3'], mt5_digits, c_tp, 0.95)}</div><div class="cp-lvl-s">{sig['quote_side']} · {sig['tp3_pts']}p</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"MT5 BID **{fmt_mt5(bid_price, mt5_digits)}** / ASK **{fmt_mt5(ask_price, mt5_digits)}** · Golden **{fmt_mt5(sig['golden_entry'], mt5_digits)}**")


live_feed_section()
signal_section()

# --- 07: Performance History ---
hud_label("07", "Performance History", f"{mt5_symbol} · {timeframe.upper()} · {risk_profile.upper()}")
win_cnt = int((orders_df["Status"] == "TP HIT").sum())
sl_cnt = int((orders_df["Status"] == "SL HIT").sum())
open_cnt = int(orders_df["Status"].isin(["OPEN", "TP1 HIT"]).sum())
loss_cnt = max(sl_cnt, int((orders_df["R_PnL"] < 0).sum()))
net_pips = float(orders_df["Pips"].sum()) if len(orders_df) else 0.0
closed_cnt = win_cnt + sl_cnt
win_pct = (win_cnt / closed_cnt * 100.0) if closed_cnt > 0 else 0.0

st.markdown(
    f"""
    <div class="cp-perf">
        <div class="cp-cell"><div class="cp-cell-k">WIN</div><div class="cp-cell-v" style="color:var(--cp-tp);">{win_cnt}</div></div>
        <div class="cp-cell"><div class="cp-cell-k">LOSS</div><div class="cp-cell-v" style="color:var(--cp-sl);">{loss_cnt}</div></div>
        <div class="cp-cell"><div class="cp-cell-k">PIPS</div><div class="cp-cell-v" style="color:{'var(--cp-tp)' if net_pips >= 0 else 'var(--cp-sl)'};">{net_pips:+.1f}</div></div>
        <div class="cp-cell"><div class="cp-cell-k">OPEN</div><div class="cp-cell-v" style="color:var(--cp-yellow);">{open_cnt}</div></div>
        <div class="cp-cell"><div class="cp-cell-k">SL</div><div class="cp-cell-v" style="color:var(--cp-sl);">{sl_cnt}</div></div>
        <div class="cp-cell"><div class="cp-cell-k">WIN %</div><div class="cp-cell-v" style="color:var(--cp-yellow);">{win_pct:.1f}%</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 08: Live TradingView & Market Conditions ---
hud_label("08", "Live TradingView", f"{asset_cfg['tv_symbol']} · {timeframe.upper()}")
render_tradingview(asset_cfg["tv_symbol"], tv_interval, tv_theme)

rsi_val = float(latest_row["RSI"])
macd_val = float(latest_row["MACD_Hist"])
bb_pct_val = float(latest_row["BB_PctB"]) * 100.0
bb_w_val = float(latest_row["BB_Width"])
bb_med_val = float(df["BB_Width"].tail(40).median())
squeeze_txt = "SQUEEZE" if bb_w_val < bb_med_val * 0.78 else "EXPANDED"
adx_val = float(latest_row["ADX"])
stoch_val = float(latest_row["Stoch_K"])

st.markdown(
    f"""
    <div class="cp-trend" style="border-left-color:var(--cp-yellow);">
        <b style="color:{trend_color};">{trend_label}</b> · {trend_note}
    </div>
    <div class="cp-conds">
        <div class="cp-cond"><div class="cp-cond-k">RSI (14)</div><div class="cp-cond-v">{rsi_val:.1f}</div><div class="cp-cond-s">{"Overbought" if rsi_val >= 70 else ("Oversold" if rsi_val <= 30 else "Neutral")}</div></div>
        <div class="cp-cond"><div class="cp-cond-k">MACD HIST</div><div class="cp-cond-v" style="color:{'var(--cp-tp)' if macd_val >= 0 else 'var(--cp-sl)'};">{macd_val:+.2f}</div><div class="cp-cond-s">{"Bullish" if macd_val >= 0 else "Bearish"}</div></div>
        <div class="cp-cond"><div class="cp-cond-k">ADX</div><div class="cp-cond-v">{adx_val:.1f}</div><div class="cp-cond-s">{"Trending" if adx_val >= 25 else "Range"}</div></div>
        <div class="cp-cond"><div class="cp-cond-k">BB %B</div><div class="cp-cond-v">{bb_pct_val:.0f}%</div><div class="cp-cond-s">{squeeze_txt}</div></div>
        <div class="cp-cond"><div class="cp-cond-k">STOCH %K</div><div class="cp-cond-v">{stoch_val:.0f}</div><div class="cp-cond-s">ATR {fmt_mt5(cur_atr, mt5_digits)}</div></div>
        <div class="cp-cond"><div class="cp-cond-k">HIT EDGE</div><div class="cp-cond-v" style="color:var(--cp-yellow);">{best_hit_rate:.1f}%</div><div class="cp-cond-s">{strategy_name}</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 09: Order History ---
hud_label("09", "Order History", "TP HIT / SL HIT")
closed_orders_df = orders_df[orders_df["Status"].isin(["TP HIT", "SL HIT"])].copy()

if closed_orders_df.empty:
    st.caption("No closed TP HIT or SL HIT orders in this lookback window.")
else:
    for _, o in closed_orders_df.iterrows():
        is_tp = o["Status"] == "TP HIT"
        col = c_tp if is_tp else c_sl
        side_col = c_tp if o["Side"] == "BUY" else c_sl
        st.markdown(
            f"""
            <div class="cp-order">
                <div>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; font-weight:700;">
                        <span style="color:{side_col};">{o['Side']}</span> // {o['Asset']} · {o['TF']} · {o['Risk']}
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:var(--cp-muted);">
                        E {fmt_mt5(o['Entry'], mt5_digits)} · SL {fmt_mt5(o['SL'], mt5_digits)} · TP1 {fmt_mt5(o['TP1'], mt5_digits)} · TP2 {fmt_mt5(o['TP2'], mt5_digits)} · TP3 {fmt_mt5(o['TP3'], mt5_digits)} · {o['Timestamp']}
                    </div>
                </div>
                <div style="text-align:right;">
                    <span class="cp-badge" style="color:{col};">{o['Status']}</span>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; font-weight:700; color:{col}; margin-top:2px;">{o['R_PnL']:+.2f}R · {o['Pips']:+.1f}p</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="cp-foot">Multi-Market Signal // MT5 MOBILE QUOTES — EDUCATIONAL ANALYSIS ONLY</div>',
    unsafe_allow_html=True,
)

if st.button("↻ REFRESH", key="floating_refresh_btn"):
    fetch_candles.clear()
    fetch_fx.clear()
    learn_30m_matrix.clear()
    build_all_tf_risk_orders.clear()
    st.rerun()
