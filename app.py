from datetime import datetime, timedelta, timezone
import json
import math
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v2.22-alpha"
MYT = timezone(timedelta(hours=8))
FIXED_RELEARN_WINDOW = 160
LEARNING_TTL = 1800
SUMMARY_TTL = 300
DAY_TTL = 86400
WEEK_TTL = 604800

MUAR_LAT = 2.0442
MUAR_LON = 102.5689

st.set_page_config(
    page_title=f"J.A.T // Ai Signal · {APP_VERSION}",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

ASSETS = {
    "GOLD": {
        "label": "Gold", "ticker": "GC=F", "tv_symbol": "OANDA:XAUUSD",
        "mt5_symbol": "XAUUSD", "ws_stream": "paxgusdt@bookTicker", "ws_label": "PAXG",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 33,
        "accent": "#fcee0a", "icon": "🥇", "session_mode": "futures_cme",
        "pip_size": 0.1, "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "tv_symbol": "BINANCE:BTCUSDT",
        "mt5_symbol": "BTCUSD", "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "accent": "#fcee0a", "icon": "₿", "session_mode": "crypto_24_7",
        "pip_size": 1.0, "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "tv_symbol": "TVC:USOIL",
        "mt5_symbol": "USOIL", "ws_stream": "", "ws_label": "REST",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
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
    return f"{float(val):.{digits}f}"


def fmt_mt5_mobile(val: float, digits: int = 2, color: str = "inherit", scale: float = 1.0) -> str:
    s = fmt_mt5(val, digits)
    return (
        f"<span style='color:{color};font-family:JetBrains Mono,monospace;"
        f"font-variant-numeric:tabular-nums;font-size:{scale:.2f}em;font-weight:700;'>{s}</span>"
    )


def _fmt_remaining(delta: timedelta) -> str:
    total_mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    return f"{days}d {hours}h" if days > 0 else f"{hours}h {mins}m"


def get_market_session_simple(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return "#00e5a0", "OPEN · 24/7", "LIVE"

    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return "#00e5a0", "OPEN · 06:00 AM", _fmt_remaining(close_today - now_myt)
        next_open = day_start + timedelta(days=2, hours=7)
        return "#ff2a6d", "CLOSED · MON 07:00 AM", _fmt_remaining(next_open - now_myt)
    if wd == 6:
        next_open = day_start + timedelta(days=1, hours=7)
        return "#ff2a6d", "CLOSED · MON 07:00 AM", _fmt_remaining(next_open - now_myt)
    if wd == 0 and now_myt < open_today:
        return "#ff2a6d", "CLOSED · 07:00 AM", _fmt_remaining(open_today - now_myt)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return "#fcee0a", "CLOSED · 07:00 AM", _fmt_remaining(open_today - now_myt)

    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return "#00e5a0", "OPEN · 06:00 AM", _fmt_remaining(next_close - now_myt)


def hud_label(code: str, title: str, meta: str = ""):
    meta_html = f"<span class='cp-meta'>{meta}</span>" if meta else ""
    st.markdown(
        f"<div class='cp-sec'><span class='cp-code'>{code}</span><span class='cp-title'>{title}</span>{meta_html}</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=900, show_spinner=False)
def fetch_muar_weather() -> tuple[str, str]:
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": MUAR_LAT,
                "longitude": MUAR_LON,
                "current": "temperature_2m,weather_code",
                "timezone": "Asia/Kuala_Lumpur",
            },
            timeout=4,
        )
        r.raise_for_status()
        cur = r.json().get("current", {})
        temp = cur.get("temperature_2m")
        code = int(cur.get("weather_code", 0))
        if code == 0:
            icon, cond = "☀", "CLEAR"
        elif code in (1, 2, 3):
            icon, cond = "⛅", "CLOUD"
        elif code in (45, 48):
            icon, cond = "🌫", "MIST"
        elif code in (51, 53, 55, 61, 63, 65, 80, 81, 82):
            icon, cond = "🌧", "RAIN"
        elif code in (95, 96, 99):
            icon, cond = "⛈", "STORM"
        else:
            icon, cond = "☁", "WX"
        temp_str = f"{float(temp):.0f}°C" if temp is not None else "—"
        return f"{icon} MUAR, JOHOR {temp_str}", cond
    except Exception:
        return "☁ MUAR, JOHOR —", "WX"


def render_top_wx_clock(wx_label: str, wx_cond: str, accent_color: str, is_light: bool):
    bg = "rgba(255,255,255,0.94)" if is_light else "rgba(12,17,29,0.94)"
    fg = "#0b1120" if is_light else "#e6edf7"
    muted = "#475569" if is_light else "#8b9bb4"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Orbitron:wght@700;800&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .wx {{
          display:flex; justify-content:space-between; align-items:center; gap:10px;
          background:{bg}; border-left:4px solid {accent_color};
          border-top:1px solid rgba(252,238,10,0.32); border-right:1px solid rgba(252,238,10,0.18); border-bottom:1px solid rgba(252,238,10,0.26);
          clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%);
          padding:8px 13px; color:{fg};
        }}
        .wx-l {{ display:flex; align-items:center; gap:8px; font-size:0.7rem; font-weight:700; letter-spacing:0.06em; }}
        .wx-tag {{ font-size:0.58rem; color:{muted}; border:1px solid rgba(252,238,10,0.25); padding:1px 6px; }}
        .wx-clk {{ font-family:'Orbitron',sans-serif; font-size:0.82rem; font-weight:800; color:{accent_color}; letter-spacing:0.05em; }}
      </style>
    </head><body>
      <div class="wx">
        <div class="wx-l"><span>{wx_label}</span><span class="wx-tag">{wx_cond}</span></div>
        <div id="myt_clk" class="wx-clk">12:00:00 AM</div>
      </div>
      <script>
        function tickClk() {{
          const now = new Date();
          const txt = now.toLocaleTimeString('en-US', {{
            timeZone: 'Asia/Kuala_Lumpur',
            hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true
          }});
          document.getElementById('myt_clk').textContent = txt;
        }}
        tickClk();
        setInterval(tickClk, 1000);
      </script>
    </body></html>
    """
    components.html(html, height=48)


def fetch_seed_bid(key: str, fallback_bid: float) -> tuple[float, str]:
    cfg = ASSETS[key]
    digits = cfg["mt5_digits"]
    cb = int(time.time() * 1000)
    try:
        sym = "PAXGUSDT" if key == "GOLD" else ("BTCUSDT" if key == "BITCOIN" else "")
        if sym:
            r = requests.get(
                "https://api.binance.com/api/v3/ticker/bookTicker",
                params={"symbol": sym, "t": cb},
                timeout=3,
            )
            r.raise_for_status()
            return round_mt5(float(r.json()["bidPrice"]), digits), cfg["ws_label"]
    except Exception:
        pass
    return fallback_bid, cfg["ws_label"] if cfg["ws_label"] else "LIVE"


def render_live_bid_feed(
    seed_bid: float,
    accent: str,
    mt5_symbol: str,
    ws_stream: str,
    digits: int,
    tf_str: str,
    bar_secs: int,
    source_tag: str,
    light_mode: bool,
):
    bg = (
        "linear-gradient(135deg, rgba(255,255,255,0.98), rgba(241,245,249,0.98))"
        if light_mode
        else "linear-gradient(135deg, rgba(13,18,30,0.98), rgba(6,9,16,0.99))"
    )
    fg = "#0b1120" if light_mode else "#e6edf7"
    muted = "#475569" if light_mode else "#8b9bb4"
    track = "rgba(15,23,42,0.14)" if light_mode else "rgba(252,238,10,0.16)"
    seed_str = fmt_mt5(seed_bid, digits)

    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{fg}; font-variant-numeric:tabular-nums; }}
        .box {{
          background:{bg}; border-left:4px solid {accent};
          border-top:1px solid rgba(252,238,10,0.26); border-right:1px solid rgba(252,238,10,0.14); border-bottom:1px solid rgba(252,238,10,0.14);
          clip-path:polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 12px 100%, 0 calc(100% - 12px));
          padding:12px 15px;
        }}
        .row {{ display:flex; justify-content:space-between; align-items:baseline; gap:12px; }}
        .lbl {{ font-size:0.58rem; color:{muted}; letter-spacing:0.12em; font-weight:700; }}
        .bid {{ font-size:1.88rem; font-weight:700; line-height:1.1; color:{fg}; transition:color 0.12s ease; }}
        .delta {{ font-size:0.8rem; font-weight:700; }}
        .cd {{ font-size:0.72rem; font-weight:700; color:#04100d; background:#00e5a0; padding:2px 8px; }}
        .bar {{ margin-top:10px; display:flex; align-items:center; gap:10px; font-size:0.62rem; color:{muted}; }}
        .track {{ flex:1; height:4px; background:{track}; overflow:hidden; }}
        .fill {{ height:100%; width:0%; background:#00e5a0; transition:width 0.35s linear; }}
      </style>
    </head><body>
      <div class="box">
        <div class="row">
          <div>
            <div class="lbl">{mt5_symbol} · {source_tag}</div>
            <div style="display:flex; align-items:baseline; gap:10px; margin-top:2px;">
              <span id="bid_val" class="bid">{seed_str}</span>
              <span id="bid_delta" class="delta" style="color:{muted};">•</span>
            </div>
          </div>
          <span id="cd_txt" class="cd">00:00</span>
        </div>
        <div class="bar">
          <span>{tf_str.upper()}</span>
          <div class="track"><div id="bar" class="fill"></div></div>
        </div>
      </div>
      <script>
        const digits = {digits};
        const barSec = {bar_secs};
        const wsStream = "{ws_stream}";
        let lastBid = parseFloat("{seed_str}");
        const bidEl = document.getElementById("bid_val");
        const deltaEl = document.getElementById("bid_delta");

        function applyBid(nextBid) {{
          if (!Number.isFinite(nextBid)) return;
          const diff = nextBid - lastBid;
          bidEl.textContent = nextBid.toFixed(digits);
          if (diff > 0) {{
            bidEl.style.color = "#00e5a0";
            deltaEl.style.color = "#00e5a0";
            deltaEl.textContent = "▲ +" + Math.abs(diff).toFixed(digits);
          }} else if (diff < 0) {{
            bidEl.style.color = "#ff2a6d";
            deltaEl.style.color = "#ff2a6d";
            deltaEl.textContent = "▼ -" + Math.abs(diff).toFixed(digits);
          }}
          lastBid = nextBid;
        }}

        function tickBar() {{
          const now = Math.floor(Date.now() / 1000);
          const el = now % barSec;
          const rem = barSec - el;
          document.getElementById("bar").style.width = Math.min(100, (el / barSec) * 100).toFixed(1) + "%";
          const h = Math.floor(rem / 3600), m = Math.floor((rem % 3600) / 60), s = rem % 60;
          document.getElementById("cd_txt").textContent = h > 0
            ? String(h).padStart(2,'0') + ":" + String(m).padStart(2,'0') + ":" + String(s).padStart(2,'0')
            : String(m).padStart(2,'0') + ":" + String(s).padStart(2,'0');
        }}
        tickBar();
        setInterval(tickBar, 1000);

        if (wsStream) {{
          let ws;
          function connectWS() {{
            ws = new WebSocket("wss://stream.binance.com:9443/ws/" + wsStream);
            ws.onmessage = (ev) => {{
              try {{
                const msg = JSON.parse(ev.data);
                if (msg && msg.b !== undefined) applyBid(parseFloat(msg.b));
              }} catch (e) {{}}
            }};
            ws.onclose = () => setTimeout(connectWS, 1500);
            ws.onerror = () => {{ try {{ ws.close(); }} catch (e) {{}} }};
          }}
          connectWS();
        }}
      </script>
    </body></html>
    """
    components.html(html, height=110)


def render_signal_card_and_timer(
    symbol: str,
    spread_pts: int,
    signal: str,
    confidence: float,
    strategy: str,
    start_epoch_ms: int,
    label_color: str,
    is_light: bool,
):
    muted = "#475569" if is_light else "#8b9bb4"
    fg = "#0b1120" if is_light else "#e6edf7"
    bg = "rgba(255,255,255,0.95)" if is_light else "rgba(12,17,29,0.94)"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Orbitron:wght@700;900&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .sig {{
          display:flex; justify-content:space-between; align-items:center; gap:10px;
          background:{bg}; border-left:4px solid {label_color};
          border-top:1px solid {label_color}; border-right:1px solid rgba(252,238,10,0.24); border-bottom:1px solid rgba(252,238,10,0.24);
          padding:10px 12px;
          clip-path: polygon(0 0, 100% 0, 100% calc(100% - 10px), calc(100% - 10px) 100%, 0 100%);
        }}
        .sym {{ font-size:0.56rem; color:{muted}; }}
        .dir {{ font-family:'Orbitron',sans-serif; font-size:1.35rem; font-weight:900; color:{label_color}; line-height:1.1; }}
        .r {{ text-align:right; }}
        .conf {{ font-size:0.76rem; font-weight:700; color:{label_color}; }}
        .strat {{ font-size:0.58rem; color:{fg}; }}
        .clk {{ font-size:0.55rem; color:{muted}; }}
        .strip {{
          display:flex; justify-content:space-between; align-items:center;
          background:{bg}; border-left:2px solid {label_color};
          border-top:1px solid rgba(252,238,10,0.2); border-right:1px solid rgba(252,238,10,0.14); border-bottom:1px solid rgba(252,238,10,0.14);
          padding:4px 10px; margin-top:4px; font-size:0.6rem; color:{muted};
        }}
        .val {{ color:{label_color}; font-weight:700; letter-spacing:0.06em; }}
      </style>
    </head><body>
      <div class="sig">
        <div>
          <div class="sym">{symbol}</div>
          <div class="dir">{signal}</div>
        </div>
        <div class="r">
          <div class="conf">{confidence:.1f}%</div>
          <div class="strat">{strategy}</div>
          <div id="sig_clk" class="clk">12:00:00 AM</div>
        </div>
      </div>
      <div class="strip">
        <span>SIGNAL UPTIME</span>
        <span id="sig_t" class="val">00:00:00</span>
      </div>
      <script>
        const startMs={start_epoch_ms};
        function up(){{
          const now = new Date();
          document.getElementById('sig_clk').textContent = now.toLocaleTimeString('en-US', {{
            timeZone: 'Asia/Kuala_Lumpur',
            hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true
          }});
          const sec=Math.max(0,Math.floor((Date.now()-startMs)/1000));
          const h=Math.floor(sec/3600),m=Math.floor((sec%3600)/60),s=sec%60;
          const p=(n)=>String(n).padStart(2,'0');
          document.getElementById('sig_t').textContent=`${{p(h)}}:${{p(m)}}:${{p(s)}}`;
        }}
        up(); setInterval(up,1000);
      </script>
    </body></html>
    """
    components.html(html, height=104)


def render_countdown_meta_js(target_epoch_s: int, prefix: str, is_light: bool):
    muted = "#475569" if is_light else "#8b9bb4"
    uid = f"cd_{target_epoch_s}_{prefix.replace(' ', '_')}"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; text-align:right; }}
        .t {{ font-size:0.58rem; color:{muted}; letter-spacing:0.06em; }}
      </style>
    </head><body>
      <div id="{uid}" class="t">{prefix} 00:00</div>
      <script>
        const target = {target_epoch_s};
        const el = document.getElementById("{uid}");
        function tick() {{
          const rem = Math.max(0, target - Math.floor(Date.now() / 1000));
          const m = Math.floor(rem / 60), s = rem % 60;
          el.textContent = "{prefix} " + String(m).padStart(2,'0') + ":" + String(s).padStart(2,'0');
        }}
        tick(); setInterval(tick, 1000);
      </script>
    </body></html>
    """
    components.html(html, height=20)


# --- Sidebar ---
st.sidebar.header("Config")
theme_mode = st.sidebar.selectbox("Theme", ["Auto", "Dark", "Light"], index=1)
news_weight = st.sidebar.slider("News (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "Bias",
    [-0.35, 0.0, 0.35],
    index=1,
    format_func=lambda v: "-0.35" if v < 0 else ("+0.35" if v > 0 else "0.00"),
)
auto_refresh = st.sidebar.selectbox("Sync", ["Off", "30s", "1m", "5m"], index=1)
run_every_val = None if auto_refresh == "Off" else auto_refresh

is_light_ui = theme_mode == "Light"

light_css = """
        .stApp {
            --cp-bg: linear-gradient(180deg, #f3f6fb 0%, #e7edf6 100%);
            --cp-panel: rgba(255, 255, 255, 0.95);
            --cp-ink: #0b1120; --cp-muted: #475569;
            --cp-line: rgba(180, 83, 9, 0.28);
            --cp-yellow: #b45309; --cp-tp: #059669; --cp-sl: #e11d48;
        }
"""
auto_light_css = """
        @media (prefers-color-scheme: light) {
            .stApp {
                --cp-bg: linear-gradient(180deg, #f3f6fb 0%, #e7edf6 100%);
                --cp-panel: rgba(255, 255, 255, 0.95);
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
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp {{
            --cp-bg: radial-gradient(circle at 8% 0%, rgba(252, 238, 10, 0.09) 0%, transparent 40%),
                     radial-gradient(circle at 92% 4%, rgba(252, 238, 10, 0.06) 0%, transparent 35%),
                     linear-gradient(180deg, #070a12 0%, #04060b 100%);
            --cp-panel: rgba(12, 17, 29, 0.94);
            --cp-ink: #e6edf7; --cp-muted: #8b9bb4;
            --cp-line: rgba(252, 238, 10, 0.24);
            --cp-yellow: #fcee0a; --cp-tp: #00e5a0; --cp-sl: #ff2a6d;
            background: var(--cp-bg); color: var(--cp-ink);
            font-family: 'Inter', sans-serif; font-variant-numeric: tabular-nums;
        }}
        {mode_css}
        .block-container {{ max-width: 720px; padding: 0.45rem 0.7rem 4.2rem 0.7rem; }}
        .cp-hdr {{
            position:relative; display:flex; justify-content:space-between; align-items:center;
            background: linear-gradient(90deg, rgba(252,238,10,0.12) 0%, var(--cp-panel) 38%, var(--cp-panel) 100%);
            border-left:4px solid var(--cp-yellow);
            border-top:1px solid rgba(252,238,10,0.38);
            border-bottom:2px solid var(--cp-yellow);
            padding:10px 13px; margin-top:14px;
            box-shadow: 0 0 18px rgba(252,238,10,0.08);
            clip-path: polygon(0 0, calc(100% - 18px) 0, 100% 18px, 100% 100%, 10px 100%, 0 calc(100% - 10px));
        }}
        .cp-hdr-r {{ display:flex; align-items:center; gap:6px; }}
        .cp-ver-pill {{ font-family:'JetBrains Mono',monospace; font-size:0.58rem; font-weight:700; color:var(--cp-ink); background:rgba(255,255,255,0.05); border:1px solid var(--cp-line); padding:2px 6px; }}
        .cp-brand {{ font-family:'Orbitron',sans-serif; font-size:0.92rem; font-weight:900; letter-spacing:0.06em; text-shadow:0 0 12px rgba(252,238,10,0.22); }}
        .cp-live {{ font-family:'JetBrains Mono',monospace; font-size:0.58rem; font-weight:700; color:#070a12; background:var(--cp-yellow); padding:2px 7px; letter-spacing:0.08em; }}
        .cp-sess {{
            display:flex; justify-content:space-between; align-items:center;
            background:var(--cp-panel); border-left:4px solid var(--cp-yellow);
            border-top:1px solid var(--cp-line); border-right:1px solid var(--cp-line); border-bottom:1px solid var(--cp-line);
            padding:11px 14px; margin:4px 0 8px 0;
            font-family:'Orbitron',sans-serif; font-size:0.86rem; font-weight:800; letter-spacing:0.06em;
        }}
        .cp-sec {{ display:flex; align-items:baseline; gap:7px; margin:11px 0 4px 0; }}
        .cp-code {{ font-family:'JetBrains Mono',monospace; font-size:0.58rem; font-weight:700; color:var(--cp-yellow); }}
        .cp-title {{ font-family:'Orbitron',sans-serif; font-size:0.63rem; font-weight:800; letter-spacing:0.1em; text-transform:uppercase; }}
        .cp-meta {{ margin-left:auto; font-family:'JetBrains Mono',monospace; font-size:0.56rem; color:var(--cp-muted); }}
        .cp-levels {{ display:grid; grid-template-columns:repeat(6,1fr); gap:5px; margin:2px 0 6px 0; }}
        @media (max-width:640px) {{ .cp-levels {{ grid-template-columns:repeat(3,1fr); }} }}
        .cp-lvl {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:7px 4px; text-align:center; }}
        .cp-lvl-exec {{ border-color:var(--cp-yellow); }}
        .cp-lvl-tp {{ border-color:rgba(0,229,160,0.35); }}
        .cp-lvl-sl {{ border-color:rgba(255,42,109,0.35); }}
        .cp-lvl-k {{ font-family:'JetBrains Mono',monospace; font-size:0.52rem; color:var(--cp-muted); letter-spacing:0.08em; }}
        .cp-lvl-v {{ font-family:'JetBrains Mono',monospace; font-size:0.86rem; font-weight:700; margin-top:2px; }}
        .cp-wk-grid {{ display:grid; grid-template-columns:repeat(7,1fr); gap:4px; margin:4px 0 6px 0; }}
        @media (max-width:600px) {{ .cp-wk-grid {{ grid-template-columns:repeat(4,1fr); }} }}
        .cp-wk-box {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:6px 3px; text-align:center; font-family:'JetBrains Mono',monospace; }}
        .cp-wk-today {{ border-color:var(--cp-yellow); background:rgba(252,238,10,0.08); }}
        .cp-wk-d {{ font-size:0.52rem; color:var(--cp-muted); }}
        .cp-wk-v {{ font-size:0.76rem; font-weight:700; margin-top:1px; }}
        .cp-wk-sub {{ font-size:0.49rem; color:var(--cp-muted); }}
        .cp-today-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:4px; margin:4px 0 6px 0; }}
        .cp-today-box {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:7px 6px; text-align:center; font-family:'JetBrains Mono',monospace; }}
        .cp-today-k {{ font-size:0.52rem; color:var(--cp-muted); letter-spacing:0.06em; }}
        .cp-today-v {{ font-size:0.9rem; font-weight:700; margin-top:1px; }}
        .cp-summary {{
            background:var(--cp-panel); border-left:3px solid var(--cp-yellow);
            border-top:1px solid var(--cp-line); border-right:1px solid var(--cp-line); border-bottom:1px solid var(--cp-line);
            padding:9px 11px; margin:4px 0 6px 0; font-family:'Inter',sans-serif; font-size:0.72rem; line-height:1.45;
        }}
        .cp-summary-meta {{ font-family:'JetBrains Mono',monospace; font-size:0.56rem; color:var(--cp-yellow); margin-bottom:4px; letter-spacing:0.06em; }}
        .cp-summary-24h {{ margin-top:5px; padding-top:5px; border-top:1px solid var(--cp-line); font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:var(--cp-muted); }}
        .cp-summary-rec {{ margin-top:5px; padding-top:5px; border-top:1px solid var(--cp-line); font-family:'JetBrains Mono',monospace; font-size:0.61rem; color:var(--cp-ink); }}
        .cp-order-c {{ display:flex; justify-content:space-between; align-items:center; gap:6px; background:var(--cp-panel); border:1px solid var(--cp-line); padding:4px 7px; margin-bottom:3px; font-family:'JetBrains Mono',monospace; }}
        .cp-badge {{ font-size:0.52rem; font-weight:700; padding:1px 4px; border:1px solid currentColor; }}
        .cp-train-c {{ display:grid; grid-template-columns:repeat(2,1fr); gap:5px; margin:4px 0 8px 0; font-family:'JetBrains Mono',monospace; }}
        @media (max-width:560px) {{ .cp-train-c {{ grid-template-columns:1fr; }} }}
        .cp-train-box {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:7px 9px; }}
        .cp-train-k {{ font-size:0.52rem; color:var(--cp-muted); text-transform:uppercase; letter-spacing:0.05em; }}
        .cp-train-v {{ font-size:0.72rem; font-weight:700; color:var(--cp-ink); margin-top:2px; }}
        div[data-testid="stSegmentedControl"] button {{ border-radius:0 !important; font-family:'JetBrains Mono',monospace !important; font-size:0.66rem !important; border-color: var(--cp-line) !important; padding: 0.24rem 0.45rem !important; }}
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
            font-size:0.66rem !important; font-weight:900 !important; letter-spacing:0.08em !important;
            clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=25, show_spinner=False)
def fetch_candles(key: str, tf: str) -> tuple[pd.DataFrame, str]:
    cfg = ASSETS[key]
    interval, rng, _, _ = TF_CFG[tf]
    rows = []
    source_tag = cfg["ws_label"] or "LIVE"
    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "1d": "1d"}[tf]
            r = requests.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 260}, timeout=6)
            r.raise_for_status()
            rows = [{"Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]), "Close": float(x[4]), "Vol": float(x[5])} for x in r.json()]
            source_tag = "BINANCE"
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
            source_tag = "YAHOO"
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
        source_tag = cfg["ws_label"] or "LIVE"
    df_out = pd.DataFrame(rows[-260:])
    digits = cfg["mt5_digits"]
    for col in ("Open", "High", "Low", "Close"):
        df_out[col] = df_out[col].astype(float).round(digits)
    return df_out, source_tag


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
            c_scan, _ = fetch_candles(k, tf_scan)
            d_scan = compute_indicators(c_scan)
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

    c_active, _ = fetch_candles(active_key, tf)
    df = compute_indicators(c_active)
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


@st.cache_data(ttl=SUMMARY_TTL, show_spinner=False)
def build_ai_market_summary(asset_key: str, tf: str, risk_key: str, strategy_name: str, news_bias_val: float, epoch_5m: int) -> dict:
    c_now, _ = fetch_candles(asset_key, tf)
    d = compute_indicators(c_now)
    last = d.iloc[-1]
    prev_swing = float(d["Close"].iloc[-60]) if len(d) > 60 else float(d["Close"].iloc[0])
    cur_px = float(last["Close"])
    past_chg_pct = ((cur_px - prev_swing) / prev_swing * 100.0) if prev_swing else 0.0
    atr_pct = (float(last["ATR"]) / cur_px * 100.0) if cur_px else 0.0

    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])
    if cur_px > e9 > e21 and e21 >= e50 * 0.998:
        trend_state = "UPTREND"
        today_thought = f"Today: Price holds above stacked EMAs ({past_chg_pct:+.2f}%), keeping buyers in control."
        next_24h = f"Next 24H: Expect dip-buying continuation (~±{max(0.4, atr_pct*6):.2f}% range); watch EMA pullbacks."
        rec = f"Favor BUY entries via {strategy_name}; lock partial profit at TP1."
    elif cur_px < e9 < e21 and e21 <= e50 * 1.002:
        trend_state = "DOWNTREND"
        today_thought = f"Today: Price stays capped below falling EMAs ({past_chg_pct:+.2f}%), favoring sellers."
        next_24h = f"Next 24H: Expect rally rejections (~±{max(0.4, atr_pct*6):.2f}% range); avoid early longs."
        rec = f"Favor SELL entries via {strategy_name}; trail stops as momentum extends."
    else:
        trend_state = "RANGE / CHOP"
        today_thought = f"Today: EMAs are compressed ({past_chg_pct:+.2f}%), signaling two-way rotation."
        next_24h = f"Next 24H: Watch for volatility expansion or false breakouts around session highs/lows."
        rec = "Wait for Golden Entry confirmation or cut risk until breakout."

    return {
        "trend_state": trend_state,
        "today_thought": today_thought,
        "next_24h": next_24h,
        "rec": rec,
    }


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

        bars_ago = len(df) - 1 - idx
        entry_ts = now_myt - timedelta(seconds=tf_sec * bars_ago)
        weekday_lbl = entry_ts.strftime("%a").upper()
        tp1_hit_ts = None
        hit_ts = entry_ts.strftime("%d %b %I:%M %p")
        status = "OPEN"
        exit_p = last_bid if side == "BUY" else last_ask
        r_pnl = None

        for j in range(idx + 1, len(df)):
            bar_hi_bid = float(df["High"].iloc[j])
            bar_lo_bid = float(df["Low"].iloc[j])
            bar_hi_ask = bar_hi_bid + spread_px
            bar_lo_ask = bar_lo_bid + spread_px
            bar_ts = now_myt - timedelta(seconds=tf_sec * (len(df) - 1 - j))
            ts_str = bar_ts.strftime("%d %b %I:%M %p")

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
            "Weekday": weekday_lbl, "Age_Sec": int(bars_ago * tf_sec), "Timestamp": hit_ts,
            "Asset": cfg["mt5_symbol"], "TF": tf, "Risk": risk_key, "Side": side,
            "Entry": entry, "SL": sl, "TP1": tp1, "TP2": tp2, "TP3": tp3,
            "Status": status, "R_PnL": round(float(r_pnl), 2), "Pips": round(move / pip, 1),
        })
    return orders[::-1]


@st.cache_data(ttl=60, show_spinner=False)
def build_all_tf_risk_orders(asset_key: str, close_sig: tuple):
    rows = []
    for tf_k in TIMEFRAMES:
        c_tf, _ = fetch_candles(asset_key, tf_k)
        d_tf = compute_indicators(c_tf)
        for r_k in RISK_PRESETS:
            rows.extend(build_orders_for_tf_risk(d_tf, asset_key, tf_k, r_k))
    return pd.DataFrame(rows)


def render_slim_chart(df: pd.DataFrame, digits: int, tf_sec: int, is_light: bool):
    tail = df.tail(90).reset_index(drop=True)
    now_s = int(time.time())
    candles, ema9, ema21 = [], [], []
    for i, row in tail.iterrows():
        t_val = now_s - (len(tail) - 1 - i) * tf_sec
        candles.append({
            "time": t_val,
            "open": round(float(row["Open"]), digits),
            "high": round(float(row["High"]), digits),
            "low": round(float(row["Low"]), digits),
            "close": round(float(row["Close"]), digits),
        })
        ema9.append({"time": t_val, "value": round(float(row["EMA_9"]), digits)})
        ema21.append({"time": t_val, "value": round(float(row["EMA_21"]), digits)})

    bg = "#f8fafc" if is_light else "#090d16"
    fg = "#334155" if is_light else "#8b9bb4"
    grid = "rgba(15,23,42,0.06)" if is_light else "rgba(252,238,10,0.07)"
    up_col = "#059669" if is_light else "#00e5a0"
    dn_col = "#e11d48" if is_light else "#ff2a6d"
    ema_col = "#b45309" if is_light else "#fcee0a"

    html = f"""
    <!DOCTYPE html><html><head>
      <script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body {{ margin:0; background:transparent; }}
        #lw_wrap {{ height:236px; width:100%; border:1px solid rgba(252,238,10,0.24); background:{bg}; }}
      </style>
    </head><body>
      <div id="lw_wrap"></div>
      <script>
        const el = document.getElementById('lw_wrap');
        const chart = LightweightCharts.createChart(el, {{
          width: el.clientWidth,
          height: 236,
          layout: {{ background: {{ type: 'solid', color: '{bg}' }}, textColor: '{fg}', fontSize: 10 }},
          grid: {{ vertLines: {{ color: '{grid}' }}, horzLines: {{ color: '{grid}' }} }},
          rightPriceScale: {{ borderVisible: false }},
          timeScale: {{ borderVisible: false, timeVisible: true, secondsVisible: false }},
          crosshair: {{ mode: 0 }},
        }});
        const cs = chart.addCandlestickSeries({{
          upColor: '{up_col}', downColor: '{dn_col}',
          borderUpColor: '{up_col}', borderDownColor: '{dn_col}',
          wickUpColor: '{up_col}', wickDownColor: '{dn_col}',
        }});
        cs.setData({json.dumps(candles)});
        const e9 = chart.addLineSeries({{ color: '{ema_col}', lineWidth: 1.5, priceLineVisible: false }});
        e9.setData({json.dumps(ema9)});
        const e21 = chart.addLineSeries({{ color: '#38bdf8', lineWidth: 1.2, priceLineVisible: false }});
        e21.setData({json.dumps(ema21)});
        chart.timeScale().fitContent();
        window.addEventListener('resize', () => chart.applyOptions({{ width: el.clientWidth }}));
      </script>
    </body></html>
    """
    components.html(html, height=244)


# --- Top Weather (Muar, Johor) + 12h Clock Box ---
now_myt = datetime.now(MYT)
wx_lbl, wx_cond = fetch_muar_weather()
render_top_wx_clock(wx_lbl, wx_cond, c_yellow, is_light_ui)

# --- Market Status ---
active_market_for_bar = st.session_state.get("market_selector", "GOLD") or "GOLD"
s_col_top, s_time_top, s_rem_top = get_market_session_simple(ASSETS[active_market_for_bar]["session_mode"], now_myt)
st.markdown(
    f"""
    <div class="cp-sess" style="border-left-color:{s_col_top};">
        <span style="color:{s_col_top};">■ {s_time_top}</span>
        <span style="color:var(--cp-ink);">{s_rem_top}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Selectors ---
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
    "Risk Level", ["Low", "Mid", "High", "Scalper"], default="Mid", key="risk_selector",
    format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else ('🔴' if x == 'High' else '⚡'))} {x}",
    width="stretch", label_visibility="collapsed",
) or "Mid"

hud_label("04", "Account Type")
account_mode = st.segmented_control(
    "Account Type", ["USD $", "USC ¢"], default="USD $", key="acc_mode_selector",
    width="stretch", label_visibility="collapsed",
) or "USD $"

asset_cfg = ASSETS[asset_key]
mt5_symbol = asset_cfg["mt5_symbol"]
mt5_digits = asset_cfg["mt5_digits"]
mt5_point = asset_cfg["mt5_point"]
mt5_spread_pts = asset_cfg["mt5_spread_pts"]
mt5_spread_px = mt5_spread_pts * mt5_point
p = RISK_PRESETS[risk_profile]
_, atr_sl_mult, risk_reward, conf_threshold, _, pullback_mult = (
    p["risk_pct"], p["atr_mult"], p["rr"], p["conf"], p["horizon"], p["pullback"]
)
_, _, _, bar_secs = TF_CFG[timeframe]

# --- Data & AI ---
now_epoch = int(time.time())
epoch_30m = now_epoch // LEARNING_TTL
epoch_5m = now_epoch // SUMMARY_TTL
epoch_24h = now_epoch // DAY_TTL
next_learn_epoch = (epoch_30m + 1) * LEARNING_TTL
next_sum_epoch = (epoch_5m + 1) * SUMMARY_TTL
reset_24h_hrs = max(0, int(((epoch_24h + 1) * DAY_TTL - now_epoch) // 3600))

raw_df, _ = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)
close_tail = tuple(np.round(df["Close"].tail(12).values, mt5_digits))

best_by_combo, ml_up_prob, cv_acc, golden_score, top_indicators, mtf_align, _ = (
    learn_30m_matrix(asset_key, timeframe, risk_profile, news_bias, epoch_30m)
)
strategy_name, best_hit_rate, best_entry_ind = best_by_combo.get(
    (asset_key, timeframe, risk_profile, account_mode), (STRATEGY_NAMES[0], 50.0, "EMA_Spread")
)
strat_bias = int(_strategy_bias_series(df, strategy_name)[-1])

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
candle_bid = round_mt5(float(latest_row["Close"]), mt5_digits)
bid_price, tick_source = fetch_seed_bid(asset_key, candle_bid)
ask_price = round_mt5(bid_price + mt5_spread_px, mt5_digits)
cur_atr = float(latest_row["ATR"])
swing_hi = float(latest_row["Swing_High"])
swing_lo = float(latest_row["Swing_Low"])
adx_now = float(latest_row["ADX"])

if "signal_tracker" not in st.session_state:
    st.session_state["signal_tracker"] = {}
if "running_signal_log" not in st.session_state:
    st.session_state["running_signal_log"] = []


def compute_current_signal_state():
    cur_myt = datetime.now(MYT)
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

    return {
        "signal": signal, "quote_side": quote_side, "confidence": confidence,
        "golden_entry": golden_entry, "normal_entry": normal_entry,
        "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "now_myt": cur_myt, "start_epoch_ms": tracker[tracker_key]["start_epoch_ms"],
    }


# --- 05: Live Feed ---
hud_label("05", "Live Feed")
render_live_bid_feed(
    bid_price, asset_cfg["accent"], mt5_symbol, asset_cfg["ws_stream"],
    mt5_digits, timeframe, bar_secs, tick_source, is_light_ui,
)


@st.fragment(run_every=run_every_val)
def signal_section():
    sig = compute_current_signal_state()
    hud_label("06", "Signal Indicator", f"{timeframe.upper()} · {risk_profile.upper()}")

    render_signal_card_and_timer(
        mt5_symbol, mt5_spread_pts, sig["signal"], sig["confidence"],
        strategy_name, sig["start_epoch_ms"], c_yellow, is_light_ui,
    )
    if sig["sl"] is not None:
        st.markdown(
            f"""
            <div class="cp-levels">
                <div class="cp-lvl cp-lvl-exec"><div class="cp-lvl-k">GOLDEN</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['golden_entry'], mt5_digits, c_yellow, 0.96)}</div></div>
                <div class="cp-lvl cp-lvl-exec"><div class="cp-lvl-k">ENTRY</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['normal_entry'], mt5_digits, c_yellow, 0.96)}</div></div>
                <div class="cp-lvl cp-lvl-sl"><div class="cp-lvl-k">SL</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['sl'], mt5_digits, c_sl, 0.96)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP1</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['tp1'], mt5_digits, c_tp, 0.96)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP2</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['tp2'], mt5_digits, c_tp, 0.96)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP3</div><div class="cp-lvl-v">{fmt_mt5_mobile(sig['tp3'], mt5_digits, c_tp, 0.96)}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


signal_section()

# Record current running signal snapshot for Performance tracking
cur_sig_snap = compute_current_signal_state()
if cur_sig_snap["signal"] in ("BUY", "SELL") and cur_sig_snap["sl"] is not None:
    sig_id = f"{mt5_symbol}_{timeframe}_{risk_profile}_{cur_sig_snap['signal']}_{cur_sig_snap['start_epoch_ms']}"
    log = st.session_state["running_signal_log"]
    if not any(x["id"] == sig_id for x in log):
        r_est = 0.0
        status_est = "OPEN"
        if cur_sig_snap["signal"] == "BUY":
            if bid_price <= cur_sig_snap["sl"]:
                r_est, status_est = -1.0, "SL HIT"
            elif bid_price >= cur_sig_snap["tp3"]:
                r_est, status_est = risk_reward * 1.5, "TP HIT"
            elif bid_price >= cur_sig_snap["tp1"]:
                r_est, status_est = risk_reward * 0.5, "TP1 HIT"
        else:
            if ask_price >= cur_sig_snap["sl"]:
                r_est, status_est = -1.0, "SL HIT"
            elif ask_price <= cur_sig_snap["tp3"]:
                r_est, status_est = risk_reward * 1.5, "TP HIT"
            elif ask_price <= cur_sig_snap["tp1"]:
                r_est, status_est = risk_reward * 0.5, "TP1 HIT"
        log.append({
            "id": sig_id,
            "Weekday": now_myt.strftime("%a").upper(),
            "Asset": mt5_symbol,
            "TF": timeframe,
            "Risk": risk_profile,
            "Status": status_est,
            "R_PnL": r_est,
        })
        st.session_state["running_signal_log"] = log[-200:]

run_df = pd.DataFrame(st.session_state["running_signal_log"])
if not run_df.empty:
    perf_df = run_df[(run_df["Asset"] == mt5_symbol) & (run_df["TF"] == timeframe) & (run_df["Risk"] == risk_profile)].copy()
    if perf_df.empty:
        perf_df = orders_df.copy()
else:
    perf_df = orders_df.copy()

# --- 07: Performance ---
hud_label("07", "Performance", f"24H RESET {reset_24h_hrs}H")
perf_view = st.segmented_control(
    "Performance View", ["Today", "Weekly"], default="Today", key="perf_view_selector",
    width="stretch", label_visibility="collapsed",
) or "Today"
today_lbl = now_myt.strftime("%a").upper()

if perf_view == "Today":
    sub_t = perf_df[perf_df["Weekday"] == today_lbl] if not perf_df.empty else pd.DataFrame()
    tp_t = int((sub_t["Status"].isin(["TP HIT", "TP1 HIT"])).sum()) if len(sub_t) else 0
    sl_t = int((sub_t["Status"] == "SL HIT").sum()) if len(sub_t) else 0
    r_t = float(sub_t["R_PnL"].sum()) if len(sub_t) else 0.0
    wr_t = (tp_t / (tp_t + sl_t) * 100.0) if (tp_t + sl_t) > 0 else 0.0
    r_col = c_tp if r_t > 0 else (c_sl if r_t < 0 else "var(--cp-muted)")
    st.markdown(
        f"""
        <div class="cp-today-grid">
            <div class="cp-today-box"><div class="cp-today-k">WIN RATE</div><div class="cp-today-v" style="color:var(--cp-yellow);">{wr_t:.1f}%</div></div>
            <div class="cp-today-box"><div class="cp-today-k">NET R</div><div class="cp-today-v" style="color:{r_col};">{r_t:+.2f}R</div></div>
            <div class="cp-today-box"><div class="cp-today-k">TP HIT</div><div class="cp-today-v" style="color:{c_tp};">{tp_t}</div></div>
            <div class="cp-today-box"><div class="cp-today-k">SL HIT</div><div class="cp-today-v" style="color:{c_sl};">{sl_t}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    wk_days = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
    wk_cards = []
    for d in wk_days:
        sub = perf_df[perf_df["Weekday"] == d] if not perf_df.empty else pd.DataFrame()
        tp_d = int((sub["Status"].isin(["TP HIT", "TP1 HIT"])).sum()) if len(sub) else 0
        sl_d = int((sub["Status"] == "SL HIT").sum()) if len(sub) else 0
        r_d = float(sub["R_PnL"].sum()) if len(sub) else 0.0
        wr_d = (tp_d / (tp_d + sl_d) * 100.0) if (tp_d + sl_d) > 0 else 0.0
        col = c_tp if r_d > 0 else (c_sl if r_d < 0 else "var(--cp-muted)")
        today_cls = " cp-wk-today" if d == today_lbl else ""
        wk_cards.append(
            f"<div class='cp-wk-box{today_cls}'>"
            f"<div class='cp-wk-d'>{d} · {wr_d:.0f}%</div>"
            f"<div class='cp-wk-v' style='color:{col};'>{r_d:+.2f}R</div>"
            f"<div class='cp-wk-sub'>{tp_d}TP / {sl_d}SL</div>"
            f"</div>"
        )
    st.markdown(f"<div class='cp-wk-grid'>{''.join(wk_cards)}</div>", unsafe_allow_html=True)

# --- 08: Chart ---
hud_label("08", "Chart", f"{mt5_symbol} · {timeframe.upper()}")
render_slim_chart(df, mt5_digits, bar_secs, is_light_ui)

# --- 09: Ai Summary ---
summary_data = build_ai_market_summary(asset_key, timeframe, risk_profile, strategy_name, news_bias, epoch_5m)
hud_label("09", "Ai Summary")
render_countdown_meta_js(next_sum_epoch, "REFRESH IN", is_light_ui)
st.markdown(
    f"""
    <div class="cp-summary">
        <div class="cp-summary-meta">{summary_data['trend_state']} · {strategy_name.upper()}</div>
        <div>{summary_data['today_thought']}</div>
        <div class="cp-summary-24h">{summary_data['next_24h']}</div>
        <div class="cp-summary-rec">REC · {summary_data['rec']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
if st.button("↻ REFRESH SUMMARY", key="refresh_summary_btn", use_container_width=True):
    build_ai_market_summary.clear()
    st.rerun()

# --- 10: Order History ---
hud_label("10", "Order History", "24H")
hist_tab = st.segmented_control(
    "Order History Tab", ["Today", "Weekly"], default="Today", key="order_hist_tab",
    width="stretch", label_visibility="collapsed",
) or "Today"

orders_24h = orders_df[orders_df["Age_Sec"] <= DAY_TTL].copy() if not orders_df.empty else pd.DataFrame()
if hist_tab == "Today":
    hist_rows = orders_24h[orders_24h["Weekday"] == today_lbl] if not orders_24h.empty else pd.DataFrame()
else:
    hist_rows = orders_df.copy()
    tp_w = int((hist_rows["Status"] == "TP HIT").sum()) if len(hist_rows) else 0
    sl_w = int((hist_rows["Status"] == "SL HIT").sum()) if len(hist_rows) else 0
    r_w = float(hist_rows["R_PnL"].sum()) if len(hist_rows) else 0.0
    wr_w = (tp_w / (tp_w + sl_w) * 100.0) if (tp_w + sl_w) > 0 else 0.0
    rw_col = c_tp if r_w > 0 else (c_sl if r_w < 0 else "var(--cp-muted)")
    st.markdown(
        f"""
        <div class="cp-today-grid">
            <div class="cp-today-box"><div class="cp-today-k">WK WIN</div><div class="cp-today-v" style="color:var(--cp-yellow);">{wr_w:.1f}%</div></div>
            <div class="cp-today-box"><div class="cp-today-k">WK NET R</div><div class="cp-today-v" style="color:{rw_col};">{r_w:+.2f}R</div></div>
            <div class="cp-today-box"><div class="cp-today-k">WK TP</div><div class="cp-today-v" style="color:{c_tp};">{tp_w}</div></div>
            <div class="cp-today-box"><div class="cp-today-k">WK SL</div><div class="cp-today-v" style="color:{c_sl};">{sl_w}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

closed_orders_df = hist_rows[hist_rows["Status"].isin(["TP HIT", "SL HIT"])].copy() if not hist_rows.empty else pd.DataFrame()

if closed_orders_df.empty:
    st.caption("—")
else:
    for _, o in closed_orders_df.head(6).iterrows():
        is_tp = o["Status"] == "TP HIT"
        col = c_tp if is_tp else c_sl
        side_col = c_tp if o["Side"] == "BUY" else c_sl
        st.markdown(
            f"""
            <div class="cp-order-c">
                <div>
                    <span style="color:{side_col};font-weight:700;font-size:0.62rem;">{o['Side']}</span>
                    <span style="font-size:0.6rem;font-weight:700;"> {o['TF']}</span>
                    <span style="font-size:0.53rem;color:var(--cp-muted);"> {fmt_mt5(o['Entry'], mt5_digits)}→{fmt_mt5(o['TP3'], mt5_digits)}</span>
                </div>
                <div style="text-align:right;white-space:nowrap;">
                    <span class="cp-badge" style="color:{col};">{o['Status']}</span>
                    <span style="font-size:0.6rem;font-weight:700;color:{col};margin-left:3px;">{o['R_PnL']:+.2f}R</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --- 11: Ai Training Data ---
hud_label("11", "Ai Training Data")
render_countdown_meta_js(next_learn_epoch, "RE-LEARN IN", is_light_ui)
pred_bias = "BUY EDGE" if ml_up_prob >= 0.54 else ("SELL EDGE" if ml_up_prob <= 0.46 else "NEUTRAL")
st.markdown(
    f"""
    <div class="cp-train-c">
        <div class="cp-train-box"><div class="cp-train-k">Study Set</div><div class="cp-train-v">{FIXED_RELEARN_WINDOW} bars · 3 Assets × 5 TFs</div></div>
        <div class="cp-train-box"><div class="cp-train-k">Skill / Strategy</div><div class="cp-train-v">{strategy_name} ({best_hit_rate:.1f}%)</div></div>
        <div class="cp-train-box"><div class="cp-train-k">Entry Indicator</div><div class="cp-train-v">{best_entry_ind} · Top: {", ".join(top_indicators[:2])}</div></div>
        <div class="cp-train-box"><div class="cp-train-k">Entry Prediction</div><div class="cp-train-v">{pred_bias} · ML {ml_up_prob*100:.1f}%</div></div>
        <div class="cp-train-box" style="grid-column:1 / -1;"><div class="cp-train-k">Judgment Score</div><div class="cp-train-v">{golden_score:.0f}/100 · CV {cv_acc:.1f}% · MTF {mtf_align:+.2f}</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Bottom Header ---
st.markdown(
    f"""
    <div class="cp-hdr">
        <div class="cp-brand">J.A.T // <span style="color:var(--cp-yellow);">Ai Signal</span></div>
        <div class="cp-hdr-r">
            <span class="cp-ver-pill">{APP_VERSION}</span>
            <div class="cp-live">● LIVE</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.button("↻ REFRESH", key="floating_refresh_btn"):
    fetch_candles.clear()
    fetch_muar_weather.clear()
    learn_30m_matrix.clear()
    build_ai_market_summary.clear()
    build_all_tf_risk_orders.clear()
    st.rerun()
