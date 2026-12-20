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

APP_VERSION = "v3.2-cp"
MYT = timezone(timedelta(hours=8))

FIXED_RELEARN_WINDOW = 160
SIGNAL_TTL = 600
LEARNING_TTL = 1800
SUMMARY_TTL = 300
PERF_RESET_WINDOW_SECS = 7 * 86400

MUAR_LAT = 2.0442
MUAR_LON = 102.5689

# Cyberpunk Palette
CP_YELLOW = "#fcee0a"
CP_CYAN = "#00f0ff"
CP_TEAL = "#2dd4bf"
CP_GREEN = "#00e676"
CP_BLUE = "#00a8ff"
CP_RED = "#ff1744"
CP_PANEL = "#070a10"
CP_INK = "#eef4ff"
CP_MUTED = "#8899b3"

ECON_CALENDAR_EVENTS = [
    {"day": "Mon 21 Dec", "code": "CN/US", "event": "PBOC LPR & Holiday Liquidity", "impact": "LOW-MED", "risk_mult": 0.92},
    {"day": "Tue 22 Dec", "code": "GB/US", "event": "UK Q3 GDP & US Conf. Board", "impact": "MED", "risk_mult": 0.88},
    {"day": "Wed 23 Dec", "code": "US", "event": "US Final Q3 GDP & Core PCE", "impact": "HIGH", "risk_mult": 0.72},
    {"day": "Thu 24 Dec", "code": "US/EU", "event": "Christmas Eve Early Close", "impact": "MED-HIGH", "risk_mult": 0.78},
    {"day": "Fri 25 Dec", "code": "GLOBAL", "event": "Christmas Market Closure", "impact": "HIGH", "risk_mult": 0.65},
]

ASSETS = {
    "GOLD": {
        "label": "Gold", "ticker": "GC=F", "mt5_symbol": "XAUUSD",
        "ws_stream": "paxgusdt@bookTicker", "ws_label": "PAXG",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 33,
        "pip_scale": 18.0, "icon": "🥇", "session_mode": "futures_cme",
        "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "mt5_symbol": "BTCUSD",
        "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "pip_scale": 25.0, "icon": "₿", "session_mode": "crypto_24_7",
        "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "mt5_symbol": "USOIL",
        "ws_stream": "", "ws_label": "REST",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "pip_scale": 12.0, "icon": "🛢️", "session_mode": "futures_cme",
        "base": 80.50, "crypto": False,
    },
}

TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]
TF_CFG = {
    "1m": ("1m", "1d", 60),
    "5m": ("5m", "5d", 300),
    "15m": ("15m", "5d", 900),
    "1h": ("60m", "1mo", 3600),
    "4h": ("60m", "3mo", 14400),
    "1d": ("1d", "1y", 86400),
}

RISK_PRESETS = {
    "Low": {"atr_mult": 1.8, "rr": 2.5, "conf": 57, "horizon": 2, "pullback": 0.35},
    "Mid": {"atr_mult": 1.5, "rr": 2.0, "conf": 53, "horizon": 1, "pullback": 0.25},
    "High": {"atr_mult": 1.0, "rr": 1.5, "conf": 50, "horizon": 1, "pullback": 0.15},
    "Scalper": {"atr_mult": 0.65, "rr": 1.35, "conf": 55, "horizon": 1, "pullback": 0.12},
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

MTF_STRATEGY_SKILLS = [
    "1m–1d USD/USC Trend Ladder",
    "1m–1d USD/USC Candle Sweep Guard",
    "1m–1d USD/USC Volatility Compression",
    "1m–1d USD/USC Momentum Confluence",
]

st.set_page_config(
    page_title=f"J.A.T // AI Signal Terminal · {APP_VERSION}",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def round_mt5(val: float, digits: int = 2) -> float:
    return round(float(val), digits)


def fmt_mt5(val: float, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}"


def _fmt_remaining(delta: timedelta) -> str:
    total_mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    return f"{days}d {hours}h" if days > 0 else f"{hours}h {mins}m"


def get_market_session(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return CP_GREEN, "OPEN · 24/7", "LIVE"
    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return CP_GREEN, "OPEN · 06:00 AM", _fmt_remaining(close_today - now_myt)
        return CP_RED, "CLOSED · MON 07:00 AM", _fmt_remaining(day_start + timedelta(days=2, hours=7) - now_myt)
    if wd == 6:
        return CP_RED, "CLOSED · MON 07:00 AM", _fmt_remaining(day_start + timedelta(days=1, hours=7) - now_myt)
    if wd == 0 and now_myt < open_today:
        return CP_RED, "CLOSED · 07:00 AM", _fmt_remaining(open_today - now_myt)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return CP_YELLOW, "CLOSED · 07:00 AM", _fmt_remaining(open_today - now_myt)
    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return CP_GREEN, "OPEN · 06:00 AM", _fmt_remaining(next_close - now_myt)


def get_7d_post_close_reset_cycle(now_myt: datetime) -> int:
    days_since_sat = (now_myt.weekday() - 5) % 7
    last_sat_6am = (now_myt - timedelta(days=days_since_sat)).replace(hour=6, minute=0, second=0, microsecond=0)
    if now_myt < last_sat_6am:
        last_sat_6am -= timedelta(days=7)
    anchor = datetime(2026, 1, 3, 6, 0, 0, tzinfo=MYT)
    return max(0, int((last_sat_6am - anchor).total_seconds() // PERF_RESET_WINDOW_SECS))


def get_active_calendar_guard(now_myt: datetime) -> dict:
    idx = min(max(0, now_myt.weekday()), len(ECON_CALENDAR_EVENTS) - 1)
    ev = ECON_CALENDAR_EVENTS[idx]
    return {**ev, "shock_flag": ev["impact"] in ("HIGH", "MED-HIGH")}


def _fmt_countdown(target_epoch: int, now_epoch: int, prefix: str) -> str:
    rem = max(0, target_epoch - now_epoch)
    h, m_rem = divmod(rem, 3600)
    m, s = divmod(m_rem, 60)
    return f"{prefix} {h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{prefix} {m:02d}:{s:02d}"


def section_bar(code: str, title: str, meta: str = "", target_epoch: int | None = None, prefix: str = "", now_epoch: int = 0):
    meta_str = _fmt_countdown(target_epoch, now_epoch, prefix) if target_epoch is not None else meta
    meta_html = f"<span class='cp-sec-meta'>{meta_str}</span>" if meta_str else ""
    st.markdown(
        f"<div class='cp-sec'><span class='cp-sec-code'>[{code}]</span><span class='cp-sec-title'>{title}</span>{meta_html}</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=900, show_spinner=False)
def fetch_muar_weather() -> tuple[str, str]:
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": MUAR_LAT, "longitude": MUAR_LON, "current": "temperature_2m,weather_code", "timezone": "Asia/Kuala_Lumpur"},
            timeout=4,
        )
        r.raise_for_status()
        cur = r.json().get("current", {})
        temp = cur.get("temperature_2m")
        code = int(cur.get("weather_code", 0))
        mapping = {
            0: ("☀", "CLEAR"), 1: ("⛅", "CLOUD"), 2: ("⛅", "CLOUD"), 3: ("⛅", "CLOUD"),
            45: ("🌫", "MIST"), 48: ("🌫", "MIST"),
            51: ("🌧", "RAIN"), 53: ("🌧", "RAIN"), 55: ("🌧", "RAIN"),
            61: ("🌧", "RAIN"), 63: ("🌧", "RAIN"), 65: ("🌧", "RAIN"),
            80: ("🌧", "RAIN"), 81: ("🌧", "RAIN"), 82: ("🌧", "RAIN"),
            95: ("⛈", "STORM"), 96: ("⛈", "STORM"), 99: ("⛈", "STORM"),
        }
        icon, cond = mapping.get(code, ("☁", "WX"))
        t_str = f"{float(temp):.0f}°C" if temp is not None else "—"
        return f"{icon} MUAR {t_str}", cond
    except Exception:
        return "☁ MUAR —", "WX"


def render_cyber_wx_clock(wx_label: str, wx_cond: str):
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Orbitron:wght@700;800&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .wx {{
          display:flex; justify-content:space-between; align-items:center; gap:6px;
          background:linear-gradient(90deg, rgba(252,238,10,0.08) 0%, #070a10 45%, rgba(0,240,255,0.06) 100%);
          border-style:solid; border-width:1px 1px 1px 3px;
          border-color:rgba(252,238,10,0.32); border-left-color:{CP_YELLOW};
          border-radius:4px; padding:4px 9px; color:{CP_INK};
        }}
        .wx-l {{ display:flex; align-items:center; gap:5px; font-size:clamp(0.56rem, 2.0vw, 0.66rem); font-weight:700; white-space:nowrap; }}
        .wx-tag {{ font-size:0.48rem; color:{CP_CYAN}; border:1px solid rgba(0,240,255,0.35); padding:1px 4px; border-radius:2px; }}
        .wx-clk {{ font-family:'Orbitron',sans-serif; font-size:clamp(0.64rem, 2.3vw, 0.74rem); font-weight:800; color:{CP_YELLOW}; white-space:nowrap; }}
      </style>
    </head><body>
      <div class="wx">
        <div class="wx-l"><span>{wx_label}</span><span class="wx-tag">{wx_cond}</span></div>
        <div id="myt_clk" class="wx-clk">12:00:00 AM</div>
      </div>
      <script>
        function tickClk() {{
          document.getElementById('myt_clk').textContent = new Date().toLocaleTimeString('en-US', {{
            timeZone: 'Asia/Kuala_Lumpur', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true
          }});
        }}
        tickClk(); setInterval(tickClk, 1000);
      </script>
    </body></html>
    """
    components.html(html, height=34)


def fetch_seed_bid(key: str, fallback_bid: float) -> tuple[float, str]:
    cfg = ASSETS[key]
    digits = cfg["mt5_digits"]
    try:
        sym = "PAXGUSDT" if key == "GOLD" else ("BTCUSDT" if key == "BITCOIN" else "")
        if sym:
            r = requests.get("https://api.binance.com/api/v3/ticker/bookTicker", params={"symbol": sym, "t": int(time.time() * 1000)}, timeout=3)
            r.raise_for_status()
            return round_mt5(float(r.json()["bidPrice"]), digits), cfg["ws_label"]
    except Exception:
        pass
    return fallback_bid, cfg["ws_label"] or "REST"


def render_live_feed(seed_bid, mt5_symbol, ws_stream, digits, tf_str, bar_secs):
    seed_str = fmt_mt5(seed_bid, digits)
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Orbitron:wght@700;900&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{CP_INK}; font-variant-numeric:tabular-nums; }}
        .feed {{
          background:linear-gradient(135deg, #0b101a 0%, #05070c 70%, #000000 100%);
          border-style:solid; border-width:1px 1px 1px 3px;
          border-color:rgba(0,240,255,0.24); border-left-color:{CP_TEAL};
          border-radius:4px; padding:6px 10px; transition:border-left-color 0.14s ease;
        }}
        .feed.is-up {{ border-left-color:{CP_TEAL}; }}
        .feed.is-dn {{ border-left-color:{CP_RED}; }}
        .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:6px; }}
        .sym {{ font-family:'Orbitron',sans-serif; font-size:0.58rem; font-weight:800; letter-spacing:0.10em; color:{CP_CYAN}; }}
        .pline {{ display:flex; align-items:baseline; gap:6px; margin-top:1px; flex-wrap:wrap; }}
        .bid {{ font-family:'Orbitron',sans-serif; font-size:clamp(1.16rem, 4.6vw, 1.48rem); font-weight:900; line-height:1.04; color:{CP_TEAL}; }}
        .feed.is-dn .bid {{ color:{CP_RED}; }}
        .delta {{ display:none; font-size:0.64rem; font-weight:700; }}
        .feed.is-up .delta {{ display:inline; color:{CP_TEAL}; }}
        .feed.is-dn .delta {{ display:inline; color:{CP_RED}; }}
        .cd {{ font-size:0.64rem; font-weight:700; color:{CP_YELLOW}; background:rgba(252,238,10,0.08); border:1px solid rgba(252,238,10,0.35); padding:2px 6px; border-radius:3px; white-space:nowrap; }}
        .bar {{ margin-top:5px; display:flex; align-items:center; gap:7px; background:rgba(0,0,0,0.65); border:1px solid rgba(255,255,255,0.09); padding:2px 6px; border-radius:3px; }}
        .blbl {{ font-size:0.52rem; font-weight:700; letter-spacing:0.06em; color:{CP_MUTED}; white-space:nowrap; }}
        .track {{ flex:1; height:4px; background:rgba(15,23,42,0.95); overflow:hidden; border-radius:2px; }}
        .fill {{ height:100%; width:0%; background:linear-gradient(90deg, {CP_CYAN} 0%, {CP_YELLOW} 60%, {CP_RED} 100%); transition:width 0.3s linear; }}
      </style>
    </head><body>
      <div id="feed_box" class="feed is-up">
        <div class="top">
          <div>
            <div class="sym">{mt5_symbol} // LIVE</div>
            <div class="pline">
              <span id="bid_val" class="bid">{seed_str}</span>
              <span id="bid_delta" class="delta"></span>
            </div>
          </div>
          <span id="cd_txt" class="cd">00:00</span>
        </div>
        <div class="bar">
          <span class="blbl">{tf_str.upper()} CLOSE</span>
          <div class="track"><div id="bar" class="fill"></div></div>
        </div>
      </div>
      <script>
        const digits={digits}, barSec={bar_secs}, wsStream="{ws_stream}";
        let lastBid=parseFloat("{seed_str}");
        const boxEl=document.getElementById("feed_box"), bidEl=document.getElementById("bid_val"), deltaEl=document.getElementById("bid_delta"), cdEl=document.getElementById("cd_txt");
        function applyBid(nextBid){{
          if(!Number.isFinite(nextBid)) return;
          const diff=nextBid-lastBid;
          bidEl.textContent=nextBid.toFixed(digits);
          if(diff>0){{ boxEl.classList.remove("is-dn"); boxEl.classList.add("is-up"); deltaEl.textContent="▲ +"+Math.abs(diff).toFixed(digits); }}
          else if(diff<0){{ boxEl.classList.remove("is-up"); boxEl.classList.add("is-dn"); deltaEl.textContent="▼ -"+Math.abs(diff).toFixed(digits); }}
          lastBid=nextBid;
        }}
        function tickBar(){{
          const now=Math.floor(Date.now()/1000), el=now%barSec, rem=barSec-el;
          document.getElementById("bar").style.width=Math.min(100,(el/barSec)*100).toFixed(1)+"%";
          const h=Math.floor(rem/3600), m=Math.floor((rem%3600)/60), s=rem%60;
          cdEl.textContent=h>0 ? String(h).padStart(2,'0')+":"+String(m).padStart(2,'0')+":"+String(s).padStart(2,'0') : String(m).padStart(2,'0')+":"+String(s).padStart(2,'0');
        }}
        tickBar(); setInterval(tickBar,1000);
        if(wsStream){{
          let ws;
          function connectWS(){{
            ws=new WebSocket("wss://stream.binance.com:9443/ws/"+wsStream);
            ws.onmessage=(ev)=>{{ try{{ const msg=JSON.parse(ev.data); if(msg&&msg.b!==undefined) applyBid(parseFloat(msg.b)); }}catch(e){{}} }};
            ws.onclose=()=>setTimeout(connectWS,1500);
            ws.onerror=()=>{{ try{{ ws.close(); }}catch(e){{}} }};
          }}
          connectWS();
        }}
      </script>
    </body></html>
    """
    components.html(html, height=84)


def render_signal_banner(symbol, signal, confidence, strategy, issued_epoch_ms, accent):
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Orbitron:wght@700;900&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .sig {{
          display:flex; justify-content:space-between; align-items:center; gap:8px;
          background:linear-gradient(90deg, rgba(252,238,10,0.09) 0%, #070a10 55%, #030407 100%);
          border-style:solid; border-width:1px 1px 1px 3px;
          border-color:rgba(252,238,10,0.28); border-left-color:{accent};
          border-radius:4px; padding:6px 10px;
        }}
        .sym {{ font-size:0.52rem; color:{CP_MUTED}; }}
        .dir {{ font-family:'Orbitron',sans-serif; font-size:clamp(0.98rem, 4.0vw, 1.18rem); font-weight:900; color:{accent}; line-height:1.06; }}
        .r {{ text-align:right; min-width:0; }}
        .conf {{ font-size:0.68rem; font-weight:700; color:{accent}; }}
        .strat {{ font-size:0.52rem; color:{CP_INK}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:190px; }}
        .clk {{ font-size:0.48rem; color:{CP_MUTED}; }}
        .strip {{
          display:flex; justify-content:space-between; align-items:center;
          background:#05070c; border:1px solid rgba(0,240,255,0.16); border-radius:3px;
          padding:2px 8px; margin-top:2px; font-size:0.50rem; color:{CP_MUTED};
        }}
        .val {{ color:{CP_CYAN}; font-weight:700; letter-spacing:0.05em; }}
      </style>
    </head><body>
      <div class="sig">
        <div><div class="sym">{symbol}</div><div class="dir">{signal}</div></div>
        <div class="r">
          <div class="conf">{confidence:.1f}%</div>
          <div class="strat">{strategy}</div>
          <div id="sig_clk" class="clk">12:00:00 AM</div>
        </div>
      </div>
      <div class="strip"><span>10M UPTIME</span><span id="sig_t" class="val">00:00:00</span></div>
      <script>
        const issuedMs={issued_epoch_ms};
        function up(){{
          document.getElementById('sig_clk').textContent=new Date().toLocaleTimeString('en-US',{{ timeZone:'Asia/Kuala_Lumpur',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:true }});
          const sec=Math.max(0,Math.min(600,Math.floor((Date.now()-issuedMs)/1000)));
          const h=Math.floor(sec/3600),m=Math.floor((sec%3600)/60),s=sec%60;
          const p=(n)=>String(n).padStart(2,'0');
          document.getElementById('sig_t').textContent=`${{p(h)}}:${{p(m)}}:${{p(s)}}`;
        }}
        up(); setInterval(up,1000);
      </script>
    </body></html>
    """
    components.html(html, height=66)


# --- Sidebar Controls ---
st.sidebar.header("Cyber Config")
news_weight = st.sidebar.slider("News (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox("Bias", [-0.35, 0.0, 0.35], index=1, format_func=lambda v: "-0.35" if v < 0 else ("+0.35" if v > 0 else "0.00"))
auto_refresh = st.sidebar.selectbox("Sync", ["Off", "30s", "1m", "5m"], index=1)

# --- Ultra-Compact Cyberpunk CSS ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background:
                radial-gradient(ellipse 90% 24% at 50% 0%, rgba(0,240,255,0.09) 0%, rgba(252,238,10,0.04) 38%, rgba(0,0,0,0) 72%),
                linear-gradient(180deg, #06080f 0%, #020306 45%, #000000 100%) !important;
            color:{CP_INK}; font-family:'Inter',sans-serif; font-variant-numeric:tabular-nums;
            overflow-x:hidden;
        }}
        .block-container {{
            max-width:720px; width:100%;
            padding:0.35rem 0.5rem 3.8rem 0.5rem !important;
            overflow-x:hidden;
        }}
        [data-testid="stElementContainer"] {{ width:100% !important; margin-bottom:0.08rem !important; }}
        div[data-testid="stVerticalBlock"] {{ gap:0.22rem !important; }}

        /* Bigger Open/Closed Market Banner */
        .cp-sess {{
            display:flex; justify-content:space-between; align-items:center; gap:8px;
            background:{CP_PANEL}; border-style:solid; border-width:1px 1px 1px 4px;
            border-color:rgba(0,240,255,0.28); border-left-color:{CP_GREEN};
            border-radius:4px; padding:10px 13px;
            font-family:'Orbitron',sans-serif; font-size:clamp(0.86rem, 3.5vw, 1.04rem); font-weight:900;
            letter-spacing:0.04em;
            margin:0.12rem 0 0.16rem 0;
        }}
        .cp-live {{ color:{CP_RED}; border:1px solid rgba(255,23,68,0.55); background:rgba(255,23,68,0.14); padding:2px 8px; border-radius:3px; font-size:0.68rem; font-weight:900; }}

        .cp-hdr {{
            display:flex; justify-content:space-between; align-items:center; gap:6px;
            background:linear-gradient(90deg, #0b101a 0%, #05070c 100%);
            border-style:solid; border-width:1px 1px 1px 3px;
            border-color:rgba(252,238,10,0.35); border-left-color:{CP_YELLOW};
            border-radius:4px; padding:8px 12px; margin-top:0.22rem;
        }}
        .cp-brand {{ font-family:'Orbitron',sans-serif; font-size:clamp(0.76rem, 3.0vw, 0.90rem); font-weight:900; letter-spacing:0.05em; }}
        .cp-ver {{ font-family:'JetBrains Mono',monospace; font-size:0.58rem; font-weight:700; color:{CP_CYAN}; border:1px solid rgba(0,240,255,0.35); padding:2px 7px; border-radius:3px; white-space:nowrap; }}

        .cp-sec {{
            display:flex; align-items:center; gap:5px; width:100%; min-width:0;
            margin:0.28rem 0 0.10rem 0; padding-bottom:1px;
            border-bottom:1px solid rgba(0,240,255,0.12);
        }}
        .cp-sec-code {{ font-family:'JetBrains Mono',monospace; font-size:0.58rem; font-weight:700; color:{CP_CYAN}; flex:0 0 auto; }}
        .cp-sec-title {{ font-family:'Orbitron',sans-serif; font-size:clamp(0.62rem, 2.3vw, 0.70rem); font-weight:800; letter-spacing:0.07em; text-transform:uppercase; color:{CP_INK}; white-space:nowrap; }}
        .cp-sec-meta {{ margin-left:auto; font-family:'JetBrains Mono',monospace; font-size:clamp(0.48rem, 1.75vw, 0.56rem); color:{CP_MUTED}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

        .cp-grid-6 {{
            display:grid; grid-template-columns:repeat(3, minmax(0, 1fr));
            gap:4px; width:100%; margin:0.04rem 0 0.14rem 0;
        }}
        @media (min-width:641px) {{ .cp-grid-6 {{ grid-template-columns:repeat(6, minmax(0, 1fr)); gap:4px; }} }}
        .cp-box {{ background:{CP_PANEL}; border:1px solid rgba(252,238,10,0.24); border-radius:4px; padding:4px 4px; text-align:center; min-width:0; }}
        .cp-box-k {{ font-family:'JetBrains Mono',monospace; font-size:0.46rem; color:{CP_MUTED}; letter-spacing:0.04em; white-space:nowrap; }}
        .cp-box-v {{ font-family:'JetBrains Mono',monospace; font-size:clamp(0.66rem, 2.4vw, 0.76rem); font-weight:700; margin-top:1px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

        /* Unified AI Summary Container */
        .cp-sum-wrap {{ display:flex; flex-direction:column; gap:5px; width:100%; margin:0.08rem 0 0.14rem 0; }}
        .cp-panel {{
            background:linear-gradient(135deg, #0b101a 0%, #05070c 100%);
            border-style:solid; border-width:1px 1px 1px 3px;
            border-color:rgba(0,240,255,0.22); border-left-color:{CP_CYAN};
            border-radius:4px; padding:8px 10px;
            font-family:'JetBrains Mono',monospace; font-size:clamp(0.68rem, 2.5vw, 0.76rem); line-height:1.48;
        }}
        .cp-panel-top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; padding-bottom:4px; margin-bottom:4px; border-bottom:1px solid rgba(255,255,255,0.08); }}
        .cp-panel-sym {{ font-family:'Orbitron',sans-serif; font-size:clamp(0.72rem, 2.7vw, 0.80rem); font-weight:800; color:{CP_YELLOW}; }}
        .cp-panel-act {{ font-family:'Orbitron',sans-serif; font-size:0.60rem; font-weight:900; padding:1px 7px; border:1px solid; border-radius:3px; white-space:nowrap; }}
        .cp-panel-row {{ margin-top:3px; word-break:break-word; }}
        .cp-panel-row b {{ color:{CP_CYAN}; }}

        .cp-train-grid {{
            display:grid; grid-template-columns:repeat(2, minmax(0, 1fr));
            gap:4px; font-family:'JetBrains Mono',monospace; margin:0.08rem 0 0.12rem 0;
        }}
        @media (max-width:560px) {{ .cp-train-grid {{ grid-template-columns:minmax(0, 1fr); }} }}
        .cp-train-box {{ background:{CP_PANEL}; border:1px solid rgba(252,238,10,0.22); border-radius:4px; padding:5px 8px; min-width:0; }}
        .cp-train-k {{ font-size:0.48rem; color:{CP_MUTED}; text-transform:uppercase; }}
        .cp-train-v {{ font-size:0.62rem; font-weight:700; color:{CP_INK}; margin-top:1px; word-break:break-word; }}

        .cp-cal {{
            background:#060910; border-style:solid; border-width:1px 1px 1px 3px;
            border-color:rgba(252,238,10,0.24); border-left-color:{CP_YELLOW};
            border-radius:4px; padding:6px 9px;
            font-family:'JetBrains Mono',monospace; font-size:0.54rem; line-height:1.42; word-break:break-word;
            margin:0.08rem 0 0.14rem 0;
        }}

        div[data-testid="stSegmentedControl"] > div {{ gap:4px !important; flex-wrap:nowrap !important; }}
        div[data-testid="stSegmentedControl"] button {{
            border-radius:4px !important; font-family:'JetBrains Mono',monospace !important;
            font-size:clamp(0.54rem, 1.95vw, 0.64rem) !important; background:{CP_PANEL} !important;
            border:1px solid rgba(0,240,255,0.26) !important; padding:0.24rem 0.22rem !important;
            min-width:0 !important; margin:0 !important;
        }}
        div[data-testid="stSegmentedControl"] button:hover {{ border-color:{CP_YELLOW} !important; }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
        div[data-testid="stSegmentedControl"] button[data-selected="true"] {{
            background:{CP_YELLOW} !important; border:1px solid {CP_YELLOW} !important; color:#05070c !important; font-weight:800 !important;
        }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
        div[data-testid="stSegmentedControl"] button[data-selected="true"] * {{ color:#05070c !important; }}

        /* Lower-left refresh button */
        .st-key-floating_refresh_btn {{
            position:fixed; bottom:10px; left:10px; z-index:9999; width:auto !important;
        }}
        .st-key-floating_refresh_btn button {{
            width:auto !important; padding:5px 11px !important; border-radius:4px !important;
            background:{CP_YELLOW} !important; color:#05070c !important; border:1px solid {CP_YELLOW} !important;
            font-family:'Orbitron',sans-serif !important; font-size:0.58rem !important; font-weight:900 !important;
            box-shadow:0 6px 20px rgba(0,0,0,0.75);
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=25, show_spinner=False)
def fetch_candles(key: str, tf: str) -> tuple[pd.DataFrame, str]:
    cfg = ASSETS[key]
    interval, rng, _ = TF_CFG[tf]
    rows = []
    source_tag = "REST"
    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}[tf]
            r = requests.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 240}, timeout=6)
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
        base, cur = cfg["base"], cfg["base"]
        rows = []
        for i in range(240):
            step = math.sin(i / 8.5) * base * 0.0018 + ((i % 7) - 3) * base * 0.00035
            o, c = cur, max(base * 0.7, cur + step)
            rows.append({"Open": o, "High": max(o, c) + base * 0.001, "Low": min(o, c) - base * 0.001, "Close": c, "Vol": 100.0 + (i % 15) * 12.0})
            cur = c
        source_tag = cfg["ws_label"] or "REST"

    df_out = pd.DataFrame(rows[-240:])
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

    up_move, down_move = d["High"].diff(), -d["Low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_safe = d["ATR"].replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=d.index).rolling(14).mean() / atr_safe
    minus_di = 100.0 * pd.Series(minus_dm, index=d.index).rolling(14).mean() / atr_safe
    d["ADX"] = ((100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)).rolling(14).mean().fillna(20.0)

    low_14, high_14 = d["Low"].rolling(14).min().bfill(), d["High"].rolling(14).max().bfill()
    d["Stoch_K"] = (100.0 * (d["Close"] - low_14) / (high_14 - low_14).replace(0, np.nan)).clip(0.0, 100.0).fillna(50.0)

    tp = (d["High"] + d["Low"] + d["Close"]) / 3.0
    tp_sma = tp.rolling(20).mean().bfill()
    tp_mad = (tp - tp_sma).abs().rolling(20).mean().bfill().replace(0, np.nan)
    d["CCI"] = ((tp - tp_sma) / (0.015 * tp_mad)).clip(-250.0, 250.0).fillna(0.0)

    obv = (np.sign(d["Close"].diff().fillna(0.0)) * d["Vol"].fillna(1.0)).cumsum()
    d["OBV_Slope"] = obv.diff(5).fillna(0.0)

    body = (d["Close"] - d["Open"]).abs()
    rng = (d["High"] - d["Low"]).replace(0, np.nan)
    bull_pin = ((d["Close"] > d["Open"]) & ((d["Open"] - d["Low"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    bear_pin = ((d["Close"] < d["Open"]) & ((d["High"] - d["Open"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    bull_eng = ((d["Close"] > d["Open"]) & (d["Close"].shift(1) < d["Open"].shift(1)) & (d["Close"] >= d["Open"].shift(1)) & (d["Open"] <= d["Close"].shift(1))).astype(float)
    bear_eng = ((d["Close"] < d["Open"]) & (d["Close"].shift(1) > d["Open"].shift(1)) & (d["Close"] <= d["Open"].shift(1)) & (d["Open"] >= d["Close"].shift(1))).astype(float)
    d["Pattern_Score"] = (bull_pin + bull_eng - bear_pin - bear_eng).fillna(0.0)
    return d


def analyze_candle_model(df: pd.DataFrame) -> dict:
    d = df.tail(12).reset_index(drop=True)
    last = d.iloc[-1]
    prev = d.iloc[-2] if len(d) >= 2 else last
    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    po, ph, pl, pc = float(prev["Open"]), float(prev["High"]), float(prev["Low"]), float(prev["Close"])
    rng = max(h - l, 1e-9)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    if c > o and pc < po and c >= po and o <= pc:
        model_name, bias, reading = "BULL ENGULF", 0.07, "Buyers absorbed prior supply; confirm on pullback above midpoint."
    elif c < o and pc > po and c <= po and o >= pc:
        model_name, bias, reading = "BEAR ENGULF", -0.07, "Sellers swept prior body; avoid chasing lows without retest."
    elif lower_wick >= 2.0 * body and body / rng <= 0.35:
        model_name, bias, reading = "HAMMER BUY", 0.05, "Deep lower wick rejection; watch for hold above wick low."
    elif upper_wick >= 2.0 * body and body / rng <= 0.35:
        model_name, bias, reading = "STAR SELL", -0.05, "Upper wick supply rejection; fade failed breaks with tight SL."
    elif h <= ph and l >= pl:
        model_name, bias, reading = "INSIDE BAR", 0.0, "Compressed range inside prior bar; wait for breakout + retest."
    elif body / rng <= 0.12:
        model_name, bias, reading = "DOJI", 0.0, "Indecision candle; stand aside until directional impulse prints."
    else:
        model_name = "BULL IMPULSE" if c > o else "BEAR IMPULSE"
        bias = 0.025 if c > o else -0.025
        reading = "Directional body momentum; trail stops behind EMA-9/21."

    return {"model": model_name, "bias": bias, "body_pct": round((body / rng) * 100.0, 1), "reading": reading}


def _strategy_bias_series(df: pd.DataFrame, strat: str) -> np.ndarray:
    c, e9, e21, e50 = df["Close"].to_numpy(float), df["EMA_9"].to_numpy(float), df["EMA_21"].to_numpy(float), df["EMA_50"].to_numpy(float)
    rsi, macd, adx = df["RSI"].to_numpy(float), df["MACD_Hist"].to_numpy(float), df["ADX"].to_numpy(float)
    sk, cci, obv_s, pat = df["Stoch_K"].to_numpy(float), df["CCI"].to_numpy(float), df["OBV_Slope"].to_numpy(float), df["Pattern_Score"].to_numpy(float)
    bb_pct, bb_w = df["BB_PctB"].to_numpy(float), df["BB_Width"].to_numpy(float)
    bb_med = pd.Series(bb_w).rolling(40).median().bfill().to_numpy(float)
    dh, dl = df["Donch_High"].shift(1).bfill().to_numpy(float), df["Donch_Low"].shift(1).bfill().to_numpy(float)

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


def learn_1m_1d_strategy_skill(active_key: str, account_mode: str, epoch_30m: int, mtf_biases: list[float], candle_model: dict) -> tuple[str, float, float]:
    is_cent = "USC" in account_mode
    aligned_ratio = abs(float(np.mean(mtf_biases))) if mtf_biases else 0.0
    tf_votes = []
    for tf_k in TIMEFRAMES:
        c_tf, _ = fetch_candles(active_key, tf_k)
        d_tf = compute_indicators(c_tf)
        tf_votes.append(int(_strategy_bias_series(d_tf, "EMA Stack + Pullback")[-1]))
    confluence = abs(float(np.mean(tf_votes))) / max(1.0, float(len(tf_votes)))
    mtf_ready_pct = float(np.clip(52.0 + aligned_ratio * 30.0 + confluence * 17.0, 52.0, 99.0))

    cent_bonus = 0.08 if is_cent else 0.0
    scores = {
        "1m–1d USD/USC Trend Ladder": 0.62 + aligned_ratio * 0.25 + confluence * 0.40,
        "1m–1d USD/USC Candle Sweep Guard": 0.60 + abs(float(candle_model["bias"])) * 4.5 + cent_bonus,
        "1m–1d USD/USC Volatility Compression": 0.58 + (0.14 if "INSIDE" in candle_model["model"] or "DOJI" in candle_model["model"] else 0.04) + cent_bonus,
        "1m–1d USD/USC Momentum Confluence": 0.59 + confluence * 0.35 + aligned_ratio * 0.12,
    }
    rotated = MTF_STRATEGY_SKILLS[epoch_30m % len(MTF_STRATEGY_SKILLS)]
    scores[rotated] += 0.12
    best_skill = max(scores, key=scores.get)
    risk_shield = float(np.clip(57.0 + scores[best_skill] * 25.0, 59.0, 96.0))
    return best_skill, risk_shield, mtf_ready_pct


def learn_pre_signal_strategy(df: pd.DataFrame, risk_key: str, account_mode: str, epoch_10m: int) -> tuple[str, float]:
    is_cent = "USC" in account_mode
    h = RISK_PRESETS[risk_key]["horizon"]
    fwd = (df["Close"].shift(-h) - df["Close"]) / df["ATR"].replace(0, np.nan)
    pool = [s for s in STRATEGY_NAMES if s.startswith("Scalp")] + STRATEGY_NAMES if risk_key == "Scalper" else STRATEGY_NAMES
    best_s, best_sc, best_hr = pool[epoch_10m % len(pool)], -999.0, 50.0
    for s in pool:
        sig = _strategy_bias_series(df, s)[:-h]
        r_k = sig * fwd.iloc[:-h].to_numpy(float)
        mask = np.isfinite(r_k)
        r_k = r_k[mask]
        if len(r_k) > 0:
            sc = float(np.mean(r_k) - (0.14 if is_cent else 0.05) * float(np.std(r_k)) + 0.02 * (epoch_10m % 3))
            hr = float(np.mean(r_k >= 0.25)) * 100.0
            if sc > best_sc:
                best_s, best_sc, best_hr = s, sc, hr
    return best_s, best_hr


def evolve_confidence(state_key: str, epoch_30m: int, raw_conf: float, risk_mult: float) -> tuple[float, float, int]:
    history = st.session_state.setdefault("relearn_conf_history", {})
    guarded_raw = float(np.clip(raw_conf * (0.85 + 0.15 * risk_mult), 40.0, 98.5))
    prev_entry = history.get(state_key)
    if prev_entry is None:
        history[state_key] = {"epoch": epoch_30m, "conf": guarded_raw, "prev": guarded_raw, "cycles": 1}
        return guarded_raw, guarded_raw, 1
    prev_conf = float(prev_entry["conf"])
    cycles = int(prev_entry["cycles"])
    if int(prev_entry["epoch"]) != epoch_30m:
        cycles += 1
        evolved = float(np.clip(max(guarded_raw, prev_conf + 0.6), prev_conf + 0.3, 98.5))
        history[state_key] = {"epoch": epoch_30m, "conf": evolved, "prev": prev_conf, "cycles": cycles}
        return evolved, prev_conf, cycles
    return prev_conf, float(prev_entry["prev"]), cycles


@st.cache_data(ttl=LEARNING_TTL, show_spinner=False)
def learn_30m_matrix(active_key: str, tf: str, risk_key: str, account_mode: str, news_bias_val: float, epoch_30m: int):
    best_by_combo, mtf_biases, asset_studies = {}, [], {}
    d1_bias = 0.0
    for k, cfg_k in ASSETS.items():
        spread_px_k = cfg_k["mt5_spread_pts"] * cfg_k["mt5_point"]
        for tf_scan in TIMEFRAMES:
            c_scan, _ = fetch_candles(k, tf_scan)
            d_scan = compute_indicators(c_scan)
            b_tf = float(np.sign(float(d_scan["EMA_Spread"].iloc[-1]) + 0.002 * (float(d_scan["RSI"].iloc[-1]) - 50.0) / 50.0))
            if k == active_key:
                mtf_biases.append(b_tf)
                if tf_scan == "1d":
                    d1_bias = b_tf
            for rk, r_preset in RISK_PRESETS.items():
                h_r, m_r = r_preset["horizon"], r_preset["atr_mult"]
                atr_safe = d_scan["ATR"].replace(0, np.nan)
                fwd_r = ((d_scan["Close"].shift(-h_r) - d_scan["Close"]).abs() - spread_px_k) / (atr_safe * m_r)
                fwd_dir = (d_scan["Close"].shift(-h_r) - d_scan["Close"]) / (atr_safe * m_r)
                pool = [s for s in STRATEGY_NAMES if s.startswith("Scalp")] + STRATEGY_NAMES if rk == "Scalper" else STRATEGY_NAMES
                win_s = d_scan.tail(FIXED_RELEARN_WINDOW)
                fwd_ret_s = (win_s["Close"].shift(-h_r) - win_s["Close"]) / win_s["Close"].replace(0, np.nan)
                ind_corrs = {}
                for col in INDICATOR_COLS:
                    ser = win_s[col].astype(float)
                    med, mad = float(ser.median()), float((ser - ser.median()).abs().median())
                    vote = np.tanh(((ser - med) / (mad * 1.4826 + 1e-9)).clip(-3.0, 3.0).to_numpy(float))
                    corr = float(np.corrcoef(vote[:-h_r], fwd_ret_s.iloc[:-h_r].fillna(0.0).to_numpy(float))[0, 1]) if len(win_s) > 25 else 0.0
                    ind_corrs[col] = abs(corr) if np.isfinite(corr) else 0.0
                best_ind = max(ind_corrs, key=ind_corrs.get)
                for am in ("USD $", "USC ¢"):
                    is_cent = "USC" in am
                    scored = []
                    for s in pool:
                        sig = _strategy_bias_series(d_scan, s)[:-h_r]
                        r_k = sig * fwd_dir.iloc[:-h_r].to_numpy(float)
                        edge_k = np.abs(sig) * fwd_r.iloc[:-h_r].to_numpy(float)
                        mask = np.isfinite(r_k) & np.isfinite(edge_k)
                        r_k, edge_k = r_k[mask], edge_k[mask]
                        if len(r_k) > 0:
                            score = float(np.mean(r_k) + 0.12 * np.mean(edge_k) + 0.15 * float(np.mean(sig != 0)) - (0.14 if is_cent else 0.05) * float(np.std(r_k)))
                            scored.append((s, score, float(np.mean(r_k >= 0.25)) * 100.0))
                    scored.sort(key=lambda x: x[1], reverse=True)
                    top_s, _, top_hit = scored[0] if scored else (pool[0], 0.0, 50.0)
                    best_by_combo[(k, tf_scan, rk, am)] = (top_s, top_hit, best_ind)
        top_s_k, hit_k, ind_k = best_by_combo.get((k, tf, risk_key, account_mode), (STRATEGY_NAMES[0], 50.0, "EMA_Spread"))
        asset_studies[k] = {"symbol": cfg_k["mt5_symbol"], "label": cfg_k["label"], "strategy": top_s_k, "hit": hit_k, "ind": ind_k}

    best_strat, best_hit, best_entry_ind = best_by_combo.get((active_key, tf, risk_key, account_mode), (STRATEGY_NAMES[0], 50.0, "EMA_Spread"))
    c_active, _ = fetch_candles(active_key, tf)
    df = compute_indicators(c_active)
    candle_model = analyze_candle_model(df)
    mtf_skill, risk_shield, mtf_ready_pct = learn_1m_1d_strategy_skill(active_key, account_mode, epoch_30m, mtf_biases, candle_model)

    win = df.tail(FIXED_RELEARN_WINDOW).copy()
    horizon = RISK_PRESETS[risk_key]["horizon"]
    fwd_ret = (win["Close"].shift(-horizon) - win["Close"]) / win["Close"].replace(0, np.nan)
    ind_weights, ind_votes = {}, []
    for col in INDICATOR_COLS:
        series = win[col].astype(float)
        med, mad = float(series.median()), float((series - series.median()).abs().median())
        vote = np.tanh(((series - med) / (mad * 1.4826 + 1e-9)).clip(-3.0, 3.0).to_numpy(float))
        corr = float(np.corrcoef(vote[:-horizon], fwd_ret.iloc[:-horizon].fillna(0.0).to_numpy(float))[0, 1]) if len(win) > 25 else 0.0
        w_col = max(0.15, (abs(corr) if np.isfinite(corr) else 0.0) + 0.35)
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
            rf = RandomForestClassifier(n_estimators=80, max_depth=5, random_state=42, n_jobs=1).fit(X_tr.iloc[:split], y_tr.iloc[:split])
            hgb = HistGradientBoostingClassifier(max_iter=70, max_depth=3, random_state=42).fit(X_tr.iloc[:split], y_tr.iloc[:split])
            val_p = 0.5 * rf.predict_proba(X_tr.iloc[split:])[:, 1] + 0.5 * hgb.predict_proba(X_tr.iloc[split:])[:, 1]
            cv_acc = float(np.mean((val_p >= 0.5).astype(int) == y_tr.iloc[split:].values)) * 100.0
            rf_full = RandomForestClassifier(n_estimators=80, max_depth=5, random_state=42, n_jobs=1).fit(X_tr, y_tr)
            hgb_full = HistGradientBoostingClassifier(max_iter=70, max_depth=3, random_state=42).fit(X_tr, y_tr)
            ml_p = 0.5 * float(rf_full.predict_proba(feat.iloc[[-1]])[0][1]) + 0.5 * float(hgb_full.predict_proba(feat.iloc[[-1]])[0][1])
            ml_up = 0.58 * ml_p + 0.42 * ind_prob
    except Exception:
        pass

    mtf_align = float(np.mean(mtf_biases)) if mtf_biases else 0.0
    news_align = float(np.clip(news_bias_val / 0.35, -1.0, 1.0)) if news_bias_val != 0 else 0.0
    adx_bonus = float(np.clip((float(df["ADX"].iloc[-1]) - 18.0) * 0.35, 0.0, 10.0))
    golden_score = float(np.clip(50.0 + abs(ml_up - 0.5) * 82.0 + (best_hit - 50.0) * 0.45 + mtf_align * 8.0 + news_align * 6.0 + adx_bonus, 35.0, 99.0))
    raw_conf = float(np.clip(0.40 * cv_acc + 0.30 * golden_score + 0.15 * risk_shield + 0.15 * max(best_hit, 100.0 - abs(ml_up - 0.5) * 100.0), 42.0, 97.5))
    return best_by_combo, ml_up, cv_acc, golden_score, top_indicators, mtf_align, best_entry_ind, raw_conf, mtf_skill, risk_shield, mtf_ready_pct, d1_bias, asset_studies


@st.cache_data(ttl=SIGNAL_TTL, show_spinner=False)
def evaluate_10m_signal_pack(
    asset_key: str, tf: str, risk_key: str, account_mode: str, fallback_strategy: str,
    ml_up_prob: float, mtf_align: float, d1_bias: float, mtf_skill: str, mtf_ready_pct: float,
    news_weight_val: int, news_bias_val: float, risk_mult: float, epoch_10m: int,
):
    cfg = ASSETS[asset_key]
    digits, point_sz = cfg["mt5_digits"], cfg["mt5_point"]
    spread_px = cfg["mt5_spread_pts"] * point_sz
    p = RISK_PRESETS[risk_key]
    is_cent = "USC" in account_mode

    c_now, _ = fetch_candles(asset_key, tf)
    d = compute_indicators(c_now)
    candle_model = analyze_candle_model(d)
    pre_strategy, pre_hit = learn_pre_signal_strategy(d, risk_key, account_mode, epoch_10m)
    active_strat = pre_strategy or fallback_strategy

    last = d.iloc[-1]
    bid_now = round_mt5(float(last["Close"]), digits)
    ask_now = round_mt5(bid_now + spread_px, digits)
    cur_atr = float(last["ATR"])
    swing_hi, swing_lo = float(last["Swing_High"]), float(last["Swing_Low"])
    adx_now, rsi_now, macd_now = float(last["ADX"]), float(last["RSI"]), float(last["MACD_Hist"])
    cci_now, obv_s, pat_now = float(last["CCI"]), float(last["OBV_Slope"]), float(last["Pattern_Score"])
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])

    chart_score = candle_model["bias"] + 0.03 * d1_bias
    if e9 > e21 > e50:
        chart_score += 0.08
    elif e9 < e21 < e50:
        chart_score -= 0.08
    chart_score += 0.03 if rsi_now > 52 else (-0.03 if rsi_now < 48 else 0.0)
    chart_score += 0.03 if macd_now > 0 else (-0.03 if macd_now < 0 else 0.0)
    chart_score += 0.02 if cci_now > 30 else (-0.02 if cci_now < -30 else 0.0)
    chart_score += 0.02 if obv_s > 0 else (-0.02 if obv_s < 0 else 0.0)
    chart_score += 0.03 * np.sign(pat_now) if pat_now != 0 else 0.0

    strat_bias = int(_strategy_bias_series(d, active_strat)[-1])
    w = news_weight_val / 100.0
    combined = float(np.clip((1.0 - w) * ml_up_prob + w * ((news_bias_val + 1.0) / 2.0) + 0.08 * strat_bias + 0.04 * mtf_align + chart_score, 0.05, 0.95))
    gate = p["conf"] / 100.0
    if combined >= gate:
        signal, confidence = "BUY", combined * 100.0
    elif combined <= (1.0 - gate):
        signal, confidence = "SELL", (1.0 - combined) * 100.0
    else:
        signal, confidence = "WAIT", max(combined, 1.0 - combined) * 100.0

    if mtf_ready_pct < 52.0 and signal != "WAIT":
        signal = "WAIT"

    shock_buf = 1.22 if risk_mult < 0.85 else 1.05
    skill_sl_mult = 0.90 if "Sweep" in mtf_skill else (0.95 if "Ladder" in mtf_skill else 1.0)
    cent_sl_buf = 1.08 if is_cent else 1.0
    adx_scale = 0.82 if adx_now >= 30 else (1.15 if adx_now < 20 else 1.0)
    raw_sl_d = max(point_sz * 25, cur_atr * p["atr_mult"] * adx_scale * skill_sl_mult * cent_sl_buf * shock_buf)
    pull_d = cur_atr * p["pullback"] * (0.85 if adx_now >= 28 else 1.05)

    if signal == "BUY":
        normal_entry = ask_now
        golden_entry = round_mt5(ask_now - pull_d, digits)
        smart_sl = round_mt5(max(golden_entry - spread_px - raw_sl_d * 1.35, min(swing_lo - point_sz * 10, golden_entry - spread_px - raw_sl_d * 0.68)), digits)
        tp_d = max(point_sz * 20, (golden_entry - spread_px) - smart_sl) * p["rr"]
        tp1, tp2, tp3 = round_mt5(golden_entry + 0.38 * tp_d, digits), round_mt5(golden_entry + 0.78 * tp_d, digits), round_mt5(golden_entry + 1.20 * tp_d, digits)
    elif signal == "SELL":
        normal_entry = bid_now
        golden_entry = round_mt5(bid_now + pull_d, digits)
        smart_sl = round_mt5(min(golden_entry + spread_px + raw_sl_d * 1.35, max(swing_hi + point_sz * 10, golden_entry + spread_px + raw_sl_d * 0.68)), digits)
        tp_d = max(point_sz * 20, smart_sl - (golden_entry + spread_px)) * p["rr"]
        tp1, tp2, tp3 = round_mt5(golden_entry - 0.38 * tp_d, digits), round_mt5(golden_entry - 0.78 * tp_d, digits), round_mt5(golden_entry - 1.20 * tp_d, digits)
    else:
        normal_entry = ask_now if mtf_align >= 0 else bid_now
        golden_entry = round_mt5(normal_entry - pull_d if mtf_align >= 0 else normal_entry + pull_d, digits)
        smart_sl = tp1 = tp2 = tp3 = None

    return {
        "signal": signal, "confidence": confidence, "strategy": active_strat, "pre_hit": pre_hit,
        "golden_entry": golden_entry, "normal_entry": normal_entry, "smart_sl": smart_sl,
        "tp1": tp1, "tp2": tp2, "tp3": tp3, "candle_model": candle_model,
        "issued_epoch_ms": epoch_10m * SIGNAL_TTL * 1000,
    }


@st.cache_data(ttl=SUMMARY_TTL, show_spinner=False)
def build_market_summary_data(tf: str, risk_key: str, account_mode: str, news_bias_val: float, epoch_5m: int) -> list[dict]:
    items = []
    cent_adj = -0.04 if "USC" in account_mode else 0.0
    for k, cfg in ASSETS.items():
        digits = cfg["mt5_digits"]
        c_now, _ = fetch_candles(k, tf)
        d = compute_indicators(c_now)
        c_1d, _ = fetch_candles(k, "1d")
        d_1d = compute_indicators(c_1d)
        d1_bias = float(np.sign(float(d_1d["EMA_Spread"].iloc[-1]) + 0.002 * (float(d_1d["RSI"].iloc[-1]) - 50.0) / 50.0))
        cm = analyze_candle_model(d)
        last = d.iloc[-1]
        votes = [int(_strategy_bias_series(d, s)[-1]) for s in STRATEGY_NAMES]
        buy_v, sell_v = sum(1 for v in votes if v > 0), sum(1 for v in votes if v < 0)
        net_v = buy_v - sell_v
        cur_px = float(last["Close"])
        e9, e21 = float(last["EMA_9"]), float(last["EMA_21"])
        atr = float(last["ATR"])
        rsi_v, adx_v = float(last["RSI"]), float(last["ADX"])
        score = 0.35 * d1_bias + 0.45 * (news_bias_val / 0.35 if news_bias_val else 0.0) + 2.5 * cm["bias"] + 0.08 * net_v + cent_adj
        action = "BUY" if (score >= 0.14 or (cur_px > e9 > e21 and net_v >= 1)) else ("SELL" if (score <= -0.14 or (cur_px < e9 < e21 and net_v <= -1)) else "WAIT")
        top_strat, top_hr = learn_pre_signal_strategy(d, risk_key, account_mode, epoch_5m)
        d1_txt = "BULL" if d1_bias > 0 else ("BEAR" if d1_bias < 0 else "FLAT")
        forecast_txt = "BUY PULLBACKS" if action == "BUY" else ("SELL RALLIES" if action == "SELL" else "RANGE / WAIT")

        items.append({
            "key": k, "icon": cfg["icon"], "symbol": cfg["mt5_symbol"], "action": action,
            "price": fmt_mt5(cur_px, digits), "d1": d1_txt, "rsi": f"{rsi_v:.0f}", "adx": f"{adx_v:.0f}",
            "votes": f"{buy_v}B/{sell_v}S", "candle": cm["model"], "body_pct": cm["body_pct"],
            "candle_reading": cm["reading"], "strategy": top_strat, "hit_rate": f"{top_hr:.0f}%",
            "forecast": forecast_txt,
            "r1h": fmt_mt5(atr * 1.4, digits),
            "r12h": fmt_mt5(atr * 3.4, digits),
            "r36h": fmt_mt5(atr * 6.2, digits),
            "thought": f"{cfg['mt5_symbol']} at {fmt_mt5(cur_px, digits)} · 1D {d1_txt} · RSI {rsi_v:.0f} · ADX {adx_v:.0f}.",
        })
    return items


def render_canvas_chart(df: pd.DataFrame, digits: int):
    tail = df.tail(56).reset_index(drop=True)
    payload = [
        {
            "o": round(float(r["Open"]), digits),
            "h": round(float(r["High"]), digits),
            "l": round(float(r["Low"]), digits),
            "c": round(float(r["Close"]), digits),
            "e": round(float(r["EMA_9"]), digits),
        }
        for _, r in tail.iterrows()
    ]
    html = f"""
    <!DOCTYPE html><html><head>
      <style>
        body{{margin:0;background:transparent;}}
        .cv-wrap{{
          width:100%;height:146px;background:#04060b;
          border-style:solid;border-width:1px 1px 1px 3px;
          border-color:rgba(0,240,255,0.26);border-left-color:{CP_CYAN};
          border-radius:4px;overflow:hidden;position:relative;
        }}
        canvas{{display:block;width:100%;height:100%;}}
      </style>
    </head><body>
      <div class="cv-wrap"><canvas id="cv"></canvas></div>
      <script>
        const data={json.dumps(payload)};
        const digits={digits};
        const cv=document.getElementById('cv');
        function draw(){{
          const dpr=window.devicePixelRatio||1;
          const W=cv.parentElement.clientWidth, H=cv.parentElement.clientHeight;
          cv.width=Math.round(W*dpr); cv.height=Math.round(H*dpr);
          const ctx=cv.getContext('2d');
          ctx.scale(dpr,dpr);
          ctx.clearRect(0,0,W,H);

          const padL=6, padR=52, padT=8, padB=8;
          const cw=W-padL-padR, ch=H-padT-padB;
          let minP=Infinity, maxP=-Infinity;
          for(const b of data){{ if(b.l<minP) minP=b.l; if(b.h>maxP) maxP=b.h; }}
          const rng=Math.max(maxP-minP, 1e-6);
          const y=(p)=>padT+ch*(1-(p-minP)/rng);

          // Subtle horizontal grid + right price labels
          ctx.strokeStyle='rgba(0,240,255,0.08)'; ctx.lineWidth=1;
          ctx.fillStyle='{CP_MUTED}'; ctx.font='9px monospace'; ctx.textAlign='left';
          for(let i=0;i<=3;i++){{
            const p=minP+(rng*i/3), yy=y(p);
            ctx.beginPath(); ctx.moveTo(padL,yy); ctx.lineTo(W-padR,yy); ctx.stroke();
            ctx.fillText(p.toFixed(digits), W-padR+4, yy+3);
          }}

          const step=cw/data.length;
          const bw=Math.max(2, step*0.62);
          // Candles
          data.forEach((b,i)=>{{
            const cx=padL+i*step+step/2;
            const up=b.c>=b.o;
            ctx.strokeStyle=up?'{CP_TEAL}':'{CP_RED}';
            ctx.fillStyle=up?'{CP_TEAL}':'{CP_RED}';
            ctx.lineWidth=1;
            ctx.beginPath(); ctx.moveTo(cx,y(b.h)); ctx.lineTo(cx,y(b.l)); ctx.stroke();
            const top=Math.min(y(b.o),y(b.c)), bot=Math.max(y(b.o),y(b.c));
            ctx.fillRect(cx-bw/2, top, bw, Math.max(1.5, bot-top));
          }});

          // EMA-9 line
          ctx.strokeStyle='{CP_YELLOW}'; ctx.lineWidth=1.4; ctx.beginPath();
          data.forEach((b,i)=>{{
            const cx=padL+i*step+step/2, yy=y(b.e);
            if(i===0) ctx.moveTo(cx,yy); else ctx.lineTo(cx,yy);
          }});
          ctx.stroke();

          // Last price tag
          const last=data[data.length-1];
          const ly=y(last.c);
          ctx.fillStyle=last.c>=last.o?'{CP_TEAL}':'{CP_RED}';
          ctx.fillRect(W-padR+1, ly-7, padR-2, 14);
          ctx.fillStyle='#05070c'; ctx.font='bold 9px monospace';
          ctx.fillText(last.c.toFixed(digits), W-padR+4, ly+3);
        }}
        draw();
        window.addEventListener('resize', draw);
      </script>
    </body></html>
    """
    components.html(html, height=152)


# --- 00: Top Cyber Header (Muar Weather + Clock + Bigger Market Session) ---
now_myt = datetime.now(MYT)
now_epoch = int(time.time())
cal_guard = get_active_calendar_guard(now_myt)
wx_lbl, wx_cond = fetch_muar_weather()
render_cyber_wx_clock(wx_lbl, wx_cond)

active_market_for_bar = st.session_state.get("market_selector", "GOLD") or "GOLD"
s_col, s_lbl, s_rem = get_market_session(ASSETS[active_market_for_bar]["session_mode"], now_myt)
rem_html = f"<span class='cp-live'>{s_rem}</span>" if s_rem == "LIVE" else f"<span>{s_rem}</span>"
st.markdown(f"<div class='cp-sess' style='border-left-color:{s_col};'><span style='color:{s_col};'>■ {s_lbl}</span>{rem_html}</div>", unsafe_allow_html=True)

# --- 01-04: Selectors ---
section_bar("01", "Market", now_epoch=now_epoch)
asset_key = st.segmented_control("Market", list(ASSETS.keys()), default="GOLD", key="market_selector", format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['mt5_symbol']}", width="stretch", label_visibility="collapsed") or "GOLD"

section_bar("02", "Timeframe", now_epoch=now_epoch)
timeframe = st.segmented_control("Timeframe", TIMEFRAMES, default="1m", key="tf_selector", width="stretch", label_visibility="collapsed") or "1m"

section_bar("03", "Risk Level", now_epoch=now_epoch)
risk_profile = st.segmented_control("Risk Level", ["Low", "Mid", "High", "Scalper"], default="Mid", key="risk_selector", format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else ('🔴' if x == 'High' else '⚡'))} {x}", width="stretch", label_visibility="collapsed") or "Mid"

section_bar("04", "Account Type", now_epoch=now_epoch)
account_mode = st.segmented_control("Account Type", ["USD $", "USC ¢"], default="USD $", key="acc_mode_selector", width="stretch", label_visibility="collapsed") or "USD $"

asset_cfg = ASSETS[asset_key]
mt5_symbol, mt5_digits, mt5_point, mt5_spread_pts = asset_cfg["mt5_symbol"], asset_cfg["mt5_digits"], asset_cfg["mt5_point"], asset_cfg["mt5_spread_pts"]
mt5_spread_px = mt5_spread_pts * mt5_point
p = RISK_PRESETS[risk_profile]
risk_reward = p["rr"]
_, _, bar_secs = TF_CFG[timeframe]

epoch_10m = now_epoch // SIGNAL_TTL
epoch_30m = now_epoch // LEARNING_TTL
epoch_5m = now_epoch // SUMMARY_TTL
next_learn_epoch = (epoch_30m + 1) * LEARNING_TTL
next_sum_epoch = (epoch_5m + 1) * SUMMARY_TTL

raw_df, _ = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)
candle_model_now = analyze_candle_model(df)

best_by_combo, ml_up_prob, cv_acc, golden_score, top_indicators, mtf_align, best_entry_ind, raw_conf, mtf_skill, risk_shield, mtf_ready_pct, d1_bias, asset_studies = learn_30m_matrix(
    asset_key, timeframe, risk_profile, account_mode, news_bias, epoch_30m
)
evolved_conf, prev_conf, learn_cycles = evolve_confidence(f"{asset_key}_{timeframe}_{risk_profile}_{account_mode}", epoch_30m, raw_conf, cal_guard["risk_mult"])
conf_delta = evolved_conf - prev_conf
fallback_strategy, best_hit_rate, _ = best_by_combo.get((asset_key, timeframe, risk_profile, account_mode), (STRATEGY_NAMES[0], 50.0, best_entry_ind))

latest_row = df.iloc[-1]
bid_price, _ = fetch_seed_bid(asset_key, round_mt5(float(latest_row["Close"]), mt5_digits))
ask_price = round_mt5(bid_price + mt5_spread_px, mt5_digits)

perf_reset_cycle = get_7d_post_close_reset_cycle(now_myt)
if st.session_state.get("perf_reset_cycle") != perf_reset_cycle:
    st.session_state["perf_reset_cycle"] = perf_reset_cycle
    st.session_state["running_signal_log"] = []
if "running_signal_log" not in st.session_state:
    st.session_state["running_signal_log"] = []

# --- 05: Live Feed ---
section_bar("05", "Live Feed", now_epoch=now_epoch)
render_live_feed(bid_price, mt5_symbol, asset_cfg["ws_stream"], mt5_digits, timeframe, bar_secs)

sig_pack = evaluate_10m_signal_pack(
    asset_key, timeframe, risk_profile, account_mode,
    fallback_strategy, ml_up_prob, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, news_weight, news_bias, cal_guard["risk_mult"], epoch_10m,
)
strategy_name = sig_pack["strategy"]

# --- 06: Signal Indicator + Tightly Coupled 6 Boxes ---
section_bar("06", "Signal Indicator", mt5_symbol, now_epoch=now_epoch)
sig_accent = CP_TEAL if sig_pack["signal"] == "BUY" else (CP_RED if sig_pack["signal"] == "SELL" else CP_YELLOW)
render_signal_banner(mt5_symbol, sig_pack["signal"], sig_pack["confidence"], strategy_name, sig_pack["issued_epoch_ms"], sig_accent)
if sig_pack["smart_sl"] is not None:
    st.markdown(
        f"""
        <div class="cp-grid-6">
            <div class="cp-box" style="border-color:{CP_YELLOW};"><div class="cp-box-k">GOLDEN</div><div class="cp-box-v" style="color:{CP_YELLOW};">{fmt_mt5(sig_pack['golden_entry'], mt5_digits)}</div></div>
            <div class="cp-box" style="border-color:{CP_TEAL};"><div class="cp-box-k">ENTRY</div><div class="cp-box-v" style="color:{CP_TEAL};">{fmt_mt5(sig_pack['normal_entry'], mt5_digits)}</div></div>
            <div class="cp-box" style="border-color:{CP_RED};"><div class="cp-box-k">SMART SL</div><div class="cp-box-v" style="color:{CP_RED};">{fmt_mt5(sig_pack['smart_sl'], mt5_digits)}</div></div>
            <div class="cp-box" style="border-color:{CP_BLUE};"><div class="cp-box-k">TP1</div><div class="cp-box-v" style="color:{CP_BLUE};">{fmt_mt5(sig_pack['tp1'], mt5_digits)}</div></div>
            <div class="cp-box" style="border-color:{CP_BLUE};"><div class="cp-box-k">TP2</div><div class="cp-box-v" style="color:{CP_BLUE};">{fmt_mt5(sig_pack['tp2'], mt5_digits)}</div></div>
            <div class="cp-box" style="border-color:{CP_BLUE};"><div class="cp-box-k">TP3</div><div class="cp-box-v" style="color:{CP_BLUE};">{fmt_mt5(sig_pack['tp3'], mt5_digits)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- Register 10m signals & re-evaluate open signals ---
log = st.session_state["running_signal_log"]
by_id = {x["id"]: i for i, x in enumerate(log)}
latest_logged_tag = "NONE"

for k_m, cfg_m in ASSETS.items():
    sym_m = cfg_m["mt5_symbol"]
    if k_m == asset_key:
        pack_m = sig_pack
        bid_m, ask_m = bid_price, ask_price
    else:
        sp_m = cfg_m["mt5_spread_pts"] * cfg_m["mt5_point"]
        pack_m = evaluate_10m_signal_pack(
            k_m, timeframe, risk_profile, account_mode,
            asset_studies.get(k_m, {}).get("strategy", STRATEGY_NAMES[0]),
            ml_up_prob, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, news_weight, news_bias, cal_guard["risk_mult"], epoch_10m,
        )
        c_m, _ = fetch_candles(k_m, timeframe)
        bid_m, _ = fetch_seed_bid(k_m, round_mt5(float(c_m["Close"].iloc[-1]), cfg_m["mt5_digits"]))
        ask_m = round_mt5(bid_m + sp_m, cfg_m["mt5_digits"])

    sig_m = pack_m["signal"]
    sl_m, tp1_m, tp3_m = pack_m["smart_sl"], pack_m["tp1"], pack_m["tp3"]
    if sig_m in ("BUY", "SELL") and sl_m is not None:
        sig_id = f"{sym_m}_{timeframe}_{risk_profile}_{account_mode}_{sig_m}_{epoch_10m}"
        status_est, r_est = "BREAK EVEN", 0.0
        if sig_m == "BUY":
            if bid_m <= sl_m:
                status_est, r_est = "SL HIT", -1.0
            elif tp3_m is not None and bid_m >= tp3_m:
                status_est, r_est = "TP HIT", risk_reward * 1.20
            elif tp1_m is not None and bid_m >= tp1_m:
                status_est, r_est = "TP1 HIT", risk_reward * 0.38
        else:
            if ask_m >= sl_m:
                status_est, r_est = "SL HIT", -1.0
            elif tp3_m is not None and ask_m <= tp3_m:
                status_est, r_est = "TP HIT", risk_reward * 1.20
            elif tp1_m is not None and ask_m <= tp1_m:
                status_est, r_est = "TP1 HIT", risk_reward * 0.38

        entry_obj = {
            "id": sig_id, "Epoch": now_epoch, "Timestamp": now_myt.strftime("%H:%M"),
            "Asset": sym_m, "TF": timeframe, "Risk": risk_profile, "Side": sig_m,
            "Strategy": pack_m["strategy"], "Status": status_est, "R_PnL": r_est,
        }
        if sig_id in by_id:
            prev_obj = log[by_id[sig_id]]
            if prev_obj.get("Status") not in ("SL HIT", "TP HIT"):
                log[by_id[sig_id]] = entry_obj
        else:
            log.append(entry_obj)
            by_id[sig_id] = len(log) - 1
        if k_m == asset_key:
            latest_logged_tag = f"{sig_m} #{epoch_10m % 1000}"

st.session_state["running_signal_log"] = log[-400:]
run_df = pd.DataFrame(st.session_state["running_signal_log"])

# --- 07: Performance ---
section_bar("07", "Performance", f"{asset_cfg['icon']} {mt5_symbol} · {latest_logged_tag}", now_epoch=now_epoch)
perf_window = st.segmented_control("Performance Window", ["TODAY", "YESTERDAY", "7 DAYS"], default="TODAY", key="perf_window_selector", width="stretch", label_visibility="collapsed") or "TODAY"

if run_df.empty or "Epoch" not in run_df.columns:
    view_df = pd.DataFrame()
else:
    today_start_ep = int(now_myt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    yday_start_ep = today_start_ep - 86400
    if perf_window == "TODAY":
        view_df = run_df[run_df["Epoch"] >= today_start_ep]
    elif perf_window == "YESTERDAY":
        view_df = run_df[(run_df["Epoch"] >= yday_start_ep) & (run_df["Epoch"] < today_start_ep)]
    else:
        view_df = run_df[run_df["Epoch"] >= now_epoch - 7 * 86400]

sub_m = view_df[view_df["Asset"] == mt5_symbol] if (not view_df.empty and "Asset" in view_df.columns) else pd.DataFrame()
sig_cnt = int(len(sub_m)) if len(sub_m) else 0
tp_hit_m = int(sub_m["Status"].isin(["TP HIT", "TP1 HIT"]).sum()) if sig_cnt else 0
sl_hit_m = int((sub_m["Status"] == "SL HIT").sum()) if sig_cnt else 0
be_m = int(sub_m["Status"].isin(["BREAK EVEN", "OPEN"]).sum()) if sig_cnt else 0
pips_m = float(sub_m["R_PnL"].sum()) * float(asset_cfg["pip_scale"]) if sig_cnt else 0.0
p_str = f"{pips_m:+.1f}" if pips_m != 0 else "0.0"
p_col = CP_TEAL if pips_m > 0 else (CP_RED if pips_m < 0 else "#cbd5e1")
has_closed = (tp_hit_m + sl_hit_m) > 0
wr_txt = f"{(tp_hit_m / (tp_hit_m + sl_hit_m) * 100.0):.0f}%" if has_closed else "—"

st.markdown(
    f"""
    <div class="cp-grid-6">
        <div class="cp-box" style="border-color:{CP_TEAL};"><div class="cp-box-k">PIPS</div><div class="cp-box-v" style="color:{p_col};">{p_str}</div></div>
        <div class="cp-box" style="border-color:{CP_YELLOW};"><div class="cp-box-k">WIN</div><div class="cp-box-v" style="color:{CP_YELLOW};">{wr_txt}</div></div>
        <div class="cp-box" style="border-color:{CP_BLUE};"><div class="cp-box-k">SIGNAL</div><div class="cp-box-v" style="color:{CP_BLUE};">{sig_cnt}</div></div>
        <div class="cp-box" style="border-color:{CP_GREEN};"><div class="cp-box-k">TP HIT</div><div class="cp-box-v" style="color:{CP_GREEN};">{tp_hit_m}</div></div>
        <div class="cp-box" style="border-color:{CP_RED};"><div class="cp-box-k">SL HIT</div><div class="cp-box-v" style="color:{CP_RED};">{sl_hit_m}</div></div>
        <div class="cp-box" style="border-color:{CP_CYAN};"><div class="cp-box-k">BREAK EVEN</div><div class="cp-box-v" style="color:{CP_CYAN};">{be_m}</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 08: Logo-Free Lite Canvas Live Chart ---
section_bar("08", "Chart", f"{mt5_symbol} · {timeframe.upper()} · {candle_model_now['model']}", now_epoch=now_epoch)
render_canvas_chart(df, mt5_digits)

# --- 09: Unified AI Summary (All Markets in One Section, No Pills, 1h-36h Forecast) ---
summary_items = build_market_summary_data(timeframe, risk_profile, account_mode, news_bias, epoch_5m)
section_bar("09", "AI Summary", target_epoch=next_sum_epoch, prefix="SYNC", now_epoch=now_epoch)

cards_html = []
for td in summary_items:
    acol = CP_TEAL if td["action"] == "BUY" else (CP_RED if td["action"] == "SELL" else CP_YELLOW)
    cards_html.append(
        f"<div class='cp-panel' style='border-left-color:{acol};'>"
        f"<div class='cp-panel-top'>"
        f"<span class='cp-panel-sym'>{td['icon']} {td['symbol']} · {td['price']}</span>"
        f"<span class='cp-panel-act' style='color:{acol};border-color:{acol};'>{td['action']}</span>"
        f"</div>"
        f"<div class='cp-panel-row'><b>Thoughts:</b> {td['thought']} Risk cap: {cal_guard['risk_mult']*100:.0f}% ({cal_guard['event']}).</div>"
        f"<div class='cp-panel-row'><b>Candle Reading:</b> {td['candle']} ({td['body_pct']}% body) — {td['candle_reading']}</div>"
        f"<div class='cp-panel-row'><b>1h–36h Forecast:</b> {td['forecast']} via <b>{td['strategy']}</b> (hit {td['hit_rate']}, {td['votes']}). Range: 1h ±{td['r1h']} · 12h ±{td['r12h']} · 36h ±{td['r36h']}.</div>"
        f"</div>"
    )
st.markdown(f"<div class='cp-sum-wrap'>{''.join(cards_html)}</div>", unsafe_allow_html=True)

# --- 10: AI Training Data Set + Economic Calendar Guard ---
section_bar("10", "AI Training Data Set", target_epoch=next_learn_epoch, prefix="LEARN", now_epoch=now_epoch)
pred_bias = "BUY EDGE" if ml_up_prob >= 0.54 else ("SELL EDGE" if ml_up_prob <= 0.46 else "NEUTRAL")
gate_lbl = "READY" if mtf_ready_pct >= 52.0 else "HOLD"
cal_lines = " · ".join(f"{e['day']} [{e['impact']}]" for e in ECON_CALENDAR_EVENTS)

st.markdown(
    f"""
    <div class="cp-train-grid">
        <div class="cp-train-box"><div class="cp-train-k">Study &amp; Gate</div><div class="cp-train-v" style="color:{CP_TEAL};">{FIXED_RELEARN_WINDOW} bars · {gate_lbl} {mtf_ready_pct:.0f}% · CV {cv_acc:.0f}%</div></div>
        <div class="cp-train-box"><div class="cp-train-k">Guarded Confidence</div><div class="cp-train-v" style="color:{CP_YELLOW};">{evolved_conf:.1f}% ({conf_delta:+.1f}%) · {pred_bias}</div></div>
        <div class="cp-train-box"><div class="cp-train-k">Skill &amp; Drivers</div><div class="cp-train-v">{mtf_skill} · {', '.join(top_indicators[:2])}</div></div>
        <div class="cp-train-box"><div class="cp-train-k">Shock Guard</div><div class="cp-train-v" style="color:{CP_RED if cal_guard['shock_flag'] else CP_CYAN};">{'ACTIVE' if cal_guard['shock_flag'] else 'STANDBY'} · {cal_guard['risk_mult']*100:.0f}% Cap</div></div>
    </div>
    <div class="cp-cal">
        <b style="color:{CP_YELLOW};">Calendar Watch (Dec 21–25):</b> {cal_guard['day']} {cal_guard['code']} — {cal_guard['event']}.<br>
        <span style="color:{CP_MUTED};">Week: {cal_lines}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Bottom Banner ---
st.markdown(
    f"<div class='cp-hdr'>"
    f"<div class='cp-brand'>J.A.T // <span style='color:{CP_YELLOW};'>AI Signal Terminal</span></div>"
    f"<span class='cp-ver'>{APP_VERSION}</span>"
    f"</div>",
    unsafe_allow_html=True,
)

if st.button("↻ REFRESH", key="floating_refresh_btn"):
    fetch_candles.clear()
    fetch_muar_weather.clear()
    learn_30m_matrix.clear()
    build_market_summary_data.clear()
    evaluate_10m_signal_pack.clear()
    st.rerun()
