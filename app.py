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

APP_VERSION = "v3.8-cp"
MYT = timezone(timedelta(hours=8))

FIXED_RELEARN_WINDOW = 160
SIGNAL_TTL = 600
LEARNING_TTL = 1800
SUMMARY_TTL = 300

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
        "icon": "🥇", "session_mode": "futures_cme", "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "mt5_symbol": "BTCUSD",
        "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "icon": "₿", "session_mode": "crypto_24_7", "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "mt5_symbol": "USOIL",
        "ws_stream": "", "ws_label": "REST",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "icon": "🛢️", "session_mode": "futures_cme", "base": 80.50, "crypto": False,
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
    if days > 0:
        return f"{days}d {hours:02d}h"
    h12 = hours % 12 or (12 if hours == 12 else 0)
    return f"{h12:02d}h {mins:02d}m"


def _fmt_12h(dt: datetime, include_day: bool = False) -> str:
    prefix = f"{dt.strftime('%a').upper()} " if include_day else ""
    return f"{prefix}{dt.strftime('%I:%M %p')}"


def get_market_session(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return CP_GREEN, "OPEN · 24/7", "LIVE"
    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return CP_GREEN, f"OPEN · {_fmt_12h(close_today)}", _fmt_remaining(close_today - now_myt)
        mon_open = day_start + timedelta(days=2, hours=7)
        return CP_RED, f"CLOSED · {_fmt_12h(mon_open, include_day=True)}", _fmt_remaining(mon_open - now_myt)
    if wd == 6:
        mon_open = day_start + timedelta(days=1, hours=7)
        return CP_RED, f"CLOSED · {_fmt_12h(mon_open, include_day=True)}", _fmt_remaining(mon_open - now_myt)
    if wd == 0 and now_myt < open_today:
        return CP_RED, f"CLOSED · {_fmt_12h(open_today)}", _fmt_remaining(open_today - now_myt)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return CP_YELLOW, f"CLOSED · {_fmt_12h(open_today)}", _fmt_remaining(open_today - now_myt)
    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return CP_GREEN, f"OPEN · {_fmt_12h(next_close)}", _fmt_remaining(next_close - now_myt)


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
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-size:13px; color:{CP_INK}; font-variant-numeric:tabular-nums; }}
        .feed {{
          background:linear-gradient(135deg, #0b101a 0%, #05070c 70%, #000000 100%);
          border-style:solid; border-width:1px 1px 1px 3px;
          border-color:rgba(0,240,255,0.24); border-left-color:{CP_TEAL};
          border-radius:4px; padding:10px 12px; transition:border-left-color 0.14s ease;
        }}
        .feed.is-up {{ border-left-color:{CP_TEAL}; }}
        .feed.is-dn {{ border-left-color:{CP_RED}; }}
        .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }}
        .sym {{ font-weight:700; color:{CP_CYAN}; }}
        .pline {{ display:flex; align-items:baseline; gap:8px; margin-top:3px; flex-wrap:wrap; }}
        .bid {{ font-weight:800; color:{CP_TEAL}; }}
        .feed.is-dn .bid {{ color:{CP_RED}; }}
        .delta {{ display:none; font-weight:700; }}
        .feed.is-up .delta {{ display:inline; color:{CP_TEAL}; }}
        .feed.is-dn .delta {{ display:inline; color:{CP_RED}; }}
        .cd {{ font-weight:700; color:{CP_YELLOW}; background:rgba(252,238,10,0.08); border:1px solid rgba(252,238,10,0.35); padding:2px 8px; border-radius:3px; white-space:nowrap; }}
        .bar {{ margin-top:8px; display:flex; align-items:center; gap:8px; background:rgba(0,0,0,0.65); border:1px solid rgba(255,255,255,0.09); padding:4px 8px; border-radius:3px; }}
        .blbl {{ font-weight:700; color:{CP_MUTED}; white-space:nowrap; }}
        .track {{ flex:1; height:5px; background:rgba(15,23,42,0.95); overflow:hidden; border-radius:2px; }}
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
    components.html(html, height=96)


def render_signal_banner(symbol, signal, confidence, strategy, issued_epoch_ms, accent):
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-size:13px; font-variant-numeric:tabular-nums; }}
        .sig {{
          display:flex; justify-content:space-between; align-items:center; gap:12px;
          background:linear-gradient(90deg, rgba(252,238,10,0.09) 0%, #070a10 55%, #030407 100%);
          border-style:solid; border-width:1px 1px 1px 4px;
          border-color:rgba(252,238,10,0.32); border-left-color:{accent};
          border-radius:4px; padding:18px 16px; min-height:92px; box-sizing:border-box;
        }}
        .sym {{ color:{CP_MUTED}; margin-bottom:2px; }}
        .dir {{
          font-family:'Orbitron',sans-serif; font-size:2.1rem; font-weight:900;
          letter-spacing:0.06em; color:{accent}; line-height:1.05;
        }}
        .r {{ text-align:right; min-width:0; }}
        .conf {{ font-weight:700; color:{accent}; line-height:1.35; }}
        .strat {{ color:{CP_INK}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:230px; line-height:1.35; }}
        .clk {{ color:{CP_MUTED}; line-height:1.35; }}
        .strip {{
          display:flex; justify-content:space-between; align-items:center;
          background:#05070c; border:1px solid rgba(0,240,255,0.18); border-radius:3px;
          padding:7px 14px; margin-top:6px; color:{CP_MUTED};
        }}
        .val {{ color:{CP_CYAN}; font-weight:700; }}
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
    components.html(html, height=152)


# --- Sidebar Controls ---
st.sidebar.header("Cyber Config")
news_weight = st.sidebar.slider("News (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox("Bias", [-0.35, 0.0, 0.35], index=1, format_func=lambda v: "-0.35" if v < 0 else ("+0.35" if v > 0 else "0.00"))
auto_refresh = st.sidebar.selectbox("Sync", ["Off", "30s", "1m", "5m"], index=1)

# --- Cyberpunk Global CSS (Uniform JetBrains Mono 13px except Section Titles, Market Status & Signal BUY/SELL/WAIT word) ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background:
                radial-gradient(ellipse 90% 26% at 50% 0%, rgba(0,240,255,0.10) 0%, rgba(252,238,10,0.04) 38%, rgba(0,0,0,0) 72%),
                linear-gradient(180deg, #06080f 0%, #020306 45%, #000000 100%) !important;
            color:{CP_INK}; font-family:'JetBrains Mono',monospace; font-size:13px;
            font-variant-numeric:tabular-nums; overflow-x:hidden;
        }}
        .block-container {{
            max-width:720px; width:100%;
            padding:0.9rem 0.75rem 4.8rem 0.75rem !important;
            overflow-x:hidden;
        }}
        [data-testid="stElementContainer"] {{ width:100% !important; margin-bottom:0.45rem !important; }}

        /* Moved down a bit more above Market Open/Closed bar */
        .cp-sess {{
            display:flex; justify-content:space-between; align-items:center; gap:8px;
            background:{CP_PANEL}; border-style:solid; border-width:1px 1px 1px 4px;
            border-color:rgba(0,240,255,0.28); border-left-color:{CP_GREEN};
            border-radius:4px; padding:12px 14px;
            font-family:'Orbitron',sans-serif; font-size:1.08rem; font-weight:900;
            margin:2.6rem 0 0.75rem 0;
        }}
        .cp-live {{ color:{CP_RED}; border:1px solid rgba(255,23,68,0.55); background:rgba(255,23,68,0.14); padding:2px 8px; border-radius:3px; font-size:0.74rem; font-weight:900; }}

        /* Excluded: Section Titles */
        .cp-sec {{
            display:flex; align-items:center; gap:7px; width:100%; min-width:0;
            margin:0.95rem 0 0.35rem 0; padding-bottom:3px;
            border-bottom:1px solid rgba(0,240,255,0.14);
        }}
        .cp-sec-code {{ font-family:'Orbitron',sans-serif; font-size:0.80rem; font-weight:800; color:{CP_CYAN}; }}
        .cp-sec-title {{ font-family:'Orbitron',sans-serif; font-size:0.88rem; font-weight:900; letter-spacing:0.06em; text-transform:uppercase; color:{CP_INK}; white-space:nowrap; }}
        .cp-sec-meta {{ margin-left:auto; font-family:'JetBrains Mono',monospace; font-size:13px; color:{CP_MUTED}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

        /* Signal Map 6 boxes */
        .cp-grid-6 {{
            display:grid; grid-template-columns:repeat(3, minmax(0, 1fr));
            gap:7px; width:100%; margin:0.25rem 0 0.65rem 0;
        }}
        @media (min-width:641px) {{ .cp-grid-6 {{ grid-template-columns:repeat(6, minmax(0, 1fr)); }} }}
        .cp-box {{ background:{CP_PANEL}; border:1px solid rgba(252,238,10,0.24); border-radius:4px; padding:7px 5px; text-align:center; min-width:0; }}
        .cp-box-k {{ font-size:13px; color:{CP_MUTED}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
        .cp-box-v {{ font-size:13px; font-weight:700; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

        .cp-sum-wrap {{ display:flex; flex-direction:column; gap:8px; width:100%; margin:0.25rem 0 0.65rem 0; }}
        .cp-panel {{
            background:linear-gradient(135deg, #0b101a 0%, #05070c 100%);
            border-style:solid; border-width:1px 1px 1px 3px;
            border-color:rgba(0,240,255,0.22); border-left-color:{CP_CYAN};
            border-radius:4px; padding:10px 12px; font-size:13px; line-height:1.52;
        }}
        .cp-panel-top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; padding-bottom:5px; margin-bottom:5px; border-bottom:1px solid rgba(255,255,255,0.08); }}
        .cp-panel-sym {{ font-size:13px; font-weight:800; color:{CP_YELLOW}; }}
        .cp-panel-act {{ font-size:13px; font-weight:800; padding:1px 8px; border:1px solid; border-radius:3px; white-space:nowrap; }}
        .cp-panel-row {{ margin-top:4px; word-break:break-word; }}
        .cp-panel-row b {{ color:{CP_CYAN}; }}

        .cp-train-grid {{
            display:grid; grid-template-columns:repeat(2, minmax(0, 1fr));
            gap:7px; margin:0.25rem 0 0.65rem 0;
        }}
        @media (max-width:560px) {{ .cp-train-grid {{ grid-template-columns:minmax(0, 1fr); }} }}
        .cp-train-box {{ background:{CP_PANEL}; border:1px solid rgba(252,238,10,0.22); border-radius:4px; padding:8px 10px; min-width:0; }}
        .cp-train-k {{ font-size:13px; color:{CP_MUTED}; }}
        .cp-train-v {{ font-size:13px; font-weight:700; color:{CP_INK}; margin-top:2px; word-break:break-word; }}

        .cp-hdr {{
            display:flex; justify-content:space-between; align-items:center; gap:8px;
            background:linear-gradient(90deg, #0b101a 0%, #05070c 100%);
            border-style:solid; border-width:1px 1px 1px 3px;
            border-color:rgba(252,238,10,0.35); border-left-color:{CP_YELLOW};
            border-radius:4px; padding:10px 13px; margin-top:0.8rem;
        }}
        .cp-brand {{ font-size:13px; font-weight:800; }}
        .cp-ver {{ font-size:13px; font-weight:700; color:{CP_CYAN}; border:1px solid rgba(0,240,255,0.35); padding:2px 8px; border-radius:3px; white-space:nowrap; }}

        div[data-testid="stSegmentedControl"] > div {{ gap:6px !important; flex-wrap:wrap !important; }}
        div[data-testid="stSegmentedControl"] button {{
            border-radius:4px !important; font-family:'JetBrains Mono',monospace !important;
            font-size:13px !important; background:{CP_PANEL} !important;
            border:1px solid rgba(0,240,255,0.26) !important; padding:0.35rem 0.45rem !important;
            min-width:0 !important; margin:0 !important;
        }}
        div[data-testid="stSegmentedControl"] button * {{ font-family:'JetBrains Mono',monospace !important; font-size:13px !important; }}
        div[data-testid="stSegmentedControl"] button:hover {{ border-color:{CP_YELLOW} !important; }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
        div[data-testid="stSegmentedControl"] button[data-selected="true"] {{
            background:{CP_YELLOW} !important; border:1px solid {CP_YELLOW} !important; color:#05070c !important; font-weight:800 !important;
        }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
        div[data-testid="stSegmentedControl"] button[data-selected="true"] * {{ color:#05070c !important; }}

        .st-key-floating_refresh_btn {{
            position:fixed
