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

APP_VERSION = "v2.27-br"
MYT = timezone(timedelta(hours=8))

SIGNAL_TTL = 600
SUMMARY_TTL = 300
LEARNING_TTL = 1800
DAY_TTL = 86400
STUDY_BARS = 160

MUAR_LAT = 2.0442
MUAR_LON = 102.5689

BR_AMBER = "#ff9f1c"
BR_TEAL = "#2dd4bf"
BR_TP = "#00e5a0"
BR_SL = "#ff2a6d"

st.set_page_config(
    page_title=f"TYRELL // Ai Signal · {APP_VERSION}",
    page_icon="◈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

ASSETS = {
    "GOLD": {
        "icon": "◈", "mt5_symbol": "XAUUSD", "ticker": "GC=F",
        "ws_stream": "paxgusdt@bookTicker", "ws_label": "PAXG",
        "digits": 2, "point": 0.01, "spread_pts": 33,
        "session": "futures_cme", "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "icon": "₿", "mt5_symbol": "BTCUSD", "ticker": "BTC-USD",
        "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "digits": 2, "point": 0.01, "spread_pts": 2976,
        "session": "crypto_24_7", "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "icon": "◫", "mt5_symbol": "USOIL", "ticker": "CL=F",
        "ws_stream": "", "ws_label": "REST",
        "digits": 2, "point": 0.01, "spread_pts": 5,
        "session": "futures_cme", "base": 71.40, "crypto": False,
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

STRATEGIES = [
    "EMA Stack + Pullback",
    "BB Squeeze Breakout",
    "RSI Mean Reversion",
    "ADX + MACD Trend",
    "Stoch/CCI Reversal",
    "Donchian Breakout",
    "Scalp Micro-Sweep",
    "Scalp VWAP/EMA Snap",
]

IND_COLS = [
    "EMA_Spread", "EMA_200_Dist", "RSI", "MACD_Hist", "BB_PctB",
    "BB_Width", "ADX", "Stoch_K", "CCI", "OBV_Slope", "Pattern_Score",
]


def fmt_px(val: float, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}"


def _rem_label(delta: timedelta) -> str:
    mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(mins, 1440)
    hrs, m = divmod(rem, 60)
    return f"{days}d {hrs}h" if days else f"{hrs}h {m}m"


def market_session(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return BR_TP, "OPEN · 24/7", "LIVE"
    wd = now_myt.weekday()
    day0 = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_t = day0 + timedelta(hours=7)
    close_t = day0 + timedelta(hours=6)
    if wd == 5:
        if now_myt < close_t:
            return BR_TP, "OPEN · 06:00 AM", _rem_label(close_t - now_myt)
        return BR_SL, "CLOSED · MON 07:00 AM", _rem_label(day0 + timedelta(days=2, hours=7) - now_myt)
    if wd == 6:
        return BR_SL, "CLOSED · MON 07:00 AM", _rem_label(day0 + timedelta(days=1, hours=7) - now_myt)
    if wd == 0 and now_myt < open_t:
        return BR_SL, "CLOSED · 07:00 AM", _rem_label(open_t - now_myt)
    if 1 <= wd <= 4 and close_t <= now_myt < open_t:
        return BR_AMBER, "CLOSED · 07:00 AM", _rem_label(open_t - now_myt)
    next_close = close_t if now_myt < close_t else (day0 + timedelta(days=1, hours=6))
    return BR_TP, "OPEN · 06:00 AM", _rem_label(next_close - now_myt)


def sec_hdr(code: str, title: str, meta: str = "", target_epoch: int | None = None, prefix: str = ""):
    if target_epoch is not None:
        meta_html = f"<span class='br-meta' data-target='{target_epoch}' data-prefix='{prefix}'>{prefix} --:--</span>"
    else:
        meta_html = f"<span class='br-meta'>{meta}</span>" if meta else ""
    st.markdown(
        f"<div class='br-sec'><span class='br-code'>{code}</span><span class='br-title'>{title}</span>{meta_html}</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=900, show_spinner=False)
def fetch_weather() -> tuple[str, str]:
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": MUAR_LAT, "longitude": MUAR_LON,
                "current": "temperature_2m,weather_code", "timezone": "Asia/Kuala_Lumpur",
            },
            timeout=4,
        )
        r.raise_for_status()
        cur = r.json().get("current", {})
        temp = cur.get("temperature_2m")
        code = int(cur.get("weather_code", 0))
        wx_map = {
            0: ("☀", "CLEAR"), 1: ("⛅", "CLOUD"), 2: ("⛅", "CLOUD"), 3: ("⛅", "CLOUD"),
            45: ("🌫", "SMOG"), 48: ("🌫", "SMOG"),
            51: ("🌧", "ACID RAIN"), 53: ("🌧", "RAIN"), 55: ("🌧", "RAIN"),
            61: ("🌧", "RAIN"), 63: ("🌧", "RAIN"), 65: ("🌧", "RAIN"),
            80: ("🌧", "RAIN"), 81: ("🌧", "RAIN"), 82: ("🌧", "RAIN"),
            95: ("⛈", "STORM"), 96: ("⛈", "STORM"), 99: ("⛈", "STORM"),
        }
        icon, cond = wx_map.get(code, ("☁", "OVERCAST"))
        t_str = f"{float(temp):.0f}°C" if temp is not None else "—"
        return f"{icon} MUAR SECTOR {t_str}", cond
    except Exception:
        return "☁ MUAR SECTOR —", "OVERCAST"


def render_top_bar(wx_label: str, wx_cond: str):
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Rajdhani:wght@700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .bar {{
          display:flex; justify-content:space-between; align-items:center; gap:8px;
          background:#0b111c; border-left:3px solid {BR_AMBER};
          border-top:1px solid rgba(255,159,28,0.28); border-right:1px solid rgba(45,212,191,0.18); border-bottom:1px solid rgba(255,159,28,0.22);
          clip-path:polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
          padding:5px 10px; color:#dce6f2;
        }}
        .l {{ display:flex; align-items:center; gap:6px; font-size:0.65rem; font-weight:700; white-space:nowrap; }}
        .tag {{ font-size:0.52rem; color:{BR_TEAL}; border:1px solid rgba(45,212,191,0.32); padding:1px 5px; }}
        .clk {{ font-family:'Rajdhani',sans-serif; font-size:0.86rem; font-weight:700; color:{BR_AMBER}; letter-spacing:0.06em; }}
      </style>
    </head><body>
      <div class="bar">
        <div class="l"><span>{wx_label}</span><span class="tag">{wx_cond}</span></div>
        <div id="clk" class="clk">12:00:00 AM</div>
      </div>
      <script>
        function tick(){{
          document.getElementById('clk').textContent = new Date().toLocaleTimeString('en-US', {{
            timeZone:'Asia/Kuala_Lumpur', hour:'2-digit', minute:'2-digit', second:'2-digit', hour12:true
          }});
        }}
        tick(); setInterval(tick, 1000);
      </script>
    </body></html>
    """
    components.html(html, height=36)


def fetch_seed_bid(key: str, fallback: float) -> tuple[float, str]:
    cfg = ASSETS[key]
    digits = cfg["digits"]
    try:
        sym = "PAXGUSDT" if key == "GOLD" else ("BTCUSDT" if key == "BITCOIN" else "")
        if sym:
            r = requests.get(
                "https://api.binance.com/api/v3/ticker/bookTicker",
                params={"symbol": sym, "t": int(time.time() * 1000)}, timeout=3,
            )
            r.raise_for_status()
            return round(float(r.json()["bidPrice"]), digits), cfg["ws_label"]
    except Exception:
        pass
    return fallback, cfg["ws_label"] or "LIVE"


def render_live_feed(seed_bid, symbol, ws_stream, digits, tf, bar_secs, src_tag):
    seed_str = fmt_px(seed_bid, digits)
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:#e2eaf4; font-variant-numeric:tabular-nums; }}
        .box {{
          background:linear-gradient(120deg, rgba(255,159,28,0.08) 0%, #0b111c 38%, #070b13 100%);
          border-left:3px solid {BR_AMBER}; border-top:1px solid rgba(255,159,28,0.24);
          border-right:1px solid rgba(45,212,191,0.16); border-bottom:1px solid rgba(255,159,28,0.18);
          clip-path:polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 8px 100%, 0 calc(100% - 8px));
          padding:7px 11px;
        }}
        .row {{ display:flex; justify-content:space-between; align-items:baseline; gap:8px; }}
        .lbl {{ font-size:0.52rem; color:#7e92ad; letter-spacing:0.1em; font-weight:700; }}
        .bid {{ font-size:1.48rem; font-weight:700; line-height:1.06; color:#f1f5f9; }}
        .delta {{ font-size:0.68rem; font-weight:700; }}
        .cd {{ font-size:0.62rem; font-weight:700; color:#05100d; background:{BR_TEAL}; padding:2px 6px; }}
        .bar {{ margin-top:5px; display:flex; align-items:center; gap:7px; font-size:0.54rem; color:#7e92ad; }}
        .track {{ flex:1; height:2px; background:rgba(255,159,28,0.16); overflow:hidden; }}
        .fill {{ height:100%; width:0%; background:{BR_AMBER}; transition:width 0.3s linear; }}
      </style>
    </head><body>
      <div class="box">
        <div class="row">
          <div>
            <div class="lbl">{symbol} · {src_tag}</div>
            <div style="display:flex; align-items:baseline; gap:7px; margin-top:1px;">
              <span id="bid_val" class="bid">{seed_str}</span>
              <span id="bid_delta" class="delta" style="color:#7e92ad;">•</span>
            </div>
          </div>
          <span id="cd_txt" class="cd">00:00</span>
        </div>
        <div class="bar">
          <span>{tf.upper()}</span>
          <div class="track"><div id="bar" class="fill"></div></div>
        </div>
      </div>
      <script>
        const digits={digits}, barSec={bar_secs}, wsStream="{ws_stream}";
        let lastBid=parseFloat("{seed_str}");
        const bidEl=document.getElementById("bid_val"), deltaEl=document.getElementById("bid_delta");
        function applyBid(nextBid){{
          if(!Number.isFinite(nextBid)) return;
          const diff=nextBid-lastBid; bidEl.textContent=nextBid.toFixed(digits);
          if(diff>0){{ bidEl.style.color="{BR_TP}"; deltaEl.style.color="{BR_TP}"; deltaEl.textContent="▲ +"+Math.abs(diff).toFixed(digits); }}
          else if(diff<0){{ bidEl.style.color="{BR_SL}"; deltaEl.style.color="{BR_SL}"; deltaEl.textContent="▼ -"+Math.abs(diff).toFixed(digits); }}
          lastBid=nextBid;
        }}
        function tickBar(){{
          const now=Math.floor(Date.now()/1000), el=now%barSec, rem=barSec-el;
          document.getElementById("bar").style.width=Math.min(100,(el/barSec)*100).toFixed(1)+"%";
          const h=Math.floor(rem/3600), m=Math.floor((rem%3600)/60), s=rem%60;
          document.getElementById("cd_txt").textContent=h>0
            ? String(h).padStart(2,'0')+":"+String(m).padStart(2,'0')+":"+String(s).padStart(2,'0')
            : String(m).padStart(2,'0')+":"+String(s).padStart(2,'0');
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
    components.html(html, height=82)


def render_signal_card(symbol, signal, confidence, strategy, issued_ms, color):
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Rajdhani:wght@700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .sig {{
          display:flex; justify-content:space-between; align-items:center; gap:8px;
          background:#0b111c; border-left:3px solid {color};
          border-top:1px solid rgba(255,159,28,0.28); border-right:1px solid rgba(45,212,191,0.16); border-bottom:1px solid rgba(255,159,28,0.2);
          padding:6px 10px;
          clip-path:polygon(0 0, 100% 0, 100% calc(100% - 8px), calc(100% - 8px) 100%, 0 100%);
        }}
        .sym {{ font-size:0.52rem; color:#7e92ad; }}
        .dir {{ font-family:'Rajdhani',sans-serif; font-size:1.35rem; font-weight:700; color:{color}; line-height:1.05; letter-spacing:0.06em; }}
        .r {{ text-align:right; }}
        .conf {{ font-size:0.7rem; font-weight:700; color:{color}; }}
        .strat {{ font-size:0.54rem; color:#dce6f2; }}
        .clk {{ font-size:0.51rem; color:#7e92ad; }}
        .strip {{
          display:flex; justify-content:space-between; align-items:center;
          background:#080d16; border-left:2px solid {BR_TEAL};
          border-top:1px solid rgba(45,212,191,0.16); border-right:1px solid rgba(255,159,28,0.12); border-bottom:1px solid rgba(45,212,191,0.14);
          padding:3px 9px; margin-top:2px; font-size:0.54rem; color:#7e92ad;
        }}
        .val {{ color:{BR_TEAL}; font-weight:700; letter-spacing:0.05em; }}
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
      <div class="strip"><span>SIGNAL UPTIME (10M CYCLE)</span><span id="sig_t" class="val">00:00:00</span></div>
      <script>
        const issuedMs={issued_ms};
        function up(){{
          document.getElementById('sig_clk').textContent=new Date().toLocaleTimeString('en-US',{{
            timeZone:'Asia/Kuala_Lumpur',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:true
          }});
          const sec=Math.max(0,Math.min(600,Math.floor((Date.now()-issuedMs)/1000)));
          const h=Math.floor(sec/3600),m=Math.floor((sec%3600)/60),s=sec%60;
          const p=(n)=>String(n).padStart(2,'0');
          document.getElementById('sig_t').textContent=`${{p(h)}}:${{p(m)}}:${{p(s)}}`;
        }}
        up(); setInterval(up,1000);
      </script>
    </body></html>
    """
    components.html(html, height=82)


# --- Sidebar (Dark-only, no theme picker) ---
st.sidebar.header("Config")
news_weight = st.sidebar.slider("News (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "Bias", [-0.35, 0.0, 0.35], index=1,
    format_func=lambda v: "-0.35" if v < 0 else ("+0.35" if v > 0 else "0.00"),
)
auto_refresh = st.sidebar.selectbox("Sync", ["Off", "30s", "1m", "5m"], index=1)
run_every_val = None if auto_refresh == "Off" else auto_refresh

# --- Blade Runner Dark-Only Stylesheet ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Rajdhani:wght@600;700&display=swap" rel="stylesheet">
    <style>
        .stApp {{
            --br-bg: radial-gradient(circle at 12% 0%, rgba(255,159,28,0.08) 0%, transparent 42%),
                     radial-gradient(circle at 90% 100%, rgba(45,212,191,0.06) 0%, transparent 45%),
                     linear-gradient(180deg, #06090f 0%, #030508 100%);
            --br-panel: #0b111c;
            --br-ink: #e2eaf4;
            --br-muted: #7e92ad;
            --br-line: rgba(255,159,28,0.20);
            background: var(--br-bg);
            color: var(--br-ink);
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }}
        .block-container {{ max-width: 660px; padding: 0.3rem 0.5rem 3.2rem 0.5rem; }}
        .br-sess {{
            display:flex; justify-content:space-between; align-items:center;
            background:var(--br-panel); border-left:3px solid {BR_AMBER};
            border-top:1px solid var(--br-line); border-right:1px solid rgba(45,212,191,0.14); border-bottom:1px solid var(--br-line);
            padding:5px 10px; margin:2px 0 4px 0;
            font-family:'Rajdhani',sans-serif; font-size:0.82rem; font-weight:700; letter-spacing:0.06em;
        }}
        .br-sec {{ display:flex; align-items:center; gap:6px; margin:6px 0 2px 0; width:100%; }}
        .br-code {{ font-size:0.53rem; font-weight:700; color:{BR_AMBER}; flex:0 0 auto; }}
        .br-title {{ font-family:'Rajdhani',sans-serif; font-size:0.72rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase; flex:0 0 auto; }}
        .br-meta {{ margin-left:auto; font-size:0.52rem; color:var(--br-muted); white-space:nowrap; }}
        .br-levels {{ display:grid; grid-template-columns:repeat(6,1fr); gap:2px; margin:2px 0 3px 0; }}
        @media (max-width:640px) {{ .br-levels {{ grid-template-columns:repeat(3,1fr); }} }}
        .br-lvl {{ background:var(--br-panel); border:1px solid var(--br-line); padding:3px 2px; text-align:center; }}
        .br-lvl-g {{ border-color:{BR_AMBER}; }}
        .br-lvl-e {{ border-color:{BR_TEAL}; background:rgba(45,212,191,0.08); }}
        .br-lvl-sl {{ border-color:rgba(255,42,109,0.4); }}
        .br-lvl-tp {{ border-color:rgba(0,229,160,0.35); }}
        .br-lvl-k {{ font-size:0.47rem; color:var(--br-muted); }}
        .br-lvl-v {{ font-size:0.74rem; font-weight:700; margin-top:1px; }}
        .br-today {{ display:grid; grid-template-columns:repeat(4,1fr); gap:2px; margin:2px 0 3px 0; }}
        .br-tbox {{ background:var(--br-panel); border:1px solid var(--br-line); padding:4px; text-align:center; }}
        .br-tk {{ font-size:0.48rem; color:var(--br-muted); }}
        .br-tv {{ font-size:0.78rem; font-weight:700; margin-top:1px; }}
        .br-wk {{ display:grid; grid-template-columns:repeat(7,1fr); gap:2px; margin:2px 0 3px 0; }}
        @media (max-width:600px) {{ .br-wk {{ grid-template-columns:repeat(4,1fr); }} }}
        .br-wbox {{ background:var(--br-panel); border:1px solid var(--br-line); padding:4px 2px; text-align:center; }}
        .br-wtoday {{ border-color:{BR_AMBER}; background:rgba(255,159,28,0.09); }}
        .br-wd {{ font-size:0.48rem; color:var(--br-muted); }}
        .br-wv {{ font-size:0.66rem; font-weight:700; margin-top:1px; }}
        .br-wsub {{ font-size:0.45rem; color:var(--br-muted); }}
        .br-sum {{
            background:var(--br-panel); border-left:3px solid {BR_AMBER};
            border-top:1px solid var(--br-line); border-right:1px solid rgba(45,212,191,0.14); border-bottom:1px solid var(--br-line);
            padding:6px 8px; margin:2px 0 3px 0; font-size:0.64rem; line-height:1.35;
        }}
        .br-sum-meta {{ font-size:0.53rem; font-weight:700; color:{BR_AMBER}; margin-bottom:2px; }}
        .br-sum-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:2px; margin:4px 0; font-size:0.52rem; }}
        @media (max-width:560px) {{ .br-sum-grid {{ grid-template-columns:repeat(2,1fr); }} }}
        .br-scell {{ background:rgba(255,255,255,0.02); border:1px solid var(--br-line); padding:3px 5px; }}
        .br-sk {{ color:var(--br-muted); font-size:0.45rem; }}
        .br-sv {{ font-weight:700; }}
        .br-rec {{ margin-top:3px; padding-top:3px; border-top:1px solid var(--br-line); font-size:0.54rem; color:{BR_TEAL}; }}
        .br-train {{ display:grid; grid-template-columns:repeat(2,1fr); gap:2px; margin:2px 0 4px 0; }}
        @media (max-width:560px) {{ .br-train {{ grid-template-columns:1fr; }} }}
        .br-tcard {{ background:var(--br-panel); border:1px solid var(--br-line); padding:4px 6px; }}
        .br-tck {{ font-size:0.47rem; color:var(--br-muted); text-transform:uppercase; }}
        .br-tcv {{ font-size:0.64rem; font-weight:700; margin-top:1px; }}
        .br-hdr {{
            display:flex; justify-content:space-between; align-items:center;
            background:linear-gradient(90deg, rgba(255,159,28,0.14) 0%, var(--br-panel) 45%, var(--br-panel) 100%);
            border-left:3px solid {BR_AMBER}; border-top:1px solid rgba(255,159,28,0.32); border-bottom:2px solid {BR_AMBER};
            padding:7px 10px; margin-top:8px;
            clip-path:polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 8px 100%, 0 calc(100% - 8px));
        }}
        .br-brand {{ font-family:'Rajdhani',sans-serif; font-size:0.9rem; font-weight:700; letter-spacing:0.12em; }}
        .br-ver {{ font-size:0.53rem; font-weight:700; color:{BR_TEAL}; border:1px solid rgba(45,212,191,0.32); padding:1px 6px; }}
        div[data-testid="stSegmentedControl"] button {{
            border-radius:0 !important; font-size:0.6rem !important;
            border-color:var(--br-line) !important; padding:0.14rem 0.28rem !important; min-height:1.8rem !important;
        }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
            background:{BR_AMBER} !important; border:1px solid {BR_AMBER} !important; color:#06090f !important; font-weight:700 !important;
        }}
        .st-key-floating_refresh_btn {{ position:fixed; bottom:12px; left:12px; z-index:9999; width:auto !important; }}
        .st-key-floating_refresh_btn button {{
            width:auto !important; padding:5px 11px !important; border-radius:0 !important;
            background:{BR_AMBER} !important; color:#06090f !important; border:1px solid {BR_AMBER} !important;
            font-family:'Rajdhani',sans-serif !important; font-size:0.72rem !important; font-weight:700 !important; letter-spacing:0.08em !important;
            clip-path:polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%);
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=25, show_spinner=False)
def fetch_candles(key: str, tf: str) -> tuple[pd.DataFrame, str]:
    cfg = ASSETS[key]
    interval, rng, _ = TF_CFG[tf]
    rows, src = [], cfg["ws_label"] or "LIVE"
    try:
        if cfg["crypto"]:
            r = requests.get(
                "https://api.binance.com/api/v3/klines",
                params={"symbol": "BTCUSDT", "interval": tf, "limit": 240}, timeout=6,
            )
            r.raise_for_status()
            rows = [{"Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]), "Close": float(x[4]), "Vol": float(x[5])} for x in r.json()]
            src = "BINANCE"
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
            src = "YAHOO"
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
    df = pd.DataFrame(rows[-240:])
    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col].astype(float).round(cfg["digits"])
    return df, src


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

    up, dn = d["High"].diff(), -d["Low"].diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr_s = d["ATR"].replace(0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=d.index).rolling(14).mean() / atr_s
    mdi = 100.0 * pd.Series(mdm, index=d.index).rolling(14).mean() / atr_s
    d["ADX"] = ((100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0.0)).rolling(14).mean().fillna(20.0)

    lo14, hi14 = d["Low"].rolling(14).min().bfill(), d["High"].rolling(14).max().bfill()
    d["Stoch_K"] = (100.0 * (d["Close"] - lo14) / (hi14 - lo14).replace(0, np.nan)).clip(0.0, 100.0).fillna(50.0)

    tp = (d["High"] + d["Low"] + d["Close"]) / 3.0
    tp_sma = tp.rolling(20).mean().bfill()
    tp_mad = (tp - tp_sma).abs().rolling(20).mean().bfill().replace(0, np.nan)
    d["CCI"] = ((tp - tp_sma) / (0.015 * tp_mad)).clip(-250.0, 250.0).fillna(0.0)

    obv = (np.sign(d["Close"].diff().fillna(0.0)) * d["Vol"].fillna(1.0)).cumsum()
    d["OBV_Slope"] = obv.diff(5).fillna(0.0)

    body = (d["Close"] - d["Open"]).abs()
    rng = (d["High"] - d["Low"]).replace(0, np.nan)
    b_pin = ((d["Close"] > d["Open"]) & ((d["Open"] - d["Low"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    s_pin = ((d["Close"] < d["Open"]) & ((d["High"] - d["Open"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    b_eng = ((d["Close"] > d["Open"]) & (d["Close"].shift(1) < d["Open"].shift(1)) & (d["Close"] >= d["Open"].shift(1)) & (d["Open"] <= d["Close"].shift(1))).astype(float)
    s_eng = ((d["Close"] < d["Open"]) & (d["Close"].shift(1) > d["Open"].shift(1)) & (d["Close"] <= d["Open"].shift(1)) & (d["Open"] >= d["Close"].shift(1))).astype(float)
    d["Pattern_Score"] = (b_pin + b_eng - s_pin - s_eng).fillna(0.0)
    return d


def _strategy_bias(df: pd.DataFrame, strat: str) -> np.ndarray:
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


@st.cache_data(ttl=LEARNING_TTL, show_spinner=False)
def learn_matrix(active_key: str, tf: str, risk_key: str, news_bias_val: float, epoch_30m: int):
    best_map, mtf_biases = {}, []
    for k, cfg_k in ASSETS.items():
        spread_px = cfg_k["spread_pts"] * cfg_k["point"]
        for tf_s in TIMEFRAMES:
            c_s, _ = fetch_candles(k, tf_s)
            d_s = compute_indicators(c_s)
            if k == active_key:
                mtf_biases.append(float(np.sign(float(d_s["EMA_Spread"].iloc[-1]) + 0.002 * (float(d_s["RSI"].iloc[-1]) - 50.0) / 50.0)))
            for rk, rp in RISK_PRESETS.items():
                h_r, m_r = rp["horizon"], rp["atr_mult"]
                atr_s = d_s["ATR"].replace(0, np.nan)
                fwd_r = ((d_s["Close"].shift(-h_r) - d_s["Close"]).abs() - spread_px) / (atr_s * m_r)
                fwd_d = (d_s["Close"].shift(-h_r) - d_s["Close"]) / (atr_s * m_r)
                pool = [s for s in STRATEGIES if s.startswith("Scalp")] + STRATEGIES if rk == "Scalper" else STRATEGIES
                win_s = d_s.tail(STUDY_BARS)
                fwd_ret = (win_s["Close"].shift(-h_r) - win_s["Close"]) / win_s["Close"].replace(0, np.nan)
                corrs = {}
                for col in IND_COLS:
                    ser = win_s[col].astype(float)
                    med, mad = float(ser.median()), float((ser - ser.median()).abs().median())
                    vote = np.tanh(((ser - med) / (mad * 1.4826 + 1e-9)).clip(-3.0, 3.0).to_numpy(float))
                    c_val = float(np.corrcoef(vote[:-h_r], fwd_ret.iloc[:-h_r].fillna(0.0).to_numpy(float))[0, 1]) if len(win_s) > 25 else 0.0
                    corrs[col] = abs(c_val) if np.isfinite(c_val) else 0.0
                best_ind = max(corrs, key=corrs.get)
                for am in ("USD $", "USC ¢"):
                    is_cent = "USC" in am
                    scored = []
                    for s in pool:
                        sig = _strategy_bias(d_s, s)[:-h_r]
                        r_k = sig * fwd_d.iloc[:-h_r].to_numpy(float)
                        e_k = np.abs(sig) * fwd_r.iloc[:-h_r].to_numpy(float)
                        mask = np.isfinite(r_k) & np.isfinite(e_k)
                        r_k, e_k = r_k[mask], e_k[mask]
                        if len(r_k) > 0:
                            sc = float(np.mean(r_k) + 0.12 * np.mean(e_k) + 0.15 * float(np.mean(sig != 0)) - (0.14 if is_cent else 0.05) * float(np.std(r_k)))
                            scored.append((s, sc, float(np.mean(r_k >= 0.35)) * 100.0))
                    scored.sort(key=lambda x: x[1], reverse=True)
                    top_s, _, top_hit = scored[0] if scored else (pool[0], 0.0, 50.0)
                    best_map[(k, tf_s, rk, am)] = (top_s, top_hit, best_ind)

    _, best_hit, best_ind = best_map.get((active_key, tf, risk_key, "USD $"), (STRATEGIES[0], 50.0, "EMA_Spread"))
    c_act, _ = fetch_candles(active_key, tf)
    df = compute_indicators(c_act)
    win = df.tail(STUDY_BARS).copy()
    horizon = RISK_PRESETS[risk_key]["horizon"]
    fwd_ret = (win["Close"].shift(-horizon) - win["Close"]) / win["Close"].replace(0, np.nan)
    weights, votes = {}, []
    for col in IND_COLS:
        ser = win[col].astype(float)
        med, mad = float(ser.median()), float((ser - ser.median()).abs().median())
        vote = np.tanh(((ser - med) / (mad * 1.4826 + 1e-9)).clip(-3.0, 3.0).to_numpy(float))
        c_val = float(np.corrcoef(vote[:-horizon], fwd_ret.iloc[:-horizon].fillna(0.0).to_numpy(float))[0, 1]) if len(win) > 25 else 0.0
        w_col = max(0.15, (abs(c_val) if np.isfinite(c_val) else 0.0) + 0.35)
        weights[col] = w_col
        votes.append(w_col * vote[-1])

    ind_prob = float(np.clip(0.5 + 0.34 * np.tanh(sum(votes) / (sum(weights.values()) or 1.0)), 0.06, 0.94))
    top_inds = [k for k, _ in sorted(weights.items(), key=lambda x: x[1], reverse=True)[:3]]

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
        y = (win["Close"].shift(-horizon) > win["Close"]).astype(int)
        X_tr, y_tr = feat.iloc[:-horizon], y.iloc[:-horizon]
        if len(X_tr) >= 60 and y_tr.nunique() == 2:
            sp = int(len(X_tr) * 0.75)
            rf = RandomForestClassifier(n_estimators=80, max_depth=5, random_state=42, n_jobs=1).fit(X_tr.iloc[:sp], y_tr.iloc[:sp])
            hgb = HistGradientBoostingClassifier(max_iter=70, max_depth=3, random_state=42).fit(X_tr.iloc[:sp], y_tr.iloc[:sp])
            vp = 0.5 * rf.predict_proba(X_tr.iloc[sp:])[:, 1] + 0.5 * hgb.predict_proba(X_tr.iloc[sp:])[:, 1]
            cv_acc = float(np.mean((vp >= 0.5).astype(int) == y_tr.iloc[sp:].values)) * 100.0
            rf_f = RandomForestClassifier(n_estimators=80, max_depth=5, random_state=42, n_jobs=1).fit(X_tr, y_tr)
            hgb_f = HistGradientBoostingClassifier(max_iter=70, max_depth=3, random_state=42).fit(X_tr, y_tr)
            mp = 0.5 * float(rf_f.predict_proba(feat.iloc[[-1]])[0][1]) + 0.5 * float(hgb_f.predict_proba(feat.iloc[[-1]])[0][1])
            ml_up = 0.58 * mp + 0.42 * ind_prob
    except Exception:
        pass

    mtf_align = float(np.mean(mtf_biases)) if mtf_biases else 0.0
    news_align = float(np.clip(news_bias_val / 0.35, -1.0, 1.0)) if news_bias_val else 0.0
    adx_bonus = float(np.clip((float(df["ADX"].iloc[-1]) - 18.0) * 0.35, 0.0, 10.0))
    golden = float(np.clip(50.0 + abs(ml_up - 0.5) * 82.0 + (best_hit - 50.0) * 0.45 + mtf_align * 8.0 + news_align * 6.0 + adx_bonus, 35.0, 99.0))
    return best_map, ml_up, cv_acc, golden, top_inds, mtf_align, best_ind


@st.cache_data(ttl=SIGNAL_TTL, show_spinner=False)
def evaluate_10m_signal(asset_key, tf, risk_key, strategy, ml_up, mtf_align, news_w, news_b, epoch_10m):
    cfg = ASSETS[asset_key]
    digits, pt = cfg["digits"], cfg["point"]
    spread_px = cfg["spread_pts"] * pt
    rp = RISK_PRESETS[risk_key]

    c_now, _ = fetch_candles(asset_key, tf)
    d = compute_indicators(c_now)
    last = d.iloc[-1]
    bid = round(float(last["Close"]), digits)
    ask = round(bid + spread_px, digits)
    atr = float(last["ATR"])
    sw_hi, sw_lo = float(last["Swing_High"]), float(last["Swing_Low"])
    adx = float(last["ADX"])
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])

    chart_sc = 0.0
    if e9 > e21 > e50:
        chart_sc += 0.08
    elif e9 < e21 < e50:
        chart_sc -= 0.08
    chart_sc += 0.03 if float(last["RSI"]) > 52 else (-0.03 if float(last["RSI"]) < 48 else 0.0)
    chart_sc += 0.03 if float(last["MACD_Hist"]) > 0 else (-0.03 if float(last["MACD_Hist"]) < 0 else 0.0)
    chart_sc += 0.02 if float(last["CCI"]) > 30 else (-0.02 if float(last["CCI"]) < -30 else 0.0)
    chart_sc += 0.02 if float(last["OBV_Slope"]) > 0 else (-0.02 if float(last["OBV_Slope"]) < 0 else 0.0)
    chart_sc += 0.03 * np.sign(float(last["Pattern_Score"])) if float(last["Pattern_Score"]) != 0 else 0.0

    bias = int(_strategy_bias(d, strategy)[-1])
    w = news_w / 100.0
    comb = float(np.clip((1.0 - w) * ml_up + w * ((news_b + 1.0) / 2.0) + 0.08 * bias + 0.04 * mtf_align + chart_sc, 0.05, 0.95))
    gate = rp["conf"] / 100.0
    if comb >= gate:
        sig, conf = "BUY", comb * 100.0
    elif comb <= (1.0 - gate):
        sig, conf = "SELL", (1.0 - comb) * 100.0
    else:
        sig, conf = "WAIT", max(comb, 1.0 - comb) * 100.0

    adx_scale = 0.82 if adx >= 30 else (1.15 if adx < 20 else 1.0)
    raw_sl = max(pt * 25, atr * rp["atr_mult"] * adx_scale)
    pull = atr * rp["pullback"] * (0.85 if adx >= 28 else 1.05)

    if sig == "BUY":
        entry = ask
        golden = round(ask - pull, digits)
        sl = round(max(golden - spread_px - raw_sl * 1.45, min(sw_lo - pt * 10, golden - spread_px - raw_sl * 0.7)), digits)
        tp_d = max(pt * 25, (golden - spread_px) - sl) * rp["rr"]
        tp1, tp2, tp3 = round(golden + 0.5 * tp_d, digits), round(golden + tp_d, digits), round(golden + 1.5 * tp_d, digits)
    elif sig == "SELL":
        entry = bid
        golden = round(bid + pull, digits)
        sl = round(min(golden + spread_px + raw_sl * 1.45, max(sw_hi + pt * 10, golden + spread_px + raw_sl * 0.7)), digits)
        tp_d = max(pt * 25, sl - (golden + spread_px)) * rp["rr"]
        tp1, tp2, tp3 = round(golden - 0.5 * tp_d, digits), round(golden - tp_d, digits), round(golden - 1.5 * tp_d, digits)
    else:
        entry = ask if mtf_align >= 0 else bid
        golden = round(entry - pull if mtf_align >= 0 else entry + pull, digits)
        sl = tp1 = tp2 = tp3 = None

    return {
        "signal": sig, "confidence": conf, "golden": golden, "entry": entry,
        "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "issued_ms": epoch_10m * SIGNAL_TTL * 1000,
    }


@st.cache_data(ttl=SUMMARY_TTL, show_spinner=False)
def build_summary(asset_key, tf, strategy, news_b, ml_up, mtf_align, epoch_5m) -> dict:
    digits = ASSETS[asset_key]["digits"]
    c_now, _ = fetch_candles(asset_key, tf)
    d = compute_indicators(c_now)
    last = d.iloc[-1]
    prev = float(d["Close"].iloc[-60]) if len(d) > 60 else float(d["Close"].iloc[0])
    px = float(last["Close"])
    chg = ((px - prev) / prev * 100.0) if prev else 0.0
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])
    sup, res = float(last["Donch_Low"]), float(last["Donch_High"])
    vol_pct = (float(last["ATR"]) / px * 100.0) if px else 0.0

    sc = (ml_up - 0.5) * 2.0 + 0.35 * mtf_align + 0.45 * (news_b / 0.35 if news_b else 0.0)
    if sc >= 0.14 or (px > e9 > e21 and e21 >= e50 * 0.998):
        trend = "BUY TREND (24–48H)"
        note = f"Structure holds bullish ({chg:+.2f}%) above EMA9/21; dips toward {fmt_px(res, digits)}."
        rec = f"Favor BUY pullbacks via {strategy}; invalidation < {fmt_px(sup, digits)}."
    elif sc <= -0.14 or (px < e9 < e21 and e21 <= e50 * 1.002):
        trend = "SELL TREND (24–48H)"
        note = f"Structure stays bearish ({chg:+.2f}%) below EMA9/21; rallies toward {fmt_px(sup, digits)}."
        rec = f"Favor SELL rejections via {strategy}; invalidation > {fmt_px(res, digits)}."
    else:
        trend = "RANGE / CHOP (24–48H)"
        note = f"Compressed between {fmt_px(sup, digits)} and {fmt_px(res, digits)} ({chg:+.2f}%)."
        rec = "Trim exposure in chop; wait for Golden Entry confirmation."

    return {
        "trend": trend, "note": note, "rec": rec,
        "rsi": f"{float(last['RSI']):.1f}", "stoch": f"{float(last['Stoch_K']):.0f}",
        "adx": f"{float(last['ADX']):.1f}", "bb": f"{float(last['BB_PctB'])*100:.0f}%",
        "macd": f"{float(last['MACD_Hist']):+.3f}", "vol": f"{vol_pct:.2f}% ATR",
        "sr": f"{fmt_px(sup, digits)} / {fmt_px(res, digits)}",
    }


def render_chart(df: pd.DataFrame, digits: int, tf_sec: int):
    tail = df.tail(90).reset_index(drop=True)
    now_s = int(time.time())
    candles, ema9, ema21 = [], [], []
    for i, r in tail.iterrows():
        t_val = now_s - (len(tail) - 1 - i) * tf_sec
        candles.append({"time": t_val, "open": round(float(r["Open"]), digits), "high": round(float(r["High"]), digits), "low": round(float(r["Low"]), digits), "close": round(float(r["Close"]), digits)})
        ema9.append({"time": t_val, "value": round(float(r["EMA_9"]), digits)})
        ema21.append({"time": t_val, "value": round(float(r["EMA_21"]), digits)})

    html = f"""
    <!DOCTYPE html><html><head>
      <script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
      <style>body{{margin:0;background:transparent;}}#lw{{height:192px;width:100%;border:1px solid rgba(255,159,28,0.22);background:#070b13;}}</style>
    </head><body>
      <div id="lw"></div>
      <script>
        const el=document.getElementById('lw');
        const ch=LightweightCharts.createChart(el,{{width:el.clientWidth,height:192,layout:{{background:{{type:'solid',color:'#070b13'}},textColor:'#7e92ad',fontSize:10}},grid:{{vertLines:{{color:'rgba(255,159,28,0.06)'}},horzLines:{{color:'rgba(255,159,28,0.06)'}}}},rightPriceScale:{{borderVisible:false}},timeScale:{{borderVisible:false,timeVisible:true,secondsVisible:false}},crosshair:{{mode:0}}}});
        const cs=ch.addCandlestickSeries({{upColor:'{BR_TP}',downColor:'{BR_SL}',borderUpColor:'{BR_TP}',borderDownColor:'{BR_SL}',wickUpColor:'{BR_TP}',wickDownColor:'{BR_SL}'}});
        cs.setData({json.dumps(candles)});
        ch.addLineSeries({{color:'{BR_AMBER}',lineWidth:1.5,priceLineVisible:false}}).setData({json.dumps(ema9)});
        ch.addLineSeries({{color:'{BR_TEAL}',lineWidth:1.2,priceLineVisible:false}}).setData({json.dumps(ema21)});
        ch.timeScale().fitContent();
        window.addEventListener('resize',()=>ch.applyOptions({{width:el.clientWidth}}));
      </script>
    </body></html>
    """
    components.html(html, height=198)


# --- Header + Session ---
now_myt = datetime.now(MYT)
wx_lbl, wx_cond = fetch_weather()
render_top_bar(wx_lbl, wx_cond)

active_asset = st.session_state.get("market_sel", "GOLD") or "GOLD"
s_col, s_txt, s_rem = market_session(ASSETS[active_asset]["session"], now_myt)
st.markdown(f"<div class='br-sess' style='border-left-color:{s_col};'><span style='color:{s_col};'>◈ {s_txt}</span><span>{s_rem}</span></div>", unsafe_allow_html=True)

# --- 01..04 Selectors ---
sec_hdr("01", "Market")
asset_key = st.segmented_control("Market", list(ASSETS.keys()), default="GOLD", key="market_sel", format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['mt5_symbol']}", width="stretch", label_visibility="collapsed") or "GOLD"

sec_hdr("02", "Timeframe")
tf = st.segmented_control("TF", TIMEFRAMES, default="1m", key="tf_sel", width="stretch", label_visibility="collapsed") or "1m"

sec_hdr("03", "Risk Level")
risk = st.segmented_control("Risk", ["Low", "Mid", "High", "Scalper"], default="Mid", key="risk_sel", format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else ('🔴' if x == 'High' else '⚡'))} {x}", width="stretch", label_visibility="collapsed") or "Mid"

sec_hdr("04", "Account")
acc_mode = st.segmented_control("Account", ["USD $", "USC ¢"], default="USD $", key="acc_sel", width="stretch", label_visibility="collapsed") or "USD $"

cfg = ASSETS[asset_key]
symbol, digits, pt, spread_pts = cfg["mt5_symbol"], cfg["digits"], cfg["point"], cfg["spread_pts"]
spread_px = spread_pts * pt
rr = RISK_PRESETS[risk]["rr"]
_, _, bar_secs = TF_CFG[tf]

now_ep = int(time.time())
ep_10m = now_ep // SIGNAL_TTL
ep_30m = now_ep // LEARNING_TTL
ep_5m = now_ep // SUMMARY_TTL
ep_24h = now_ep // DAY_TTL
next_sig_ep = (ep_10m + 1) * SIGNAL_TTL
next_learn_ep = (ep_30m + 1) * LEARNING_TTL
next_sum_ep = (ep_5m + 1) * SUMMARY_TTL
next_reset_ep = (ep_24h + 1) * DAY_TTL

raw_df, _ = fetch_candles(asset_key, tf)
df = compute_indicators(raw_df)

best_map, ml_up, cv_acc, golden_sc, top_inds, mtf_align, best_ind = learn_matrix(asset_key, tf, risk, news_bias, ep_30m)
strategy, hit_rate, _ = best_map.get((asset_key, tf, risk, acc_mode), (STRATEGIES[0], 50.0, best_ind))

bid_px, src_tag = fetch_seed_bid(asset_key, round(float(df["Close"].iloc[-1]), digits))
ask_px = round(bid_px + spread_px, digits)

if "sig_log" not in st.session_state:
    st.session_state["sig_log"] = []

# --- 05 Live Feed ---
sec_hdr("05", "Live Feed")
render_live_feed(bid_px, symbol, cfg["ws_stream"], digits, tf, bar_secs, src_tag)

pack = evaluate_10m_signal(asset_key, tf, risk, strategy, ml_up, mtf_align, news_weight, news_bias, ep_10m)


@st.fragment(run_every=run_every_val)
def signal_block():
    sec_hdr("06", "Signal Indicator", target_epoch=next_sig_ep, prefix="NEXT IN")
    render_signal_card(symbol, pack["signal"], pack["confidence"], strategy, pack["issued_ms"], BR_AMBER)
    if pack["sl"] is not None:
        st.markdown(
            f"<div class='br-levels'>"
            f"<div class='br-lvl br-lvl-g'><div class='br-lvl-k'>GOLDEN</div><div class='br-lvl-v' style='color:{BR_AMBER};'>{fmt_px(pack['golden'], digits)}</div></div>"
            f"<div class='br-lvl br-lvl-e'><div class='br-lvl-k'>ENTRY</div><div class='br-lvl-v' style='color:{BR_TEAL};'>{fmt_px(pack['entry'], digits)}</div></div>"
            f"<div class='br-lvl br-lvl-sl'><div class='br-lvl-k'>SL</div><div class='br-lvl-v' style='color:{BR_SL};'>{fmt_px(pack['sl'], digits)}</div></div>"
            f"<div class='br-lvl br-lvl-tp'><div class='br-lvl-k'>TP1</div><div class='br-lvl-v' style='color:{BR_TP};'>{fmt_px(pack['tp1'], digits)}</div></div>"
            f"<div class='br-lvl br-lvl-tp'><div class='br-lvl-k'>TP2</div><div class='br-lvl-v' style='color:{BR_TP};'>{fmt_px(pack['tp2'], digits)}</div></div>"
            f"<div class='br-lvl br-lvl-tp'><div class='br-lvl-k'>TP3</div><div class='br-lvl-v' style='color:{BR_TP};'>{fmt_px(pack['tp3'], digits)}</div></div>"
            f"</div>",
            unsafe_allow_html=True,
        )


signal_block()

# Track running 10m signal tally
if pack["signal"] in ("BUY", "SELL") and pack["sl"] is not None:
    sid = f"{symbol}_{tf}_{risk}_{pack['signal']}_{pack['issued_ms']}"
    log = st.session_state["sig_log"]
    if not any(x["id"] == sid for x in log):
        st_est, r_est = "OPEN", 0.0
        if pack["signal"] == "BUY":
            if bid_px <= pack["sl"]:
                st_est, r_est = "SL HIT", -1.0
            elif bid_px >= pack["tp3"]:
                st_est, r_est = "TP HIT", rr * 1.5
            elif bid_px >= pack["tp1"]:
                st_est, r_est = "TP1 HIT", rr * 0.5
        else:
            if ask_px >= pack["sl"]:
                st_est, r_est = "SL HIT", -1.0
            elif ask_px <= pack["tp3"]:
                st_est, r_est = "TP HIT", rr * 1.5
            elif ask_px <= pack["tp1"]:
                st_est, r_est = "TP1 HIT", rr * 0.5
        log.append({"id": sid, "Day": now_myt.strftime("%a").upper(), "Asset": symbol, "TF": tf, "Risk": risk, "Status": st_est, "R": r_est})
        st.session_state["sig_log"] = log[-200:]

log_df = pd.DataFrame(st.session_state["sig_log"])
perf = log_df[(log_df["Asset"] == symbol) & (log_df["TF"] == tf) & (log_df["Risk"] == risk)].copy() if not log_df.empty else pd.DataFrame()

# --- 07 Performance ---
sec_hdr("07", "Performance", target_epoch=next_reset_ep, prefix="RESET IN")
view = st.segmented_control("Perf", ["Today", "Weekly"], default="Today", key="perf_sel", width="stretch", label_visibility="collapsed") or "Today"
today_d = now_myt.strftime("%a").upper()

if view == "Today":
    sub = perf[perf["Day"] == today_d] if not perf.empty else pd.DataFrame()
    tp_n = int(sub["Status"].isin(["TP HIT", "TP1 HIT"]).sum()) if len(sub) else 0
    sl_n = int((sub["Status"] == "SL HIT").sum()) if len(sub) else 0
    r_sum = float(sub["R"].sum()) if len(sub) else 0.0
    wr = (tp_n / (tp_n + sl_n) * 100.0) if (tp_n + sl_n) > 0 else 0.0
    r_col = BR_TP if r_sum > 0 else (BR_SL if r_sum < 0 else "#7e92ad")
    st.markdown(
        f"<div class='br-today'>"
        f"<div class='br-tbox'><div class='br-tk'>WIN RATE</div><div class='br-tv' style='color:{BR_AMBER};'>{wr:.1f}%</div></div>"
        f"<div class='br-tbox'><div class='br-tk'>NET R</div><div class='br-tv' style='color:{r_col};'>{r_sum:+.2f}R</div></div>"
        f"<div class='br-tbox'><div class='br-tk'>TP HIT</div><div class='br-tv' style='color:{BR_TP};'>{tp_n}</div></div>"
        f"<div class='br-tbox'><div class='br-tk'>SL HIT</div><div class='br-tv' style='color:{BR_SL};'>{sl_n}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )
else:
    cards = []
    for d in ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]:
        sub = perf[perf["Day"] == d] if not perf.empty else pd.DataFrame()
        tp_n = int(sub["Status"].isin(["TP HIT", "TP1 HIT"]).sum()) if len(sub) else 0
        sl_n = int((sub["Status"] == "SL HIT").sum()) if len(sub) else 0
        r_sum = float(sub["R"].sum()) if len(sub) else 0.0
        wr = (tp_n / (tp_n + sl_n) * 100.0) if (tp_n + sl_n) > 0 else 0.0
        col = BR_TP if r_sum > 0 else (BR_SL if r_sum < 0 else "#7e92ad")
        cls = " br-wtoday" if d == today_d else ""
        cards.append(f"<div class='br-wbox{cls}'><div class='br-wd'>{d} · {wr:.0f}%</div><div class='br-wv' style='color:{col};'>{r_sum:+.2f}R</div><div class='br-wsub'>{tp_n}TP/{sl_n}SL</div></div>")
    st.markdown(f"<div class='br-wk'>{''.join(cards)}</div>", unsafe_allow_html=True)

# --- 08 Chart ---
sec_hdr("08", "Chart", f"{symbol} · {tf.upper()}")
render_chart(df, digits, bar_secs)

# --- 09 Ai Summary ---
summary = build_summary(asset_key, tf, strategy, news_bias, ml_up, mtf_align, ep_5m)
sec_hdr("09", "Ai Summary", target_epoch=next_sum_ep, prefix="REFRESH IN")
st.markdown(
    f"<div class='br-sum'>"
    f"<div class='br-sum-meta'>{summary['trend']} · {strategy.upper()}</div>"
    f"<div>{summary['note']}</div>"
    f"<div class='br-sum-grid'>"
    f"<div class='br-scell'><div class='br-sk'>RSI / STOCH</div><div class='br-sv'>{summary['rsi']} / {summary['stoch']}</div></div>"
    f"<div class='br-scell'><div class='br-sk'>ADX / BB%</div><div class='br-sv'>{summary['adx']} / {summary['bb']}</div></div>"
    f"<div class='br-scell'><div class='br-sk'>MACD HIST</div><div class='br-sv'>{summary['macd']}</div></div>"
    f"<div class='br-scell'><div class='br-sk'>VOLATILITY</div><div class='br-sv'>{summary['vol']}</div></div>"
    f"<div class='br-scell' style='grid-column:span 2;'><div class='br-sk'>SUPPORT / RESISTANCE</div><div class='br-sv'>{summary['sr']}</div></div>"
    f"</div>"
    f"<div class='br-rec'>REC · {summary['rec']}</div>"
    f"</div>",
    unsafe_allow_html=True,
)

# --- 10 Ai Training Data Set ---
sec_hdr("10", "Ai Training Data Set", target_epoch=next_learn_ep, prefix="RE-LEARN IN")
bias_lbl = "BUY EDGE" if ml_up >= 0.54 else ("SELL EDGE" if ml_up <= 0.46 else "NEUTRAL")
st.markdown(
    f"<div class='br-train'>"
    f"<div class='br-tcard'><div class='br-tck'>Study Set</div><div class='br-tcv'>{STUDY_BARS} bars · 3 Assets × 6 TFs</div></div>"
    f"<div class='br-tcard'><div class='br-tck'>Strategy</div><div class='br-tcv'>{strategy} ({hit_rate:.1f}%)</div></div>"
    f"<div class='br-tcard'><div class='br-tck'>Indicator</div><div class='br-tcv'>{best_ind} · {', '.join(top_inds[:2])}</div></div>"
    f"<div class='br-tcard'><div class='br-tck'>Prediction</div><div class='br-tcv'>{bias_lbl} · ML {ml_up*100:.1f}%</div></div>"
    f"<div class='br-tcard' style='grid-column:1 / -1;'><div class='br-tck'>Judgment Score</div><div class='br-tcv'>{golden_sc:.0f}/100 · CV {cv_acc:.1f}% · MTF {mtf_align:+.2f}</div></div>"
    f"</div>",
    unsafe_allow_html=True,
)

# Sync inline countdowns
components.html(
    """
    <script>
      (function(){
        const doc = window.parent.document;
        function tick(){
          const now = Math.floor(Date.now()/1000);
          doc.querySelectorAll('.br-meta[data-target]').forEach(el=>{
            const rem = Math.max(0, parseInt(el.dataset.target, 10) - now);
            const h = Math.floor(rem/3600), m = Math.floor((rem%3600)/60), s = rem%60;
            const p = n => String(n).padStart(2,'0');
            const txt = h>0 ? `${p(h)}:${p(m)}:${p(s)}` : `${p(m)}:${p(s)}`;
            el.textContent = `${el.dataset.prefix} ${txt}`;
          });
        }
        tick();
        if (!window.parent.__tyrellCd) window.parent.__tyrellCd = setInterval(tick, 1000);
      })();
    </script>
    """,
    height=0,
)

# --- Bottom Header ---
st.markdown(
    f"<div class='br-hdr'>"
    f"<div class='br-brand'>TYRELL // <span style='color:{BR_AMBER};'>AI SIGNAL</span></div>"
    f"<span class='br-ver'>{APP_VERSION}</span>"
    f"</div>",
    unsafe_allow_html=True,
)

if st.button("↻ REFRESH", key="floating_refresh_btn"):
    fetch_candles.clear()
    fetch_weather.clear()
    learn_matrix.clear()
    build_summary.clear()
    evaluate_10m_signal.clear()
    st.rerun()
