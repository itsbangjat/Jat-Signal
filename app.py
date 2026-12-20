from datetime import datetime, timedelta, timezone
import json
import math
import platform
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v2.26-alpha"
MYT = timezone(timedelta(hours=8))
FIXED_RELEARN_WINDOW = 160
SIGNAL_TTL = 600
LEARNING_TTL = 1800
SUMMARY_TTL = 300
DAY_TTL = 86400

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
        "label": "Gold", "ticker": "GC=F", "mt5_symbol": "XAUUSD",
        "ws_stream": "paxgusdt@bookTicker", "ws_label": "PAXG",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 33,
        "accent": "#fcee0a", "icon": "🥇", "session_mode": "futures_cme",
        "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "mt5_symbol": "BTCUSD",
        "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "accent": "#fcee0a", "icon": "₿", "session_mode": "crypto_24_7",
        "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "mt5_symbol": "USOIL",
        "ws_stream": "", "ws_label": "REST",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "accent": "#fcee0a", "icon": "🛢️", "session_mode": "futures_cme",
        "base": 71.40, "crypto": False,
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


def round_mt5(val: float, digits: int = 2) -> float:
    return round(float(val), digits)


def fmt_mt5(val: float, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}"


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
        return "#ff2a6d", "CLOSED · MON 07:00 AM", _fmt_remaining(day_start + timedelta(days=2, hours=7) - now_myt)
    if wd == 6:
        return "#ff2a6d", "CLOSED · MON 07:00 AM", _fmt_remaining(day_start + timedelta(days=1, hours=7) - now_myt)
    if wd == 0 and now_myt < open_today:
        return "#ff2a6d", "CLOSED · 07:00 AM", _fmt_remaining(open_today - now_myt)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return "#fcee0a", "CLOSED · 07:00 AM", _fmt_remaining(open_today - now_myt)
    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return "#00e5a0", "OPEN · 06:00 AM", _fmt_remaining(next_close - now_myt)


def hud_label(code: str, title: str, meta: str = "", target_epoch: int | None = None, prefix: str = ""):
    if target_epoch is not None:
        uid = f"cd_{code}_{target_epoch}"
        meta_html = f"<span id='{uid}' class='cp-meta' data-target='{target_epoch}' data-prefix='{prefix}'>{prefix} --:--</span>"
    else:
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
                "latitude": MUAR_LAT, "longitude": MUAR_LON,
                "current": "temperature_2m,weather_code", "timezone": "Asia/Kuala_Lumpur",
            },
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
        temp_str = f"{float(temp):.0f}°C" if temp is not None else "—"
        return f"{icon} MUAR, JOHOR {temp_str}", cond
    except Exception:
        return "☁ MUAR, JOHOR —", "WX"


@st.cache_data(ttl=600, show_spinner=False)
def fetch_server_ip_meta() -> dict:
    fallback_os = f"{platform.system() or 'Host'} {platform.release() or ''}".strip()
    try:
        r = requests.get("https://ipwho.is/", timeout=4)
        r.raise_for_status()
        data = r.json()
        if data.get("success", True) and data.get("ip"):
            city = data.get("city") or ""
            country = data.get("country_code") or ""
            loc = f"{city}, {country}".strip(", ")
            return {
                "ip": str(data.get("ip")),
                "loc": loc or "EDGE",
                "host_os": fallback_os,
            }
    except Exception:
        pass
    try:
        r = requests.get("https://api.ipify.org?format=json", timeout=3)
        r.raise_for_status()
        return {"ip": str(r.json().get("ip", "UNAVAILABLE")), "loc": "EDGE", "host_os": fallback_os}
    except Exception:
        return {"ip": "UNAVAILABLE", "loc": "LOCAL", "host_os": fallback_os}


def render_top_wx_clock(wx_label: str, wx_cond: str, accent_color: str, is_light: bool):
    bg = "rgba(255,255,255,0.95)" if is_light else "rgba(12,17,29,0.95)"
    fg = "#0b1120" if is_light else "#e6edf7"
    muted = "#475569" if is_light else "#8b9bb4"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Orbitron:wght@700;800&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .wx {{
          display:flex; justify-content:space-between; align-items:center; gap:8px;
          background:{bg}; border-left:4px solid {accent_color};
          border-top:1px solid rgba(252,238,10,0.3); border-right:1px solid rgba(252,238,10,0.16); border-bottom:1px solid rgba(252,238,10,0.24);
          clip-path:polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 0 100%);
          padding:6px 11px; color:{fg};
        }}
        .wx-l {{ display:flex; align-items:center; gap:6px; font-size:0.68rem; font-weight:700; white-space:nowrap; }}
        .wx-tag {{ font-size:0.54rem; color:{muted}; border:1px solid rgba(252,238,10,0.25); padding:1px 5px; }}
        .wx-clk {{ font-family:'Orbitron',sans-serif; font-size:0.76rem; font-weight:800; color:{accent_color}; white-space:nowrap; }}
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
    components.html(html, height=40)


def fetch_seed_bid(key: str, fallback_bid: float) -> tuple[float, str]:
    cfg = ASSETS[key]
    digits = cfg["mt5_digits"]
    try:
        sym = "PAXGUSDT" if key == "GOLD" else ("BTCUSDT" if key == "BITCOIN" else "")
        if sym:
            r = requests.get(
                "https://api.binance.com/api/v3/ticker/bookTicker",
                params={"symbol": sym, "t": int(time.time() * 1000)}, timeout=3,
            )
            r.raise_for_status()
            return round_mt5(float(r.json()["bidPrice"]), digits), cfg["ws_label"]
    except Exception:
        pass
    return fallback_bid, cfg["ws_label"] or "LIVE"


def render_live_bid_feed(seed_bid, accent, mt5_symbol, ws_stream, digits, tf_str, bar_secs, source_tag, light_mode):
    bg = (
        "linear-gradient(135deg, rgba(255,255,255,0.98), rgba(241,245,249,0.98))"
        if light_mode else "linear-gradient(135deg, rgba(13,18,30,0.98), rgba(6,9,16,0.99))"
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
          border-top:1px solid rgba(252,238,10,0.25); border-right:1px solid rgba(252,238,10,0.14); border-bottom:1px solid rgba(252,238,10,0.14);
          clip-path:polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 10px 100%, 0 calc(100% - 10px));
          padding:8px 12px;
        }}
        .row {{ display:flex; justify-content:space-between; align-items:baseline; gap:8px; }}
        .lbl {{ font-size:0.54rem; color:{muted}; letter-spacing:0.1em; font-weight:700; }}
        .bid {{ font-size:1.58rem; font-weight:700; line-height:1.08; color:{fg}; }}
        .delta {{ font-size:0.72rem; font-weight:700; }}
        .cd {{ font-size:0.66rem; font-weight:700; color:#04100d; background:#00e5a0; padding:2px 7px; }}
        .bar {{ margin-top:6px; display:flex; align-items:center; gap:7px; font-size:0.56rem; color:{muted}; }}
        .track {{ flex:1; height:3px; background:{track}; overflow:hidden; }}
        .fill {{ height:100%; width:0%; background:#00e5a0; transition:width 0.3s linear; }}
      </style>
    </head><body>
      <div class="box">
        <div class="row">
          <div>
            <div class="lbl">{mt5_symbol} · {source_tag}</div>
            <div style="display:flex; align-items:baseline; gap:7px; margin-top:1px;">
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
        const digits={digits}, barSec={bar_secs}, wsStream="{ws_stream}";
        let lastBid=parseFloat("{seed_str}");
        const bidEl=document.getElementById("bid_val"), deltaEl=document.getElementById("bid_delta");
        function applyBid(nextBid){{
          if(!Number.isFinite(nextBid)) return;
          const diff=nextBid-lastBid; bidEl.textContent=nextBid.toFixed(digits);
          if(diff>0){{ bidEl.style.color="#00e5a0"; deltaEl.style.color="#00e5a0"; deltaEl.textContent="▲ +"+Math.abs(diff).toFixed(digits); }}
          else if(diff<0){{ bidEl.style.color="#ff2a6d"; deltaEl.style.color="#ff2a6d"; deltaEl.textContent="▼ -"+Math.abs(diff).toFixed(digits); }}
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
    components.html(html, height=88)


def render_signal_card_and_timer(symbol, signal, confidence, strategy, issued_epoch_ms, label_color, is_light):
    muted = "#475569" if is_light else "#8b9bb4"
    fg = "#0b1120" if is_light else "#e6edf7"
    bg = "rgba(255,255,255,0.95)" if is_light else "rgba(12,17,29,0.94)"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Orbitron:wght@700;900&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .sig {{
          display:flex; justify-content:space-between; align-items:center; gap:8px;
          background:{bg}; border-left:4px solid {label_color};
          border-top:1px solid {label_color}; border-right:1px solid rgba(252,238,10,0.22); border-bottom:1px solid rgba(252,238,10,0.22);
          padding:7px 11px;
          clip-path:polygon(0 0, 100% 0, 100% calc(100% - 8px), calc(100% - 8px) 100%, 0 100%);
        }}
        .sym {{ font-size:0.54rem; color:{muted}; }}
        .dir {{ font-family:'Orbitron',sans-serif; font-size:1.22rem; font-weight:900; color:{label_color}; line-height:1.08; }}
        .r {{ text-align:right; }}
        .conf {{ font-size:0.72rem; font-weight:700; color:{label_color}; }}
        .strat {{ font-size:0.56rem; color:{fg}; }}
        .clk {{ font-size:0.53rem; color:{muted}; }}
        .strip {{
          display:flex; justify-content:space-between; align-items:center;
          background:{bg}; border-left:2px solid {label_color};
          border-top:1px solid rgba(252,238,10,0.18); border-right:1px solid rgba(252,238,10,0.12); border-bottom:1px solid rgba(252,238,10,0.12);
          padding:3px 9px; margin-top:2px; font-size:0.56rem; color:{muted};
        }}
        .val {{ color:{label_color}; font-weight:700; letter-spacing:0.05em; }}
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
        const issuedMs={issued_epoch_ms};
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
    components.html(html, height=88)


def render_telemetry_card(server_ip: str, server_loc: str, host_os: str, is_light: bool):
    bg = "rgba(255,255,255,0.95)" if is_light else "rgba(12,17,29,0.94)"
    fg = "#0b1120" if is_light else "#e6edf7"
    muted = "#475569" if is_light else "#8b9bb4"
    teal = "#0d9488" if is_light else "#2dd4bf"
    line = "rgba(180,83,9,0.25)" if is_light else "rgba(252,238,10,0.22)"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{fg}; font-variant-numeric:tabular-nums; }}
        .grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:4px; }}
        .box {{ background:{bg}; border:1px solid {line}; padding:6px 8px; }}
        .k {{ font-size:0.5rem; color:{muted}; text-transform:uppercase; letter-spacing:0.06em; }}
        .v {{ font-size:0.68rem; font-weight:700; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
        .teal {{ color:{teal}; }}
      </style>
    </head><body>
      <div class="grid">
        <div class="box"><div class="k">IP Address</div><div id="t_ip" class="v teal">{server_ip} · {server_loc}</div></div>
        <div class="box"><div class="k">OS &amp; Version</div><div id="t_os" class="v">{host_os}</div></div>
        <div class="box"><div class="k">Hardware (CPU / RAM)</div><div id="t_hw" class="v">Detecting...</div></div>
        <div class="box"><div class="k">Display / Client</div><div id="t_ui" class="v">Detecting...</div></div>
      </div>
      <script>
        (async function(){{
          const nav = navigator || {{}};
          let osVer = "{host_os}";
          try {{
            if (nav.userAgentData && nav.userAgentData.getHighEntropyValues) {{
              const ua = await nav.userAgentData.getHighEntropyValues(["platform", "platformVersion", "architecture", "model"]);
              const p = ua.platform || nav.platform || "";
              const v = ua.platformVersion ? " " + ua.platformVersion : "";
              const arch = ua.architecture ? " (" + ua.architecture + ")" : "";
              osVer = (p + v + arch).trim() || osVer;
            }} else {{
              const s = nav.userAgent || "";
              if (/Windows NT 10\.0/i.test(s)) osVer = "Windows 10/11";
              else if (/Mac OS X ([0-9_]+)/i.test(s)) osVer = "macOS " + s.match(/Mac OS X ([0-9_]+)/i)[1].replace(/_/g, ".");
              else if (/Android ([0-9.]+)/i.test(s)) osVer = "Android " + s.match(/Android ([0-9.]+)/i)[1];
              else if (/iPhone OS ([0-9_]+)/i.test(s)) osVer = "iOS " + s.match(/iPhone OS ([0-9_]+)/i)[1].replace(/_/g, ".");
              else if (/Linux/i.test(s)) osVer = "Linux";
            }}
          }} catch(e){{}}
          const cores = nav.hardwareConcurrency ? nav.hardwareConcurrency + " cores" : "CPU n/a";
          const mem = nav.deviceMemory ? nav.deviceMemory + " GB RAM" : "RAM n/a";
          const model = (nav.userAgentData && nav.userAgentData.model) ? " · " + nav.userAgentData.model : "";
          const dpr = (window.devicePixelRatio || 1).toFixed(1);
          const scr = `${{window.screen.width}}x${{window.screen.height}} @${{dpr}}x`;
          document.getElementById("t_os").textContent = osVer;
          document.getElementById("t_hw").textContent = `${{cores}} · ${{mem}}${{model}}`;
          document.getElementById("t_ui").textContent = scr;
        }})();
      </script>
    </body></html>
    """
    components.html(html, height=96)


# --- Sidebar ---
st.sidebar.header("Config")
theme_mode = st.sidebar.selectbox("Theme", ["Auto", "Dark", "Light"], index=1)
news_weight = st.sidebar.slider("News (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "Bias", [-0.35, 0.0, 0.35], index=1,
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
            --cp-yellow: #b45309; --cp-teal: #0d9488; --cp-tp: #059669; --cp-sl: #e11d48;
        }
"""
auto_light_css = """
        @media (prefers-color-scheme: light) {
            .stApp {
                --cp-bg: linear-gradient(180deg, #f3f6fb 0%, #e7edf6 100%);
                --cp-panel: rgba(255, 255, 255, 0.95);
                --cp-ink: #0b1120; --cp-muted: #475569;
                --cp-line: rgba(180, 83, 9, 0.28);
                --cp-yellow: #b45309; --cp-teal: #0d9488; --cp-tp: #059669; --cp-sl: #e11d48;
            }
        }
"""
mode_css = light_css if theme_mode == "Light" else (auto_light_css if theme_mode == "Auto" else "")
c_yellow = "#b45309" if is_light_ui else "#fcee0a"
c_teal = "#0d9488" if is_light_ui else "#2dd4bf"
c_tp = "#059669" if is_light_ui else "#00e5a0"
c_sl = "#e11d48" if is_light_ui else "#ff2a6d"

st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp {{
            --cp-bg: radial-gradient(circle at 8% 0%, rgba(252, 238, 10, 0.08) 0%, transparent 40%),
                     linear-gradient(180deg, #070a12 0%, #04060b 100%);
            --cp-panel: rgba(12, 17, 29, 0.94);
            --cp-ink: #e6edf7; --cp-muted: #8b9bb4;
            --cp-line: rgba(252, 238, 10, 0.22);
            --cp-yellow: #fcee0a; --cp-teal: #2dd4bf; --cp-tp: #00e5a0; --cp-sl: #ff2a6d;
            background: var(--cp-bg); color: var(--cp-ink);
            font-family: 'Inter', sans-serif; font-variant-numeric: tabular-nums;
        }}
        {mode_css}
        .block-container {{ max-width: 680px; padding: 0.35rem 0.55rem 3.5rem 0.55rem; }}
        .cp-hdr {{
            display:flex; justify-content:space-between; align-items:center;
            background: linear-gradient(90deg, rgba(252,238,10,0.12) 0%, var(--cp-panel) 40%, var(--cp-panel) 100%);
            border-left:4px solid var(--cp-yellow); border-top:1px solid rgba(252,238,10,0.35); border-bottom:2px solid var(--cp-yellow);
            padding:8px 11px; margin-top:9px;
            clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 8px 100%, 0 calc(100% - 8px));
        }}
        .cp-ver-pill {{ font-family:'JetBrains Mono',monospace; font-size:0.55rem; font-weight:700; color:var(--cp-ink); background:rgba(255,255,255,0.05); border:1px solid var(--cp-line); padding:2px 6px; }}
        .cp-brand {{ font-family:'Orbitron',sans-serif; font-size:0.84rem; font-weight:900; letter-spacing:0.06em; }}
        .cp-sess {{
            display:flex; justify-content:space-between; align-items:center;
            background:var(--cp-panel); border-left:4px solid var(--cp-yellow);
            border-top:1px solid var(--cp-line); border-right:1px solid var(--cp-line); border-bottom:1px solid var(--cp-line);
            padding:7px 11px; margin:3px 0 5px 0;
            font-family:'Orbitron',sans-serif; font-size:0.78rem; font-weight:800;
        }}
        .cp-sec {{ display:flex; align-items:center; gap:6px; margin:7px 0 2px 0; width:100%; }}
        .cp-code {{ font-family:'JetBrains Mono',monospace; font-size:0.55rem; font-weight:700; color:var(--cp-yellow); flex:0 0 auto; }}
        .cp-title {{ font-family:'Orbitron',sans-serif; font-size:0.6rem; font-weight:800; letter-spacing:0.08em; text-transform:uppercase; flex:0 0 auto; }}
        .cp-meta {{ margin-left:auto; font-family:'JetBrains Mono',monospace; font-size:0.54rem; color:var(--cp-muted); white-space:nowrap; }}
        .cp-levels {{ display:grid; grid-template-columns:repeat(6,1fr); gap:2px; margin:2px 0 3px 0; }}
        @media (max-width:640px) {{ .cp-levels {{ grid-template-columns:repeat(3,1fr); }} }}
        .cp-lvl {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:4px 2px; text-align:center; }}
        .cp-lvl-exec {{ border-color:var(--cp-yellow); }}
        .cp-lvl-entry {{ border-color:var(--cp-teal); background:rgba(45,212,191,0.08); }}
        .cp-lvl-tp {{ border-color:rgba(0,229,160,0.35); }}
        .cp-lvl-sl {{ border-color:rgba(255,42,109,0.35); }}
        .cp-lvl-k {{ font-family:'JetBrains Mono',monospace; font-size:0.49rem; color:var(--cp-muted); }}
        .cp-lvl-v {{ font-family:'JetBrains Mono',monospace; font-size:0.78rem; font-weight:700; margin-top:1px; }}
        .cp-wk-grid {{ display:grid; grid-template-columns:repeat(7,1fr); gap:3px; margin:2px 0 4px 0; }}
        @media (max-width:600px) {{ .cp-wk-grid {{ grid-template-columns:repeat(4,1fr); }} }}
        .cp-wk-box {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:4px 2px; text-align:center; font-family:'JetBrains Mono',monospace; }}
        .cp-wk-today {{ border-color:var(--cp-yellow); background:rgba(252,238,10,0.08); }}
        .cp-wk-d {{ font-size:0.5rem; color:var(--cp-muted); }}
        .cp-wk-v {{ font-size:0.7rem; font-weight:700; margin-top:1px; }}
        .cp-wk-sub {{ font-size:0.47rem; color:var(--cp-muted); }}
        .cp-today-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:3px; margin:2px 0 4px 0; }}
        .cp-today-box {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:5px 4px; text-align:center; font-family:'JetBrains Mono',monospace; }}
        .cp-today-k {{ font-size:0.5rem; color:var(--cp-muted); }}
        .cp-today-v {{ font-size:0.84rem; font-weight:700; margin-top:1px; }}
        .cp-summary {{
            background:var(--cp-panel); border-left:3px solid var(--cp-yellow);
            border-top:1px solid var(--cp-line); border-right:1px solid var(--cp-line); border-bottom:1px solid var(--cp-line);
            padding:7px 9px; margin:2px 0 4px 0; font-family:'Inter',sans-serif; font-size:0.69rem; line-height:1.38;
        }}
        .cp-summary-meta {{ font-family:'JetBrains Mono',monospace; font-size:0.56rem; font-weight:700; color:var(--cp-yellow); margin-bottom:3px; }}
        .cp-summary-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:3px; margin:5px 0; font-family:'JetBrains Mono',monospace; font-size:0.54rem; }}
        @media (max-width:560px) {{ .cp-summary-grid {{ grid-template-columns:repeat(2,1fr); }} }}
        .cp-sum-cell {{ background:rgba(255,255,255,0.03); border:1px solid var(--cp-line); padding:3px 5px; }}
        .cp-sum-k {{ color:var(--cp-muted); font-size:0.47rem; }}
        .cp-sum-v {{ font-weight:700; color:var(--cp-ink); }}
        .cp-summary-rec {{ margin-top:4px; padding-top:4px; border-top:1px solid var(--cp-line); font-family:'JetBrains Mono',monospace; font-size:0.57rem; }}
        .cp-train-c {{ display:grid; grid-template-columns:repeat(2,1fr); gap:3px; margin:2px 0 5px 0; font-family:'JetBrains Mono',monospace; }}
        @media (max-width:560px) {{ .cp-train-c {{ grid-template-columns:1fr; }} }}
        .cp-train-box {{ background:var(--cp-panel); border:1px solid var(--cp-line); padding:5px 7px; }}
        .cp-train-k {{ font-size:0.49rem; color:var(--cp-muted); text-transform:uppercase; }}
        .cp-train-v {{ font-size:0.68rem; font-weight:700; color:var(--cp-ink); margin-top:1px; }}
        div[data-testid="stSegmentedControl"] button {{ border-radius:0 !important; font-family:'JetBrains Mono',monospace !important; font-size:0.62rem !important; border-color:var(--cp-line) !important; padding:0.18rem 0.34rem !important; min-height:1.95rem !important; }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
            background:{c_yellow} !important; border:1px solid {c_yellow} !important; color:#070a12 !important; font-weight:800 !important;
        }}
        .st-key-floating_refresh_btn {{ position:fixed; bottom:14px; left:14px; z-index:9999; width:auto !important; }}
        .st-key-floating_refresh_btn button {{
            width:auto !important; padding:6px 12px !important; border-radius:0 !important;
            background:{c_yellow} !important; color:#070a12 !important; border:1px solid {c_yellow} !important;
            font-family:'Orbitron',sans-serif !important; font-size:0.62rem !important; font-weight:900 !important;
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
    rows = []
    source_tag = cfg["ws_label"] or "LIVE"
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
        source_tag = cfg["ws_label"] or "LIVE"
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


@st.cache_data(ttl=LEARNING_TTL, show_spinner=False)
def learn_30m_matrix(active_key: str, tf: str, risk_key: str, news_bias_val: float, epoch_30m: int):
    best_by_combo, mtf_biases = {}, []
    for k, cfg_k in ASSETS.items():
        spread_px_k = cfg_k["mt5_spread_pts"] * cfg_k["mt5_point"]
        for tf_scan in TIMEFRAMES:
            c_scan, _ = fetch_candles(k, tf_scan)
            d_scan = compute_indicators(c_scan)
            if k == active_key:
                mtf_biases.append(float(np.sign(float(d_scan["EMA_Spread"].iloc[-1]) + 0.002 * (float(d_scan["RSI"].iloc[-1]) - 50.0) / 50.0)))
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
                            scored.append((s, score, float(np.mean(r_k >= 0.35)) * 100.0))
                    scored.sort(key=lambda x: x[1], reverse=True)
                    top_s, _, top_hit = scored[0] if scored else (pool[0], 0.0, 50.0)
                    best_by_combo[(k, tf_scan, rk, am)] = (top_s, top_hit, best_ind)

    best_strat, best_hit, best_entry_ind = best_by_combo.get((active_key, tf, risk_key, "USD $"), (STRATEGY_NAMES[0], 50.0, "EMA_Spread"))
    c_active, _ = fetch_candles(active_key, tf)
    df = compute_indicators(c_active)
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
    return best_by_combo, ml_up, cv_acc, golden_score, top_indicators, mtf_align, best_entry_ind


@st.cache_data(ttl=SIGNAL_TTL, show_spinner=False)
def evaluate_10m_signal_pack(
    asset_key: str,
    tf: str,
    risk_key: str,
    account_mode: str,
    strategy_name: str,
    ml_up_prob: float,
    mtf_align: float,
    news_weight_val: int,
    news_bias_val: float,
    epoch_10m: int,
):
    cfg = ASSETS[asset_key]
    digits, point_sz = cfg["mt5_digits"], cfg["mt5_point"]
    spread_px = cfg["mt5_spread_pts"] * point_sz
    p = RISK_PRESETS[risk_key]

    c_now, _ = fetch_candles(asset_key, tf)
    d = compute_indicators(c_now)
    last = d.iloc[-1]
    bid_now = round_mt5(float(last["Close"]), digits)
    ask_now = round_mt5(bid_now + spread_px, digits)
    cur_atr = float(last["ATR"])
    swing_hi = float(last["Swing_High"])
    swing_lo = float(last["Swing_Low"])
    adx_now = float(last["ADX"])
    rsi_now = float(last["RSI"])
    macd_now = float(last["MACD_Hist"])
    cci_now = float(last["CCI"])
    obv_s = float(last["OBV_Slope"])
    pat_now = float(last["Pattern_Score"])
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])

    chart_score = 0.0
    if e9 > e21 > e50:
        chart_score += 0.08
    elif e9 < e21 < e50:
        chart_score -= 0.08
    chart_score += 0.03 if rsi_now > 52 else (-0.03 if rsi_now < 48 else 0.0)
    chart_score += 0.03 if macd_now > 0 else (-0.03 if macd_now < 0 else 0.0)
    chart_score += 0.02 if cci_now > 30 else (-0.02 if cci_now < -30 else 0.0)
    chart_score += 0.02 if obv_s > 0 else (-0.02 if obv_s < 0 else 0.0)
    chart_score += 0.03 * np.sign(pat_now) if pat_now != 0 else 0.0

    strat_bias = int(_strategy_bias_series(d, strategy_name)[-1])
    w = news_weight_val / 100.0
    combined = float(
        np.clip(
            (1.0 - w) * ml_up_prob
            + w * ((news_bias_val + 1.0) / 2.0)
            + 0.08 * strat_bias
            + 0.04 * mtf_align
            + chart_score,
            0.05, 0.95,
        )
    )
    gate = p["conf"] / 100.0
    if combined >= gate:
        signal, confidence = "BUY", combined * 100.0
    elif combined <= (1.0 - gate):
        signal, confidence = "SELL", (1.0 - combined) * 100.0
    else:
        signal, confidence = "WAIT", max(combined, 1.0 - combined) * 100.0

    adx_scale = 0.82 if adx_now >= 30 else (1.15 if adx_now < 20 else 1.0)
    raw_sl_d = max(point_sz * 25, cur_atr * p["atr_mult"] * adx_scale)
    pull_d = cur_atr * p["pullback"] * (0.85 if adx_now >= 28 else 1.05)

    if signal == "BUY":
        normal_entry = ask_now
        golden_entry = round_mt5(ask_now - pull_d, digits)
        sl = round_mt5(max(golden_entry - spread_px - raw_sl_d * 1.45, min(swing_lo - point_sz * 10, golden_entry - spread_px - raw_sl_d * 0.7)), digits)
        tp_d = max(point_sz * 25, (golden_entry - spread_px) - sl) * p["rr"]
        tp1, tp2, tp3 = round_mt5(golden_entry + 0.5 * tp_d, digits), round_mt5(golden_entry + tp_d, digits), round_mt5(golden_entry + 1.5 * tp_d, digits)
    elif signal == "SELL":
        normal_entry = bid_now
        golden_entry = round_mt5(bid_now + pull_d, digits)
        sl = round_mt5(min(golden_entry + spread_px + raw_sl_d * 1.45, max(swing_hi + point_sz * 10, golden_entry + spread_px + raw_sl_d * 0.7)), digits)
        tp_d = max(point_sz * 25, sl - (golden_entry + spread_px)) * p["rr"]
        tp1, tp2, tp3 = round_mt5(golden_entry - 0.5 * tp_d, digits), round_mt5(golden_entry - tp_d, digits), round_mt5(golden_entry - 1.5 * tp_d, digits)
    else:
        normal_entry = ask_now if mtf_align >= 0 else bid_now
        golden_entry = round_mt5(normal_entry - pull_d if mtf_align >= 0 else normal_entry + pull_d, digits)
        sl = tp1 = tp2 = tp3 = None

    return {
        "signal": signal, "confidence": confidence,
        "golden_entry": golden_entry, "normal_entry": normal_entry,
        "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "issued_epoch_ms": epoch_10m * SIGNAL_TTL * 1000,
    }


@st.cache_data(ttl=SUMMARY_TTL, show_spinner=False)
def build_ai_market_summary(asset_key: str, tf: str, strategy_name: str, news_bias_val: float, ml_up: float, mtf_align: float, epoch_5m: int) -> dict:
    digits = ASSETS[asset_key]["mt5_digits"]
    c_now, _ = fetch_candles(asset_key, tf)
    d = compute_indicators(c_now)
    last = d.iloc[-1]
    prev_swing = float(d["Close"].iloc[-60]) if len(d) > 60 else float(d["Close"].iloc[0])
    cur_px = float(last["Close"])
    chg_pct = ((cur_px - prev_swing) / prev_swing * 100.0) if prev_swing else 0.0
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])
    rsi_v, adx_v, macd_v = float(last["RSI"]), float(last["ADX"]), float(last["MACD_Hist"])
    bb_v, sk_v, atr_v = float(last["BB_PctB"]), float(last["Stoch_K"]), float(last["ATR"])
    sup_v, res_v = float(last["Donch_Low"]), float(last["Donch_High"])
    rng_pct = (atr_v / cur_px * 100.0) if cur_px else 0.0

    score_24_48 = (ml_up - 0.5) * 2.0 + 0.35 * mtf_align + 0.45 * (news_bias_val / 0.35 if news_bias_val else 0.0)
    if score_24_48 >= 0.14 or (cur_px > e9 > e21 and e21 >= e50 * 0.998):
        trend_24_48 = "BUY TREND (24–48H)"
        thought = f"Price holds bullish structure ({chg_pct:+.2f}% lookback) with EMA9 > EMA21. Next 24–48h favors dip-buying toward {fmt_mt5(res_v, digits)}."
        rec = f"Favor BUY pullbacks via {strategy_name}; invalidation below {fmt_mt5(sup_v, digits)}."
    elif score_24_48 <= -0.14 or (cur_px < e9 < e21 and e21 <= e50 * 1.002):
        trend_24_48 = "SELL TREND (24–48H)"
        thought = f"Price stays under bearish EMA alignment ({chg_pct:+.2f}% lookback). Next 24–48h favors selling rallies toward {fmt_mt5(sup_v, digits)}."
        rec = f"Favor SELL rejections via {strategy_name}; invalidation above {fmt_mt5(res_v, digits)}."
    else:
        trend_24_48 = "NEUTRAL / RANGE (24–48H)"
        thought = f"EMAs are compressed ({chg_pct:+.2f}% lookback) between {fmt_mt5(sup_v, digits)} and {fmt_mt5(res_v, digits)}. Expect two-way rotation over 24–48h."
        rec = "Cut size in chop; wait for a clean break or Golden Entry confirmation."

    return {
        "trend_24_48": trend_24_48, "thought": thought, "rec": rec,
        "rsi": f"{rsi_v:.1f}", "adx": f"{adx_v:.1f}", "macd": f"{macd_v:+.3f}",
        "bb": f"{bb_v*100:.0f}%", "stoch": f"{sk_v:.0f}",
        "vol": f"{rng_pct:.2f}% ATR",
        "sr": f"{fmt_mt5(sup_v, digits)} / {fmt_mt5(res_v, digits)}",
    }


def render_slim_chart(df: pd.DataFrame, digits: int, tf_sec: int, is_light: bool):
    tail = df.tail(90).reset_index(drop=True)
    now_s = int(time.time())
    candles, ema9, ema21 = [], [], []
    for i, row in tail.iterrows():
        t_val = now_s - (len(tail) - 1 - i) * tf_sec
        candles.append({"time": t_val, "open": round(float(row["Open"]), digits), "high": round(float(row["High"]), digits), "low": round(float(row["Low"]), digits), "close": round(float(row["Close"]), digits)})
        ema9.append({"time": t_val, "value": round(float(row["EMA_9"]), digits)})
        ema21.append({"time": t_val, "value": round(float(row["EMA_21"]), digits)})

    bg = "#f8fafc" if is_light else "#090d16"
    fg = "#334155" if is_light else "#8b9bb4"
    grid = "rgba(15,23,42,0.06)" if is_light else "rgba(252,238,10,0.07)"
    up_col, dn_col = ("#059669", "#e11d48") if is_light else ("#00e5a0", "#ff2a6d")
    ema_col = "#b45309" if is_light else "#fcee0a"

    html = f"""
    <!DOCTYPE html><html><head>
      <script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
      <style>body{{margin:0;background:transparent;}}#lw_wrap{{height:198px;width:100%;border:1px solid rgba(252,238,10,0.22);background:{bg};}}</style>
    </head><body>
      <div id="lw_wrap"></div>
      <script>
        const el=document.getElementById('lw_wrap');
        const chart=LightweightCharts.createChart(el,{{width:el.clientWidth,height:198,layout:{{background:{{type:'solid',color:'{bg}'}},textColor:'{fg}',fontSize:10}},grid:{{vertLines:{{color:'{grid}'}},horzLines:{{color:'{grid}'}}}},rightPriceScale:{{borderVisible:false}},timeScale:{{borderVisible:false,timeVisible:true,secondsVisible:false}},crosshair:{{mode:0}}}});
        const cs=chart.addCandlestickSeries({{upColor:'{up_col}',downColor:'{dn_col}',borderUpColor:'{up_col}',borderDownColor:'{dn_col}',wickUpColor:'{up_col}',wickDownColor:'{dn_col}'}});
        cs.setData({json.dumps(candles)});
        chart.addLineSeries({{color:'{ema_col}',lineWidth:1.5,priceLineVisible:false}}).setData({json.dumps(ema9)});
        chart.addLineSeries({{color:'#38bdf8',lineWidth:1.2,priceLineVisible:false}}).setData({json.dumps(ema21)});
        chart.timeScale().fitContent();
        window.addEventListener('resize',()=>chart.applyOptions({{width:el.clientWidth}}));
      </script>
    </body></html>
    """
    components.html(html, height=205)


# --- Header Weather (Muar, Johor) + Clock ---
now_myt = datetime.now(MYT)
wx_lbl, wx_cond = fetch_muar_weather()
render_top_wx_clock(wx_lbl, wx_cond, c_yellow, is_light_ui)

# --- Market Status ---
active_market_for_bar = st.session_state.get("market_selector", "GOLD") or "GOLD"
s_col_top, s_time_top, s_rem_top = get_market_session_simple(ASSETS[active_market_for_bar]["session_mode"], now_myt)
st.markdown(f"<div class='cp-sess' style='border-left-color:{s_col_top};'><span style='color:{s_col_top};'>■ {s_time_top}</span><span>{s_rem_top}</span></div>", unsafe_allow_html=True)

# --- Selectors ---
hud_label("01", "Market")
asset_key = st.segmented_control("Market", list(ASSETS.keys()), default="GOLD", key="market_selector", format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['mt5_symbol']}", width="stretch", label_visibility="collapsed") or "GOLD"

hud_label("02", "Timeframe")
timeframe = st.segmented_control("Timeframe", TIMEFRAMES, default="1m", key="tf_selector", width="stretch", label_visibility="collapsed") or "1m"

hud_label("03", "Risk Level")
risk_profile = st.segmented_control("Risk Level", ["Low", "Mid", "High", "Scalper"], default="Mid", key="risk_selector", format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else ('🔴' if x == 'High' else '⚡'))} {x}", width="stretch", label_visibility="collapsed") or "Mid"

hud_label("04", "Account Type")
account_mode = st.segmented_control("Account Type", ["USD $", "USC ¢"], default="USD $", key="acc_mode_selector", width="stretch", label_visibility="collapsed") or "USD $"

asset_cfg = ASSETS[asset_key]
mt5_symbol, mt5_digits, mt5_point, mt5_spread_pts = asset_cfg["mt5_symbol"], asset_cfg["mt5_digits"], asset_cfg["mt5_point"], asset_cfg["mt5_spread_pts"]
mt5_spread_px = mt5_spread_pts * mt5_point
p = RISK_PRESETS[risk_profile]
risk_reward = p["rr"]
_, _, bar_secs = TF_CFG[timeframe]

now_epoch = int(time.time())
epoch_10m = now_epoch // SIGNAL_TTL
epoch_30m = now_epoch // LEARNING_TTL
epoch_5m = now_epoch // SUMMARY_TTL
epoch_24h = now_epoch // DAY_TTL
next_sig_epoch = (epoch_10m + 1) * SIGNAL_TTL
next_learn_epoch = (epoch_30m + 1) * LEARNING_TTL
next_sum_epoch = (epoch_5m + 1) * SUMMARY_TTL
next_reset_epoch = (epoch_24h + 1) * DAY_TTL

raw_df, _ = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)

best_by_combo, ml_up_prob, cv_acc, golden_score, top_indicators, mtf_align, best_entry_ind = learn_30m_matrix(
    asset_key, timeframe, risk_profile, news_bias, epoch_30m
)
strategy_name, best_hit_rate, _ = best_by_combo.get((asset_key, timeframe, risk_profile, account_mode), (STRATEGY_NAMES[0], 50.0, best_entry_ind))

latest_row = df.iloc[-1]
bid_price, tick_source = fetch_seed_bid(asset_key, round_mt5(float(latest_row["Close"]), mt5_digits))
ask_price = round_mt5(bid_price + mt5_spread_px, mt5_digits)

if "running_signal_log" not in st.session_state:
    st.session_state["running_signal_log"] = []

# --- 05: Live Feed ---
hud_label("05", "Live Feed")
render_live_bid_feed(bid_price, asset_cfg["accent"], mt5_symbol, asset_cfg["ws_stream"], mt5_digits, timeframe, bar_secs, tick_source, is_light_ui)

sig_pack = evaluate_10m_signal_pack(
    asset_key, timeframe, risk_profile, account_mode,
    strategy_name, ml_up_prob, mtf_align, news_weight, news_bias, epoch_10m,
)


@st.fragment(run_every=run_every_val)
def signal_section():
    hud_label("06", "Signal Indicator", target_epoch=next_sig_epoch, prefix="NEXT IN")
    render_signal_card_and_timer(mt5_symbol, sig_pack["signal"], sig_pack["confidence"], strategy_name, sig_pack["issued_epoch_ms"], c_yellow, is_light_ui)
    if sig_pack["sl"] is not None:
        st.markdown(
            f"""
            <div class="cp-levels">
                <div class="cp-lvl cp-lvl-exec"><div class="cp-lvl-k">GOLDEN</div><div class="cp-lvl-v" style="color:{c_yellow};">{fmt_mt5(sig_pack['golden_entry'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-entry"><div class="cp-lvl-k">ENTRY</div><div class="cp-lvl-v" style="color:{c_teal};">{fmt_mt5(sig_pack['normal_entry'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-sl"><div class="cp-lvl-k">SL</div><div class="cp-lvl-v" style="color:{c_sl};">{fmt_mt5(sig_pack['sl'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP1</div><div class="cp-lvl-v" style="color:{c_tp};">{fmt_mt5(sig_pack['tp1'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP2</div><div class="cp-lvl-v" style="color:{c_tp};">{fmt_mt5(sig_pack['tp2'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP3</div><div class="cp-lvl-v" style="color:{c_tp};">{fmt_mt5(sig_pack['tp3'], mt5_digits)}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


signal_section()

# Track running 10m signal snapshot
if sig_pack["signal"] in ("BUY", "SELL") and sig_pack["sl"] is not None:
    sig_id = f"{mt5_symbol}_{timeframe}_{risk_profile}_{sig_pack['signal']}_{sig_pack['issued_epoch_ms']}"
    log = st.session_state["running_signal_log"]
    if not any(x["id"] == sig_id for x in log):
        status_est, r_est = "OPEN", 0.0
        if sig_pack["signal"] == "BUY":
            if bid_price <= sig_pack["sl"]:
                status_est, r_est = "SL HIT", -1.0
            elif bid_price >= sig_pack["tp3"]:
                status_est, r_est = "TP HIT", risk_reward * 1.5
            elif bid_price >= sig_pack["tp1"]:
                status_est, r_est = "TP1 HIT", risk_reward * 0.5
        else:
            if ask_price >= sig_pack["sl"]:
                status_est, r_est = "SL HIT", -1.0
            elif ask_price <= sig_pack["tp3"]:
                status_est, r_est = "TP HIT", risk_reward * 1.5
            elif ask_price <= sig_pack["tp1"]:
                status_est, r_est = "TP1 HIT", risk_reward * 0.5
        log.append({"id": sig_id, "Weekday": now_myt.strftime("%a").upper(), "Asset": mt5_symbol, "TF": timeframe, "Risk": risk_profile, "Status": status_est, "R_PnL": r_est})
        st.session_state["running_signal_log"] = log[-200:]

run_df = pd.DataFrame(st.session_state["running_signal_log"])
perf_df = run_df[(run_df["Asset"] == mt5_symbol) & (run_df["TF"] == timeframe) & (run_df["Risk"] == risk_profile)].copy() if not run_df.empty else pd.DataFrame()

# --- 07: Performance ---
hud_label("07", "Performance", target_epoch=next_reset_epoch, prefix="RESET IN")
perf_view = st.segmented_control("Performance View", ["Today", "Weekly"], default="Today", key="perf_view_selector", width="stretch", label_visibility="collapsed") or "Today"
today_lbl = now_myt.strftime("%a").upper()

if perf_view == "Today":
    sub_t = perf_df[perf_df["Weekday"] == today_lbl] if not perf_df.empty else pd.DataFrame()
    tp_t = int(sub_t["Status"].isin(["TP HIT", "TP1 HIT"]).sum()) if len(sub_t) else 0
    sl_t = int((sub_t["Status"] == "SL HIT").sum()) if len(sub_t) else 0
    r_t = float(sub_t["R_PnL"].sum()) if len(sub_t) else 0.0
    wr_t = (tp_t / (tp_t + sl_t) * 100.0) if (tp_t + sl_t) > 0 else 0.0
    r_col = c_tp if r_t > 0 else (c_sl if r_t < 0 else "var(--cp-muted)")
    st.markdown(
        f"<div class='cp-today-grid'>"
        f"<div class='cp-today-box'><div class='cp-today-k'>WIN RATE</div><div class='cp-today-v' style='color:{c_yellow};'>{wr_t:.1f}%</div></div>"
        f"<div class='cp-today-box'><div class='cp-today-k'>NET R</div><div class='cp-today-v' style='color:{r_col};'>{r_t:+.2f}R</div></div>"
        f"<div class='cp-today-box'><div class='cp-today-k'>TP HIT</div><div class='cp-today-v' style='color:{c_tp};'>{tp_t}</div></div>"
        f"<div class='cp-today-box'><div class='cp-today-k'>SL HIT</div><div class='cp-today-v' style='color:{c_sl};'>{sl_t}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )
else:
    wk_cards = []
    for d in ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]:
        sub = perf_df[perf_df["Weekday"] == d] if not perf_df.empty else pd.DataFrame()
        tp_d = int(sub["Status"].isin(["TP HIT", "TP1 HIT"]).sum()) if len(sub) else 0
        sl_d = int((sub["Status"] == "SL HIT").sum()) if len(sub) else 0
        r_d = float(sub["R_PnL"].sum()) if len(sub) else 0.0
        wr_d = (tp_d / (tp_d + sl_d) * 100.0) if (tp_d + sl_d) > 0 else 0.0
        col = c_tp if r_d > 0 else (c_sl if r_d < 0 else "var(--cp-muted)")
        today_cls = " cp-wk-today" if d == today_lbl else ""
        wk_cards.append(f"<div class='cp-wk-box{today_cls}'><div class='cp-wk-d'>{d} · {wr_d:.0f}%</div><div class='cp-wk-v' style='color:{col};'>{r_d:+.2f}R</div><div class='cp-wk-sub'>{tp_d}TP/{sl_d}SL</div></div>")
    st.markdown(f"<div class='cp-wk-grid'>{''.join(wk_cards)}</div>", unsafe_allow_html=True)

# --- 08: Chart ---
hud_label("08", "Chart", f"{mt5_symbol} · {timeframe.upper()}")
render_slim_chart(df, mt5_digits, bar_secs, is_light_ui)

# --- 09: Ai Summary ---
summary_data = build_ai_market_summary(asset_key, timeframe, strategy_name, news_bias, ml_up_prob, mtf_align, epoch_5m)
hud_label("09", "Ai Summary", target_epoch=next_sum_epoch, prefix="REFRESH IN")
st.markdown(
    f"<div class='cp-summary'>"
    f"<div class='cp-summary-meta'>{summary_data['trend_24_48']} · {strategy_name.upper()}</div>"
    f"<div>{summary_data['thought']}</div>"
    f"<div class='cp-summary-grid'>"
    f"<div class='cp-sum-cell'><div class='cp-sum-k'>RSI / STOCH</div><div class='cp-sum-v'>{summary_data['rsi']} / {summary_data['stoch']}</div></div>"
    f"<div class='cp-sum-cell'><div class='cp-sum-k'>ADX / BB%</div><div class='cp-sum-v'>{summary_data['adx']} / {summary_data['bb']}</div></div>"
    f"<div class='cp-sum-cell'><div class='cp-sum-k'>MACD HIST</div><div class='cp-sum-v'>{summary_data['macd']}</div></div>"
    f"<div class='cp-sum-cell'><div class='cp-sum-k'>VOLATILITY</div><div class='cp-sum-v'>{summary_data['vol']}</div></div>"
    f"<div class='cp-sum-cell' style='grid-column:span 2;'><div class='cp-sum-k'>KEY SUPPORT / RESISTANCE</div><div class='cp-sum-v'>{summary_data['sr']}</div></div>"
    f"</div>"
    f"<div class='cp-summary-rec'>REC · {summary_data['rec']}</div>"
    f"</div>",
    unsafe_allow_html=True,
)

# --- 10: Ai Training Data Set ---
hud_label("10", "Ai Training Data Set", target_epoch=next_learn_epoch, prefix="RE-LEARN IN")
pred_bias = "BUY EDGE" if ml_up_prob >= 0.54 else ("SELL EDGE" if ml_up_prob <= 0.46 else "NEUTRAL")
st.markdown(
    f"<div class='cp-train-c'>"
    f"<div class='cp-train-box'><div class='cp-train-k'>Study Set</div><div class='cp-train-v'>{FIXED_RELEARN_WINDOW} bars · 3 Assets × 6 TFs</div></div>"
    f"<div class='cp-train-box'><div class='cp-train-k'>Skill / Strategy</div><div class='cp-train-v'>{strategy_name} ({best_hit_rate:.1f}%)</div></div>"
    f"<div class='cp-train-box'><div class='cp-train-k'>Entry Indicator</div><div class='cp-train-v'>{best_entry_ind} · {', '.join(top_indicators[:2])}</div></div>"
    f"<div class='cp-train-box'><div class='cp-train-k'>Entry Prediction</div><div class='cp-train-v'>{pred_bias} · ML {ml_up_prob*100:.1f}%</div></div>"
    f"<div class='cp-train-box' style='grid-column:1 / -1;'><div class='cp-train-k'>Judgment Score</div><div class='cp-train-v'>{golden_score:.0f}/100 · CV {cv_acc:.1f}% · MTF {mtf_align:+.2f}</div></div>"
    f"</div>",
    unsafe_allow_html=True,
)

# --- 11: Telemetry (IP, OS & Version, Hardware) ---
hud_label("11", "Telemetry", "CLIENT + EDGE")
ip_meta = fetch_server_ip_meta()
render_telemetry_card(ip_meta["ip"], ip_meta["loc"], ip_meta["host_os"], is_light_ui)

# Sync all inline countdown labels every second without layout shift
components.html(
    """
    <script>
      (function(){
        const doc = window.parent.document;
        function tickAll(){
          const now = Math.floor(Date.now()/1000);
          doc.querySelectorAll('.cp-meta[data-target]').forEach(el=>{
            const rem = Math.max(0, parseInt(el.dataset.target, 10) - now);
            const h = Math.floor(rem/3600), m = Math.floor((rem%3600)/60), s = rem%60;
            const p = n => String(n).padStart(2,'0');
            const txt = h>0 ? `${p(h)}:${p(m)}:${p(s)}` : `${p(m)}:${p(s)}`;
            el.textContent = `${el.dataset.prefix} ${txt}`;
          });
        }
        tickAll();
        if (!window.parent.__jatCdTimer) window.parent.__jatCdTimer = setInterval(tickAll, 1000);
      })();
    </script>
    """,
    height=0,
)

# --- Bottom Header (No LIVE badge) ---
st.markdown(
    f"<div class='cp-hdr'>"
    f"<div class='cp-brand'>J.A.T // <span style='color:{c_yellow};'>Ai Signal</span></div>"
    f"<span class='cp-ver-pill'>{APP_VERSION}</span>"
    f"</div>",
    unsafe_allow_html=True,
)

if st.button("↻ REFRESH", key="floating_refresh_btn"):
    fetch_candles.clear()
    fetch_muar_weather.clear()
    fetch_server_ip_meta.clear()
    learn_30m_matrix.clear()
    build_ai_market_summary.clear()
    evaluate_10m_signal_pack.clear()
    st.rerun()
