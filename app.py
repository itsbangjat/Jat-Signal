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

APP_VERSION = "v2.52-alpha"
MYT = timezone(timedelta(hours=8))
FIXED_RELEARN_WINDOW = 160
SIGNAL_TTL = 600
LEARNING_TTL = 1800
SUMMARY_TTL = 300
PERF_RESET_WINDOW_SECS = 7 * 86400

MUAR_LAT = 2.0442
MUAR_LON = 102.5689

CP_YELLOW = "#fcee0a"
CP_TEAL = "#2dd4bf"
CP_OPEN_GREEN = "#00e676"  # Green when market is open
CP_LIVE_RED = "#ff1744"    # Red for session LIVE pill
CP_EMBER = "#ff4500"       # Ember red for timeframe bar gradient end
CP_TP = "#00a8ff"          # Bright blue for TP boxes
CP_SL = "#ff1744"          # Bright red for SL box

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
        "pip_scale": 18.0,
        "accent": CP_YELLOW, "icon": "🥇", "session_mode": "futures_cme",
        "base": 3658.03, "crypto": False,
        "macro_bias": "Core PCE Watch · Thin Holiday Liquidity",
        "key_levels": "Sup 3590 · Res 3875–3912",
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "mt5_symbol": "BTCUSD",
        "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "pip_scale": 25.0,
        "accent": CP_YELLOW, "icon": "₿", "session_mode": "crypto_24_7",
        "base": 46425.72, "crypto": True,
        "macro_bias": "Post-Selloff Rebound · Rate & USD Headwinds",
        "key_levels": "Sup 40,860–45,900 · Res 50,000",
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "mt5_symbol": "USOIL",
        "ws_stream": "", "ws_label": "REST",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "pip_scale": 12.0,
        "accent": CP_YELLOW, "icon": "🛢️", "session_mode": "futures_cme",
        "base": 80.50, "crypto": False,
        "macro_bias": "Gulf Tanker Risk vs. IEA Surplus Balance",
        "key_levels": "Sup 75.17 · Res 81.98–86.19",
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
        return CP_OPEN_GREEN, "OPEN · 24/7", "LIVE"
    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return CP_OPEN_GREEN, "OPEN · 06:00 AM", _fmt_remaining(close_today - now_myt)
        return CP_SL, "CLOSED · MON 07:00 AM", _fmt_remaining(day_start + timedelta(days=2, hours=7) - now_myt)
    if wd == 6:
        return CP_SL, "CLOSED · MON 07:00 AM", _fmt_remaining(day_start + timedelta(days=1, hours=7) - now_myt)
    if wd == 0 and now_myt < open_today:
        return CP_SL, "CLOSED · 07:00 AM", _fmt_remaining(open_today - now_myt)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return CP_YELLOW, "CLOSED · 07:00 AM", _fmt_remaining(open_today - now_myt)
    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return CP_OPEN_GREEN, "OPEN · 06:00 AM", _fmt_remaining(next_close - now_myt)


def get_7d_post_close_reset_cycle(now_myt: datetime) -> int:
    """Return a 7-day cycle id that increments after market close (Sat 06:00 MYT)."""
    days_since_sat = (now_myt.weekday() - 5) % 7
    last_sat_6am = (now_myt - timedelta(days=days_since_sat)).replace(
        hour=6, minute=0, second=0, microsecond=0
    )
    if now_myt < last_sat_6am:
        last_sat_6am -= timedelta(days=7)
    anchor = datetime(2026, 1, 3, 6, 0, 0, tzinfo=MYT)
    return max(0, int((last_sat_6am - anchor).total_seconds() // PERF_RESET_WINDOW_SECS))


def hud_label(
    code: str,
    title: str,
    meta: str = "",
    target_epoch: int | None = None,
    prefix: str = "",
    spacing: str = "",
):
    if target_epoch is not None:
        uid = f"cd_{code}_{target_epoch}"
        meta_html = f"<span id='{uid}' class='cp-meta' data-target='{target_epoch}' data-prefix='{prefix}'>{prefix} --:--</span>"
    else:
        meta_html = f"<span class='cp-meta'>{meta}</span>" if meta else ""
    cls = f"cp-sec {spacing}".strip()
    st.markdown(
        f"<div class='{cls}'><span class='cp-code'>{code}</span><span class='cp-title'>{title}</span>{meta_html}</div>",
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


def render_top_wx_clock(wx_label: str, wx_cond: str, accent_color: str):
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Orbitron:wght@700;800&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .wx {{
          display:flex; justify-content:space-between; align-items:center; gap:8px;
          background:
            radial-gradient(ellipse 90% 60% at 15% 0%, rgba(252,238,10,0.14), transparent 60%),
            repeating-linear-gradient(0deg, rgba(252,238,10,0.025) 0px, rgba(252,238,10,0.025) 1px, transparent 1px, transparent 4px),
            linear-gradient(180deg, #090c12 0%, #020305 60%, #000000 100%);
          border-left:4px solid {accent_color};
          border-top:1px solid rgba(252,238,10,0.42); border-right:1px solid rgba(252,238,10,0.16); border-bottom:1px solid rgba(252,238,10,0.22);
          clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 10px 100%, 0 calc(100% - 10px));
          box-shadow:inset 0 1px 0 rgba(252,238,10,0.14);
          padding:7px 12px; color:#e6edf7;
        }}
        .wx-l {{ display:flex; align-items:center; gap:7px; font-size:0.68rem; font-weight:700; white-space:nowrap; }}
        .wx-tag {{ font-size:0.54rem; color:#8b9bb4; border:1px solid rgba(252,238,10,0.25); padding:1px 5px; }}
        .wx-clk {{ font-family:'Orbitron',sans-serif; font-size:0.78rem; font-weight:800; color:{accent_color}; white-space:nowrap; }}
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
    components.html(html, height=44)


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
    return fallback_bid, cfg["ws_label"] or "REST"


def render_live_bid_feed(seed_bid, accent, mt5_symbol, ws_stream, digits, tf_str, bar_secs):
    seed_str = fmt_mt5(seed_bid, digits)
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Orbitron:wght@700;900&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:#eef3fa; font-variant-numeric:tabular-nums; }}
        .cp-feed {{
          position:relative;
          background:
            repeating-linear-gradient(0deg, rgba(255,255,255,0.02) 0px, rgba(255,255,255,0.02) 1px, transparent 1px, transparent 4px),
            linear-gradient(180deg, #090c12 0%, #020305 55%, #000000 100%);
          border-left:4px solid {CP_TEAL};
          border-top:1px solid rgba(255,255,255,0.12);
          border-right:1px solid rgba(255,255,255,0.08);
          border-bottom:1px solid rgba(255,255,255,0.10);
          clip-path:polygon(0 0, calc(100% - 16px) 0, 100% 16px, 100% 100%, 14px 100%, 0 calc(100% - 14px));
          padding:11px 14px 12px 14px;
          transition:border-left-color 0.14s ease;
        }}
        .cp-feed.is-up {{ border-left-color:{CP_TEAL}; }}
        .cp-feed.is-dn {{ border-left-color:{CP_SL}; }}
        .top-row {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }}
        .sym {{
          font-family:'Orbitron',sans-serif; font-size:0.72rem; font-weight:800;
          letter-spacing:0.12em; color:#eef3fa;
        }}
        .price-line {{ display:flex; align-items:baseline; gap:10px; margin-top:4px; }}
        .bid {{
          font-family:'Orbitron',sans-serif; font-size:1.88rem; font-weight:900;
          line-height:1.08; color:{CP_TEAL}; letter-spacing:0.02em;
          transition:color 0.14s ease;
        }}
        .cp-feed.is-up .bid {{ color:{CP_TEAL}; }}
        .cp-feed.is-dn .bid {{ color:{CP_SL}; }}
        .delta {{
          display:none;
          font-size:0.76rem; font-weight:700; letter-spacing:0.04em;
          background:none; border:none; padding:0;
          transition:color 0.14s ease;
        }}
        .cp-feed.is-up .delta {{ display:inline; color:{CP_TEAL}; }}
        .cp-feed.is-dn .delta {{ display:inline; color:{CP_SL}; }}
        .cd-pill {{
          font-family:'JetBrains Mono',monospace; font-size:0.78rem; font-weight:700;
          color:#eef3fa; background:rgba(0,0,0,0.88);
          border:1px solid rgba(255,255,255,0.22); padding:5px 10px;
          clip-path:polygon(0 0, calc(100% - 7px) 0, 100% 7px, 100% 100%, 0 100%);
          white-space:nowrap;
        }}
        .bar-wrap {{
          margin-top:10px; display:flex; align-items:center; gap:9px;
          background:rgba(0,0,0,0.72); border:1px solid rgba(255,255,255,0.10);
          padding:5px 9px;
        }}
        .bar-lbl {{
          font-size:0.62rem; font-weight:700; letter-spacing:0.08em;
          color:#eef3fa; white-space:nowrap;
        }}
        .track {{ flex:1; height:6px; background:rgba(15,23,42,0.95); overflow:hidden; }}
        .fill {{
          height:100%; width:0%;
          background:linear-gradient(90deg, {CP_TEAL} 0%, {CP_SL} 100%);
          transition:width 0.3s linear;
        }}
      </style>
    </head><body>
      <div id="feed_box" class="cp-feed is-up">
        <div class="top-row">
          <div>
            <div class="sym">{mt5_symbol}</div>
            <div class="price-line">
              <span id="bid_val" class="bid">{seed_str}</span>
              <span id="bid_delta" class="delta"></span>
            </div>
          </div>
          <span id="cd_txt" class="cd-pill">00:00</span>
        </div>
        <div class="bar-wrap">
          <span class="bar-lbl">{tf_str.upper()} CLOSE</span>
          <div class="track"><div id="bar" class="fill"></div></div>
        </div>
      </div>
      <script>
        const digits={digits}, barSec={bar_secs}, wsStream="{ws_stream}";
        let lastBid=parseFloat("{seed_str}");
        const boxEl=document.getElementById("feed_box");
        const bidEl=document.getElementById("bid_val");
        const deltaEl=document.getElementById("bid_delta");
        const cdEl=document.getElementById("cd_txt");
        function applyBid(nextBid){{
          if(!Number.isFinite(nextBid)) return;
          const diff=nextBid-lastBid;
          bidEl.textContent=nextBid.toFixed(digits);
          if(diff>0){{
            boxEl.classList.remove("is-dn");
            boxEl.classList.add("is-up");
            deltaEl.textContent="▲ +"+Math.abs(diff).toFixed(digits);
          }} else if(diff<0){{
            boxEl.classList.remove("is-up");
            boxEl.classList.add("is-dn");
            deltaEl.textContent="▼ -"+Math.abs(diff).toFixed(digits);
          }}
          lastBid=nextBid;
        }}
        function tickBar(){{
          const now=Math.floor(Date.now()/1000), el=now%barSec, rem=barSec-el;
          document.getElementById("bar").style.width=Math.min(100,(el/barSec)*100).toFixed(1)+"%";
          const h=Math.floor(rem/3600), m=Math.floor((rem%3600)/60), s=rem%60;
          cdEl.textContent=h>0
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
    components.html(html, height=114)


def render_signal_card_and_timer(symbol, signal, confidence, strategy, issued_epoch_ms, label_color):
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Orbitron:wght@700;900&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums; }}
        .sig {{
          display:flex; justify-content:space-between; align-items:center; gap:10px;
          background:
            radial-gradient(ellipse 90% 60% at 15% 0%, rgba(252,238,10,0.14), transparent 60%),
            repeating-linear-gradient(0deg, rgba(252,238,10,0.025) 0px, rgba(252,238,10,0.025) 1px, transparent 1px, transparent 4px),
            linear-gradient(180deg, #090c12 0%, #020305 60%, #000000 100%);
          border-left:4px solid {label_color};
          border-top:1px solid {label_color}; border-right:1px solid rgba(252,238,10,0.20); border-bottom:1px solid rgba(252,238,10,0.20);
          box-shadow:inset 0 1px 0 rgba(252,238,10,0.14);
          padding:8px 12px;
          clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% calc(100% - 10px), calc(100% - 10px) 100%, 0 100%);
        }}
        .sym {{ font-size:0.56rem; color:#8b9bb4; }}
        .dir {{ font-family:'Orbitron',sans-serif; font-size:1.28rem; font-weight:900; color:{label_color}; line-height:1.1; }}
        .r {{ text-align:right; }}
        .conf {{ font-size:0.74rem; font-weight:700; color:{label_color}; }}
        .strat {{ font-size:0.58rem; color:#e6edf7; }}
        .clk {{ font-size:0.54rem; color:#8b9bb4; }}
        .strip {{
          display:flex; justify-content:space-between; align-items:center;
          background:
            repeating-linear-gradient(0deg, rgba(252,238,10,0.02) 0px, rgba(252,238,10,0.02) 1px, transparent 1px, transparent 4px),
            linear-gradient(180deg, #090c12 0%, #000000 100%);
          border-left:2px solid {label_color};
          border-top:1px solid rgba(252,238,10,0.16); border-right:1px solid rgba(252,238,10,0.12); border-bottom:1px solid rgba(252,238,10,0.12);
          clip-path:polygon(0 0, 100% 0, 100% 100%, 8px 100%, 0 calc(100% - 8px));
          padding:3px 10px; margin-top:2px; margin-bottom:0; font-size:0.58rem; color:#8b9bb4;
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
    components.html(html, height=86)


def render_perf_table_hud(market_rows: list[dict], archive_json: str, reset_cycle: int):
    rows_html = []
    for r in market_rows:
        p_val = float(r["pips"])
        p_str = f"{p_val:+.1f}" if p_val != 0 else "0.0"
        p_col = CP_TEAL if p_val > 0 else (CP_SL if p_val < 0 else "#cbd5e1")
        act_cls = " pt-row is-active" if r["is_active"] else " pt-row"
        rows_html.append(
            f"<div class='{act_cls}'>"
            f"<div class='pt-hdr'>"
            f"<span>{r['icon']} <b>{r['label']}</b> <small>{r['symbol']}</small></span>"
            f"<span class='pt-wr'>WIN {r['wr']}</span>"
            f"</div>"
            f"<div class='pt-cells'>"
            f"<div class='pt-c'><small>PIPS</small><span style='color:{p_col};'>{p_str}</span></div>"
            f"<div class='pt-c'><small>WIN</small><span style='color:{CP_YELLOW};'>{r['wr']}</span></div>"
            f"<div class='pt-c'><small>SIGNAL</small><span style='color:{CP_TP};'>{r['sig']}</span></div>"
            f"<div class='pt-c'><small>TP HIT</small><span style='color:{CP_OPEN_GREEN};'>{r['tp_hit']}</span></div>"
            f"<div class='pt-c'><small>SL HIT</small><span style='color:{CP_SL};'>{r['sl_hit']}</span></div>"
            f"<div class='pt-c'><small>BREAK EVEN</small><span style='color:{CP_TEAL};'>{r['be_cnt']}</span></div>"
            f"</div>"
            f"</div>"
        )

    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700;800&family=Orbitron:wght@700;800;900&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:#e6edf7; font-variant-numeric:tabular-nums; }}
        .pt-list {{ display:grid; grid-template-columns:1fr; gap:18px; padding:4px 0 6px 0; }}
        .pt-row {{
          background:
            radial-gradient(ellipse 90% 60% at 15% 0%, rgba(252,238,10,0.12), transparent 60%),
            repeating-linear-gradient(0deg, rgba(252,238,10,0.022) 0px, rgba(252,238,10,0.022) 1px, transparent 1px, transparent 4px),
            linear-gradient(180deg, #090c12 0%, #020305 65%, #000000 100%);
          border-left:4px solid rgba(252,238,10,0.48);
          border-top:1px solid rgba(252,238,10,0.22);
          border-right:1px solid rgba(252,238,10,0.14);
          border-bottom:1px solid rgba(252,238,10,0.16);
          clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 10px 100%, 0 calc(100% - 10px));
          padding:18px 16px 20px 16px;
        }}
        .pt-row.is-active {{
          border-left-color:{CP_YELLOW};
          border-top-color:rgba(252,238,10,0.46);
        }}
        .pt-hdr {{
          display:flex; justify-content:space-between; align-items:center; gap:10px;
          margin-bottom:14px; font-size:0.82rem;
        }}
        .pt-hdr b {{ color:{CP_YELLOW}; font-family:'Orbitron',sans-serif; font-size:0.80rem; letter-spacing:0.05em; }}
        .pt-hdr small {{ color:#8b9bb4; font-size:0.68rem; }}
        .pt-wr {{
          font-family:'Orbitron',sans-serif; font-size:0.84rem; font-weight:900;
          color:{CP_YELLOW}; border:1px solid rgba(252,238,10,0.34);
          background:rgba(252,238,10,0.08); padding:3px 10px;
        }}
        .pt-cells {{ display:grid; grid-template-columns:repeat(6,1fr); gap:8px; }}
        @media (max-width:560px) {{ .pt-cells {{ grid-template-columns:repeat(3,1fr); }} }}
        .pt-c {{
          background:rgba(0,0,0,0.78); border:1px solid rgba(255,255,255,0.11);
          padding:13px 6px; text-align:center;
        }}
        .pt-c small {{ display:block; font-size:0.56rem; color:#8b9bb4; letter-spacing:0.06em; }}
        .pt-c span {{ display:block; font-family:'Orbitron',sans-serif; font-size:0.98rem; font-weight:800; margin-top:5px; }}
      </style>
    </head><body>
      <div class="pt-list">{''.join(rows_html)}</div>
      <script>
        try {{
          const key = "jat_perf_archive_v1";
          const cycleKey = "jat_perf_cycle_v1";
          const curCycle = {reset_cycle};
          const incoming = {archive_json};
          const savedCycle = parseInt(localStorage.getItem(cycleKey) || "-1", 10);
          let prev = [];
          if (savedCycle !== curCycle) {{
            localStorage.setItem(cycleKey, String(curCycle));
          }} else {{
            const prevRaw = localStorage.getItem(key);
            prev = prevRaw ? JSON.parse(prevRaw) : [];
          }}
          const map = new Map();
          for (const item of prev) {{ if (item && item.id) map.set(item.id, item); }}
          for (const item of incoming) {{ if (item && item.id) map.set(item.id, item); }}
          localStorage.setItem(key, JSON.stringify(Array.from(map.values())));
        }} catch (e) {{}}
      </script>
    </body></html>
    """
    components.html(html, height=625)


# --- Sidebar (Dark-only, no theme picker) ---
st.sidebar.header("Config")
news_weight = st.sidebar.slider("News (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "Bias", [-0.35, 0.0, 0.35], index=1,
    format_func=lambda v: "-0.35" if v < 0 else ("+0.35" if v > 0 else "0.00"),
)
auto_refresh = st.sidebar.selectbox("Sync", ["Off", "30s", "1m", "5m"], index=1)
run_every_val = None if auto_refresh == "Off" else auto_refresh

# --- J.A.T // Ai Signal Theme Stylesheet ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            --cp-bg: radial-gradient(ellipse 95% 32% at 50% 0%, rgba(252, 238, 10, 0.12) 0%, rgba(252, 238, 10, 0.03) 38%, rgba(0, 0, 0, 0) 72%),
                     linear-gradient(180deg, #070600 0%, #020202 28%, #000000 100%);
            --cp-hud-surface:
                radial-gradient(ellipse 90% 60% at 15% 0%, rgba(252,238,10,0.14), transparent 60%),
                repeating-linear-gradient(0deg, rgba(252,238,10,0.025) 0px, rgba(252,238,10,0.025) 1px, transparent 1px, transparent 4px),
                linear-gradient(180deg, #090c12 0%, #020305 60%, #000000 100%);
            --cp-panel: rgba(10, 13, 20, 0.95);
            --cp-ink: #e6edf7; --cp-muted: #8b9bb4;
            --cp-line: rgba(252, 238, 10, 0.24);
            --cp-yellow: {CP_YELLOW}; --cp-teal: {CP_TEAL}; --cp-tp: {CP_TP}; --cp-sl: {CP_SL};
            background: var(--cp-bg) !important; color: var(--cp-ink);
            font-family: 'Inter', sans-serif; font-variant-numeric: tabular-nums;
        }}
        .block-container {{ max-width: 720px; padding: 0.65rem 0.7rem 4.5rem 0.7rem; }}
        .cp-hdr {{
            display:flex; justify-content:space-between; align-items:center;
            background: var(--cp-hud-surface);
            border-left:4px solid var(--cp-yellow); border-top:1px solid rgba(252,238,10,0.42); border-bottom:2px solid var(--cp-yellow);
            box-shadow:inset 0 1px 0 rgba(252,238,10,0.14);
            padding:12px 14px; margin-top:18px;
            clip-path:polygon(0 0, calc(100% - 18px) 0, 100% 18px, 100% 100%, 10px 100%, 0 calc(100% - 10px));
        }}
        .cp-ver-pill {{ font-family:'JetBrains Mono',monospace; font-size:0.60rem; font-weight:700; color:var(--cp-ink); background:rgba(255,255,255,0.05); border:1px solid var(--cp-line); padding:3px 7px; }}
        .cp-brand {{ font-family:'Orbitron',sans-serif; font-size:0.94rem; font-weight:900; letter-spacing:0.06em; }}
        .cp-sess {{
            display:flex; justify-content:space-between; align-items:center;
            background: var(--cp-hud-surface);
            border-left:4px solid var(--cp-yellow);
            border-top:1px solid var(--cp-line); border-right:1px solid var(--cp-line); border-bottom:1px solid var(--cp-line);
            box-shadow:inset 0 1px 0 rgba(252,238,10,0.14);
            clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 10px 100%, 0 calc(100% - 10px));
            padding:10px 14px; margin:7px 0 7px 0;
            font-family:'Orbitron',sans-serif; font-size:0.84rem; font-weight:800;
        }}
        .cp-live-pill {{
            color:{CP_LIVE_RED}; border:1px solid rgba(255,23,68,0.45);
            background:rgba(255,23,68,0.10); padding:2px 8px; font-size:0.68rem; letter-spacing:0.06em;
        }}
        .cp-sec {{ display:flex; align-items:center; gap:8px; margin:16px 0 7px 0; width:100%; }}
        .cp-sec-tight {{ margin:7px 0 4px 0; }}
        .cp-sec-wide {{ margin:24px 0 8px 0; }}
        .cp-code {{ font-family:'JetBrains Mono',monospace; font-size:0.60rem; font-weight:700; color:var(--cp-yellow); flex:0 0 auto; }}
        .cp-title {{ font-family:'Orbitron',sans-serif; font-size:0.66rem; font-weight:800; letter-spacing:0.10em; text-transform:uppercase; flex:0 0 auto; }}
        .cp-meta {{ margin-left:auto; font-family:'JetBrains Mono',monospace; font-size:0.58rem; color:var(--cp-muted); white-space:nowrap; }}
        .cp-levels {{ display:grid; grid-template-columns:repeat(6,1fr); gap:4px; margin:-12px 0 6px 0; position:relative; z-index:2; }}
        @media (max-width:640px) {{ .cp-levels {{ grid-template-columns:repeat(3,1fr); }} }}
        .cp-lvl {{
            background: var(--cp-hud-surface); border:1px solid var(--cp-line);
            box-shadow:inset 0 1px 0 rgba(252,238,10,0.12);
            clip-path:polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%);
            padding:7px 4px; text-align:center;
        }}
        .cp-lvl-exec {{ border-color:var(--cp-yellow); }}
        .cp-lvl-entry {{ border-color:var(--cp-teal); box-shadow:inset 0 1px 0 rgba(45,212,191,0.18); }}
        .cp-lvl-tp {{ border-color:{CP_TP}; box-shadow:inset 0 1px 0 rgba(0,168,255,0.20); }}
        .cp-lvl-sl {{ border-color:{CP_SL}; box-shadow:inset 0 1px 0 rgba(255,23,68,0.22); }}
        .cp-lvl-k {{ font-family:'JetBrains Mono',monospace; font-size:0.52rem; color:var(--cp-muted); letter-spacing:0.05em; }}
        .cp-lvl-v {{ font-family:'JetBrains Mono',monospace; font-size:0.82rem; font-weight:700; margin-top:2px; }}
        .cp-summary-top {{
            display:flex; justify-content:space-between; align-items:center; gap:8px;
            margin:4px 0 10px 0; flex-wrap:wrap;
        }}
        .cp-summary-meta {{ font-family:'JetBrains Mono',monospace; font-size:0.60rem; font-weight:700; color:var(--cp-yellow); }}
        .cp-action-pill {{ font-family:'Orbitron',sans-serif; font-size:0.62rem; font-weight:900; letter-spacing:0.06em; padding:3px 10px; border:1px solid; }}
        .cp-mkt-cards {{ display:grid; grid-template-columns:1fr; gap:12px; margin:6px 0 12px 0; font-family:'JetBrains Mono',monospace; font-size:0.60rem; }}
        .cp-mkt-card {{
            background: var(--cp-hud-surface);
            border-left:4px solid var(--cp-yellow);
            border-top:1px solid rgba(252,238,10,0.26);
            border-right:1px solid rgba(252,238,10,0.14);
            border-bottom:1px solid rgba(252,238,10,0.18);
            clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 10px 100%, 0 calc(100% - 10px));
            padding:13px 14px 14px 14px;
        }}
        .cp-mkt-card.is-active {{ border-top-color:rgba(252,238,10,0.48); }}
        .cp-mkt-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; font-weight:700; font-size:0.66rem; }}
        .cp-mkt-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:8px; }}
        @media (max-width:560px) {{ .cp-mkt-grid {{ grid-template-columns:1fr; }} }}
        .cp-mkt-kv {{ background:rgba(0,0,0,0.68); border:1px solid rgba(255,255,255,0.08); padding:6px 8px; font-size:0.54rem; color:var(--cp-muted); }}
        .cp-mkt-kv b {{ display:block; color:var(--cp-ink); font-size:0.60rem; margin-top:2px; }}
        .cp-mkt-sub {{ color:var(--cp-muted); margin-top:7px; font-size:0.56rem; line-height:1.4; }}
        .cp-summary-rec {{
            margin-top:4px; padding:11px 13px;
            background:rgba(9,12,18,0.92);
            border-left:3px solid var(--cp-teal);
            border-top:1px solid rgba(45,212,191,0.22);
            font-family:'JetBrains Mono',monospace; font-size:0.62rem; line-height:1.48;
        }}
        .cp-train-c {{ display:grid; grid-template-columns:repeat(2,1fr); gap:6px; margin:4px 0 10px 0; font-family:'JetBrains Mono',monospace; }}
        @media (max-width:560px) {{ .cp-train-c {{ grid-template-columns:1fr; }} }}
        .cp-train-box {{
            background: var(--cp-hud-surface); border:1px solid var(--cp-line);
            box-shadow:inset 0 1px 0 rgba(252,238,10,0.12);
            clip-path:polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
            padding:9px 11px;
        }}
        .cp-train-k {{ font-size:0.54rem; color:var(--cp-muted); text-transform:uppercase; }}
        .cp-train-v {{ font-size:0.72rem; font-weight:700; color:var(--cp-ink); margin-top:3px; }}
        div[data-testid="stSegmentedControl"] {{ margin-bottom: 4px; }}
        div[data-testid="stSegmentedControl"] button {{
            border-radius:0 !important; font-family:'JetBrains Mono',monospace !important;
            font-size:0.64rem !important;
            background: var(--cp-hud-surface) !important;
            border-color:var(--cp-line) !important; padding:0.28rem 0.42rem !important;
            clip-path:polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 0 100%) !important;
            transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
        }}
        div[data-testid="stSegmentedControl"] button:hover {{
            border-color:{CP_YELLOW} !important;
        }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
        div[data-testid="stSegmentedControl"] button[data-selected="true"] {{
            background:{CP_YELLOW} !important; border:1px solid {CP_YELLOW} !important; color:#070a12 !important; font-weight:800 !important;
        }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
        div[data-testid="stSegmentedControl"] button[data-selected="true"] * {{
            color:#070a12 !important;
        }}
        .st-key-floating_refresh_btn {{ position:fixed; bottom:16px; left:16px; z-index:9999; width:auto !important; }}
        .st-key-floating_refresh_btn button {{
            width:auto !important; padding:8px 15px !important; border-radius:0 !important;
            background:{CP_YELLOW} !important; color:#070a12 !important; border:1px solid {CP_YELLOW} !important;
            font-family:'Orbitron',sans-serif !important; font-size:0.68rem !important; font-weight:900 !important;
            clip-path:polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
            box-shadow:0 6px 20px rgba(0,0,0,0.65);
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

    model_name = "STANDARD BAR"
    bias = 0.0
    if c > o and pc < po and c >= po and o <= pc:
        model_name, bias = "BULLISH ENGULFING", 0.07
    elif c < o and pc > po and c <= po and o >= pc:
        model_name, bias = "BEARISH ENGULFING", -0.07
    elif lower_wick >= 2.0 * body and body / rng <= 0.35:
        model_name, bias = "HAMMER / PIN BUY", 0.05
    elif upper_wick >= 2.0 * body and body / rng <= 0.35:
        model_name, bias = "SHOOTING STAR SELL", -0.05
    elif h <= ph and l >= pl:
        model_name, bias = "INSIDE BAR COIL", 0.0
    elif body / rng <= 0.12:
        model_name, bias = "DOJI INDECISION", 0.0
    else:
        model_name = "BULL IMPULSE" if c > o else "BEAR IMPULSE"
        bias = 0.025 if c > o else -0.025

    recent_bull = int((d["Close"] > d["Open"]).sum())
    recent_bear = int((d["Close"] < d["Open"]).sum())
    return {
        "model": model_name,
        "bias": bias,
        "ratio_12b": f"{recent_bull}B / {recent_bear}S",
        "body_pct": round((body / rng) * 100.0, 1),
    }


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


def evolve_confidence(state_key: str, epoch_30m: int, raw_conf: float) -> tuple[float, float, int]:
    history = st.session_state.setdefault("relearn_conf_history", {})
    prev_entry = history.get(state_key)
    if prev_entry is None:
        evolved = float(np.clip(raw_conf, 45.0, 98.5))
        history[state_key] = {"epoch": epoch_30m, "conf": evolved, "prev": evolved, "cycles": 1}
        return evolved, evolved, 1

    prev_conf = float(prev_entry["conf"])
    cycles = int(prev_entry["cycles"])
    if int(prev_entry["epoch"]) != epoch_30m:
        cycles += 1
        candidate = max(raw_conf, prev_conf + 0.8)
        evolved = float(np.clip(candidate, prev_conf + 0.4, 98.8))
        history[state_key] = {"epoch": epoch_30m, "conf": evolved, "prev": prev_conf, "cycles": cycles}
        return evolved, prev_conf, cycles

    return prev_conf, float(prev_entry["prev"]), cycles


@st.cache_data(ttl=LEARNING_TTL, show_spinner=False)
def learn_30m_matrix(active_key: str, tf: str, risk_key: str, account_mode: str, news_bias_val: float, epoch_30m: int):
    best_by_combo, mtf_biases, asset_studies = {}, [], {}
    d1_bias = 0.0
    for k, cfg_k in ASSETS.items():
        spread_px_k = cfg_k["mt5_spread_pts"] * cfg_k["mt5_point"]
        k_tf_biases = []
        for tf_scan in TIMEFRAMES:
            c_scan, _ = fetch_candles(k, tf_scan)
            d_scan = compute_indicators(c_scan)
            b_tf = float(np.sign(float(d_scan["EMA_Spread"].iloc[-1]) + 0.002 * (float(d_scan["RSI"].iloc[-1]) - 50.0) / 50.0))
            k_tf_biases.append(b_tf)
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
        asset_studies[k] = {
            "symbol": cfg_k["mt5_symbol"],
            "label": cfg_k["label"],
            "strategy": top_s_k,
            "hit": hit_k,
            "ind": ind_k,
            "mtf_score": float(np.mean(k_tf_biases)) if k_tf_biases else 0.0,
        }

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
    asset_key: str,
    tf: str,
    risk_key: str,
    account_mode: str,
    fallback_strategy: str,
    ml_up_prob: float,
    mtf_align: float,
    d1_bias: float,
    mtf_skill: str,
    mtf_ready_pct: float,
    news_weight_val: int,
    news_bias_val: float,
    epoch_10m: int,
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
    swing_hi = float(last["Swing_High"])
    swing_lo = float(last["Swing_Low"])
    adx_now = float(last["ADX"])
    rsi_now = float(last["RSI"])
    macd_now = float(last["MACD_Hist"])
    cci_now = float(last["CCI"])
    obv_s = float(last["OBV_Slope"])
    pat_now = float(last["Pattern_Score"])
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

    if mtf_ready_pct < 52.0 and signal != "WAIT":
        signal = "WAIT"

    skill_sl_mult = 0.90 if "Sweep" in mtf_skill else (0.95 if "Ladder" in mtf_skill else 1.0)
    cent_sl_buf = 1.08 if is_cent else 1.0
    adx_scale = 0.82 if adx_now >= 30 else (1.15 if adx_now < 20 else 1.0)
    raw_sl_d = max(point_sz * 25, cur_atr * p["atr_mult"] * adx_scale * skill_sl_mult * cent_sl_buf)
    pull_d = cur_atr * p["pullback"] * (0.85 if adx_now >= 28 else 1.05)

    if signal == "BUY":
        normal_entry = ask_now
        golden_entry = round_mt5(ask_now - pull_d, digits)
        smart_sl = round_mt5(max(golden_entry - spread_px - raw_sl_d * 1.35, min(swing_lo - point_sz * 10, golden_entry - spread_px - raw_sl_d * 0.68)), digits)
        tp_d = max(point_sz * 20, (golden_entry - spread_px) - smart_sl) * p["rr"]
        tp1 = round_mt5(golden_entry + 0.38 * tp_d, digits)
        tp2 = round_mt5(golden_entry + 0.78 * tp_d, digits)
        tp3 = round_mt5(golden_entry + 1.20 * tp_d, digits)
    elif signal == "SELL":
        normal_entry = bid_now
        golden_entry = round_mt5(bid_now + pull_d, digits)
        smart_sl = round_mt5(min(golden_entry + spread_px + raw_sl_d * 1.35, max(swing_hi + point_sz * 10, golden_entry + spread_px + raw_sl_d * 0.68)), digits)
        tp_d = max(point_sz * 20, smart_sl - (golden_entry + spread_px)) * p["rr"]
        tp1 = round_mt5(golden_entry - 0.38 * tp_d, digits)
        tp2 = round_mt5(golden_entry - 0.78 * tp_d, digits)
        tp3 = round_mt5(golden_entry - 1.20 * tp_d, digits)
    else:
        normal_entry = ask_now if mtf_align >= 0 else bid_now
        golden_entry = round_mt5(normal_entry - pull_d if mtf_align >= 0 else normal_entry + pull_d, digits)
        smart_sl = tp1 = tp2 = tp3 = None

    return {
        "signal": signal, "confidence": confidence,
        "strategy": active_strat, "pre_hit": pre_hit,
        "golden_entry": golden_entry, "normal_entry": normal_entry,
        "smart_sl": smart_sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "candle_model": candle_model,
        "issued_epoch_ms": epoch_10m * SIGNAL_TTL * 1000,
    }


@st.cache_data(ttl=SUMMARY_TTL, show_spinner=False)
def build_all_markets_summary(
    active_key: str,
    tf: str,
    risk_key: str,
    account_mode: str,
    news_bias_val: float,
    epoch_5m: int,
) -> list[dict]:
    cards = []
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
        buy_v = sum(1 for v in votes if v > 0)
        sell_v = sum(1 for v in votes if v < 0)
        net_v = buy_v - sell_v

        cur_px = float(last["Close"])
        e9, e21, e200 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_200"])
        rsi_v, adx_v = float(last["RSI"]), float(last["ADX"])
        atr_v = float(last["ATR"])
        sup_v, res_v = float(last["Donch_Low"]), float(last["Donch_High"])
        macd_v = float(last["MACD_Hist"])
        trend_tag = "STACK UP" if cur_px > e9 > e21 else ("STACK DN" if cur_px < e9 < e21 else "CHOP")
        ema200_tag = "ABOVE 200" if cur_px >= e200 else "BELOW 200"

        score = 0.35 * d1_bias + 0.45 * (news_bias_val / 0.35 if news_bias_val else 0.0) + 2.5 * cm["bias"] + 0.08 * net_v + cent_adj
        if score >= 0.14 or (cur_px > e9 > e21 and net_v >= 1):
            action = "BUY"
        elif score <= -0.14 or (cur_px < e9 < e21 and net_v <= -1):
            action = "SELL"
        else:
            action = "WAIT"

        cards.append({
            "key": k,
            "icon": cfg["icon"],
            "label": cfg["label"].upper(),
            "symbol": cfg["mt5_symbol"],
            "action": action,
            "price": fmt_mt5(cur_px, digits),
            "candle": cm["model"],
            "ratio_12b": cm["ratio_12b"],
            "body_pct": cm["body_pct"],
            "votes": f"{buy_v}B / {sell_v}S",
            "d1": "BULL" if d1_bias > 0 else ("BEAR" if d1_bias < 0 else "FLAT"),
            "rsi_adx": f"RSI {rsi_v:.0f} · ADX {adx_v:.0f}",
            "trend_tag": f"{trend_tag} · {ema200_tag}",
            "atr_str": fmt_mt5(atr_v, digits),
            "macd_str": f"{macd_v:+.2f}",
            "spread_pts": f"{cfg['mt5_spread_pts']} pts",
            "macro": cfg["macro_bias"],
            "levels": f"{fmt_mt5(sup_v, digits)} / {fmt_mt5(res_v, digits)}",
            "is_active": k == active_key,
        })
    return cards


def render_slim_chart(df: pd.DataFrame, digits: int, tf_sec: int):
    tail = df.tail(90).reset_index(drop=True)
    now_s = int(time.time())
    candles, ema9, ema21 = [], [], []
    for i, row in tail.iterrows():
        t_val = now_s - (len(tail) - 1 - i) * tf_sec
        candles.append({"time": t_val, "open": round(float(row["Open"]), digits), "high": round(float(row["High"]), digits), "low": round(float(row["Low"]), digits), "close": round(float(row["Close"]), digits)})
        ema9.append({"time": t_val, "value": round(float(row["EMA_9"]), digits)})
        ema21.append({"time": t_val, "value": round(float(row["EMA_21"]), digits)})

    html = f"""
    <!DOCTYPE html><html><head>
      <script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body{{margin:0;background:transparent;}}
        .lw-hud{{
          height:218px;width:100%;
          border-left:4px solid {CP_YELLOW};
          border-top:1px solid rgba(252,238,10,0.42);
          border-right:1px solid rgba(252,238,10,0.18);
          border-bottom:1px solid rgba(252,238,10,0.22);
          box-shadow:inset 0 1px 0 rgba(252,238,10,0.14);
          clip-path:polygon(0 0, calc(100% - 16px) 0, 100% 16px, 100% 100%, 14px 100%, 0 calc(100% - 14px));
          background:#04060a;overflow:hidden;
        }}
        #lw_wrap{{height:100%;width:100%;}}
      </style>
    </head><body>
      <div class="lw-hud"><div id="lw_wrap"></div></div>
      <script>
        const el=document.getElementById('lw_wrap');
        const chart=LightweightCharts.createChart(el,{{width:el.clientWidth,height:218,layout:{{background:{{type:'solid',color:'#04060a'}},textColor:'#8b9bb4',fontSize:10}},grid:{{vertLines:{{color:'rgba(252,238,10,0.07)'}},horzLines:{{color:'rgba(252,238,10,0.07)'}}}},rightPriceScale:{{borderVisible:false}},timeScale:{{borderVisible:false,timeVisible:true,secondsVisible:false}},crosshair:{{mode:0}}}});
        const cs=chart.addCandlestickSeries({{upColor:'{CP_TEAL}',downColor:'{CP_SL}',borderUpColor:'{CP_TEAL}',borderDownColor:'{CP_SL}',wickUpColor:'{CP_TEAL}',wickDownColor:'{CP_SL}'}});
        cs.setData({json.dumps(candles)});
        chart.addLineSeries({{color:'{CP_YELLOW}',lineWidth:1.5,priceLineVisible:false}}).setData({json.dumps(ema9)});
        chart.addLineSeries({{color:'{CP_TP}',lineWidth:1.2,priceLineVisible:false}}).setData({json.dumps(ema21)});
        chart.timeScale().fitContent();
        window.addEventListener('resize',()=>chart.applyOptions({{width:el.clientWidth}}));
      </script>
    </body></html>
    """
    components.html(html, height=224)


# --- Header Weather (Muar, Johor) + Clock ---
now_myt = datetime.now(MYT)
wx_lbl, wx_cond = fetch_muar_weather()
render_top_wx_clock(wx_lbl, wx_cond, CP_YELLOW)

# --- Market Status ---
active_market_for_bar = st.session_state.get("market_selector", "GOLD") or "GOLD"
s_col_top, s_time_top, s_rem_top = get_market_session_simple(ASSETS[active_market_for_bar]["session_mode"], now_myt)
rem_html = f"<span class='cp-live-pill'>{s_rem_top}</span>" if s_rem_top == "LIVE" else f"<span>{s_rem_top}</span>"
st.markdown(f"<div class='cp-sess' style='border-left-color:{s_col_top};'><span style='color:{s_col_top};'>■ {s_time_top}</span>{rem_html}</div>", unsafe_allow_html=True)

# --- Selectors (01-04 tight spacing) ---
hud_label("01", "Market", spacing="cp-sec-tight")
asset_key = st.segmented_control("Market", list(ASSETS.keys()), default="GOLD", key="market_selector", format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['mt5_symbol']}", width="stretch", label_visibility="collapsed") or "GOLD"

hud_label("02", "Timeframe", spacing="cp-sec-tight")
timeframe = st.segmented_control("Timeframe", TIMEFRAMES, default="1m", key="tf_selector", width="stretch", label_visibility="collapsed") or "1m"

hud_label("03", "Risk Level", spacing="cp-sec-tight")
risk_profile = st.segmented_control("Risk Level", ["Low", "Mid", "High", "Scalper"], default="Mid", key="risk_selector", format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else ('🔴' if x == 'High' else '⚡'))} {x}", width="stretch", label_visibility="collapsed") or "Mid"

hud_label("04", "Account Type", spacing="cp-sec-tight")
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
next_learn_epoch = (epoch_30m + 1) * LEARNING_TTL
next_sum_epoch = (epoch_5m + 1) * SUMMARY_TTL

raw_df, _ = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)
candle_model_now = analyze_candle_model(df)

best_by_combo, ml_up_prob, cv_acc, golden_score, top_indicators, mtf_align, best_entry_ind, raw_conf, mtf_skill, risk_shield, mtf_ready_pct, d1_bias, asset_studies = learn_30m_matrix(
    asset_key, timeframe, risk_profile, account_mode, news_bias, epoch_30m
)
evolved_conf, prev_conf, learn_cycles = evolve_confidence(f"{asset_key}_{timeframe}_{risk_profile}_{account_mode}", epoch_30m, raw_conf)
conf_delta = evolved_conf - prev_conf
fallback_strategy, best_hit_rate, _ = best_by_combo.get((asset_key, timeframe, risk_profile, account_mode), (STRATEGY_NAMES[0], 50.0, best_entry_ind))

latest_row = df.iloc[-1]
bid_price, _ = fetch_seed_bid(asset_key, round_mt5(float(latest_row["Close"]), mt5_digits))
ask_price = round_mt5(bid_price + mt5_spread_px, mt5_digits)

# Reset ONLY performance log every 7 days after market close (never touches AI learning cache/history)
perf_reset_cycle = get_7d_post_close_reset_cycle(now_myt)
if st.session_state.get("perf_reset_cycle") != perf_reset_cycle:
    st.session_state["perf_reset_cycle"] = perf_reset_cycle
    st.session_state["running_signal_log"] = []

if "running_signal_log" not in st.session_state:
    st.session_state["running_signal_log"] = []

# --- 05: Live Feed ---
hud_label("05", "Live Feed")
render_live_bid_feed(bid_price, asset_cfg["accent"], mt5_symbol, asset_cfg["ws_stream"], mt5_digits, timeframe, bar_secs)

sig_pack = evaluate_10m_signal_pack(
    asset_key, timeframe, risk_profile, account_mode,
    fallback_strategy, ml_up_prob, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, news_weight, news_bias, epoch_10m,
)
strategy_name = sig_pack["strategy"]


@st.fragment(run_every=run_every_val)
def signal_section():
    hud_label("06", "Signal Indicator", spacing="cp-sec-tight")
    render_signal_card_and_timer(mt5_symbol, sig_pack["signal"], sig_pack["confidence"], strategy_name, sig_pack["issued_epoch_ms"], CP_YELLOW)
    if sig_pack["smart_sl"] is not None:
        st.markdown(
            f"""
            <div class="cp-levels">
                <div class="cp-lvl cp-lvl-exec"><div class="cp-lvl-k">GOLDEN</div><div class="cp-lvl-v" style="color:{CP_YELLOW};">{fmt_mt5(sig_pack['golden_entry'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-entry"><div class="cp-lvl-k">ENTRY</div><div class="cp-lvl-v" style="color:{CP_TEAL};">{fmt_mt5(sig_pack['normal_entry'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-sl"><div class="cp-lvl-k">SMART SL</div><div class="cp-lvl-v" style="color:{CP_SL};">{fmt_mt5(sig_pack['smart_sl'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP1</div><div class="cp-lvl-v" style="color:{CP_TP};">{fmt_mt5(sig_pack['tp1'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP2</div><div class="cp-lvl-v" style="color:{CP_TP};">{fmt_mt5(sig_pack['tp2'], mt5_digits)}</div></div>
                <div class="cp-lvl cp-lvl-tp"><div class="cp-lvl-k">TP3</div><div class="cp-lvl-v" style="color:{CP_TP};">{fmt_mt5(sig_pack['tp3'], mt5_digits)}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


signal_section()

# Record all market signals into append-only archive (auto-resets every 7d post-close)
log = st.session_state["running_signal_log"]
for k_m, cfg_m in ASSETS.items():
    sym_m = cfg_m["mt5_symbol"]
    if k_m == asset_key:
        sig_m, sl_m, tp1_m, tp3_m, strat_m, issued_m = (
            sig_pack["signal"], sig_pack["smart_sl"], sig_pack["tp1"], sig_pack["tp3"], strategy_name, sig_pack["issued_epoch_ms"],
        )
        bid_m = bid_price
        ask_m = ask_price
    else:
        sp_m = cfg_m["mt5_spread_pts"] * cfg_m["mt5_point"]
        pack_m = evaluate_10m_signal_pack(
            k_m, timeframe, risk_profile, account_mode,
            asset_studies.get(k_m, {}).get("strategy", STRATEGY_NAMES[0]),
            ml_up_prob, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, news_weight, news_bias, epoch_10m,
        )
        sig_m, sl_m, tp1_m, tp3_m, strat_m, issued_m = (
            pack_m["signal"], pack_m["smart_sl"], pack_m["tp1"], pack_m["tp3"], pack_m["strategy"], pack_m["issued_epoch_ms"],
        )
        c_m, _ = fetch_candles(k_m, timeframe)
        bid_m, _ = fetch_seed_bid(k_m, round_mt5(float(c_m["Close"].iloc[-1]), cfg_m["mt5_digits"]))
        ask_m = round_mt5(bid_m + sp_m, cfg_m["mt5_digits"])

    if sig_m in ("BUY", "SELL") and sl_m is not None:
        sig_id = f"{sym_m}_{timeframe}_{risk_profile}_{account_mode}_{sig_m}_{issued_m}"
        if not any(x["id"] == sig_id for x in log):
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
            log.append({
                "id": sig_id,
                "Epoch": now_epoch,
                "Timestamp": now_myt.strftime("%Y-%m-%d %H:%M"),
                "Asset": sym_m,
                "TF": timeframe,
                "Risk": risk_profile,
                "Strategy": strat_m,
                "Status": status_est,
                "R_PnL": r_est,
            })
st.session_state["running_signal_log"] = log

run_df = pd.DataFrame(st.session_state["running_signal_log"])

# --- 07: Performance (Frameless Big Tables · TP HIT / SL HIT / BREAK EVEN · 7d Post-Close Reset) ---
hud_label("07", "Performance", spacing="cp-sec-wide")
perf_window = st.segmented_control(
    "Performance Window",
    ["TODAY", "YESTERDAY", "7 DAYS"],
    default="TODAY",
    key="perf_window_selector",
    width="stretch",
    label_visibility="collapsed",
) or "TODAY"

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

market_rows = []
for k, cfg in ASSETS.items():
    sym = cfg["mt5_symbol"]
    sub_m = view_df[view_df["Asset"] == sym] if (not view_df.empty and "Asset" in view_df.columns) else pd.DataFrame()
    sig_m = int(len(sub_m)) if len(sub_m) else 0
    tp_hit_m = int(sub_m["Status"].isin(["TP HIT", "TP1 HIT"]).sum()) if sig_m else 0
    sl_hit_m = int((sub_m["Status"] == "SL HIT").sum()) if sig_m else 0
    be_m = int(sub_m["Status"].isin(["BREAK EVEN", "OPEN"]).sum()) if sig_m else 0
    r_m = float(sub_m["R_PnL"].sum()) if sig_m else 0.0
    pips_m = r_m * float(cfg["pip_scale"])
    has_closed = (tp_hit_m + sl_hit_m) > 0
    wr_txt = f"{(tp_hit_m / (tp_hit_m + sl_hit_m) * 100.0):.0f}%" if has_closed else "—"
    market_rows.append({
        "icon": cfg["icon"],
        "label": cfg["label"].upper(),
        "symbol": sym,
        "pips": pips_m,
        "wr": wr_txt,
        "sig": sig_m,
        "tp_hit": tp_hit_m,
        "sl_hit": sl_hit_m,
        "be_cnt": be_m,
        "is_active": k == asset_key,
    })

render_perf_table_hud(market_rows, json.dumps(st.session_state["running_signal_log"]), perf_reset_cycle)

# --- 08: Chart ---
hud_label("08", "Chart", f"{mt5_symbol} · {timeframe.upper()} · {candle_model_now['model']}")
render_slim_chart(df, mt5_digits, bar_secs)

# --- 09: Ai Summary (Frameless Rich Market Breakdown: Gold, Bitcoin, Oil) ---
all_cards = build_all_markets_summary(asset_key, timeframe, risk_profile, account_mode, news_bias, epoch_5m)
active_card = next((c for c in all_cards if c["is_active"]), all_cards[0])
active_col = CP_TEAL if active_card["action"] == "BUY" else (CP_SL if active_card["action"] == "SELL" else CP_YELLOW)
hud_label("09", "Ai Summary", target_epoch=next_sum_epoch, prefix="REFRESH IN")

st.markdown(
    f"<div class='cp-summary-top'>"
    f"<div class='cp-summary-meta'>ACTIVE [{active_card['label']}] {active_card['symbol']} · {account_mode} · TF {timeframe.upper()} · RISK {risk_profile.upper()}</div>"
    f"<span class='cp-action-pill' style='color:{active_col};border-color:{active_col};'>ACTION: {active_card['action']}</span>"
    f"</div>",
    unsafe_allow_html=True,
)

cards_html = []
for c in all_cards:
    acol = CP_TEAL if c["action"] == "BUY" else (CP_SL if c["action"] == "SELL" else CP_YELLOW)
    act_cls = " cp-mkt-card is-active" if c["is_active"] else " cp-mkt-card"
    cards_html.append(
        f"<div class='{act_cls}' style='border-left-color:{acol};'>"
        f"<div class='cp-mkt-head'>"
        f"<span>{c['icon']} [{c['label']}] <b>{c['symbol']}</b> · {c['price']}</span>"
        f"<span style='color:{acol};'>ACTION: {c['action']}</span>"
        f"</div>"
        f"<div class='cp-mkt-grid'>"
        f"<div class='cp-mkt-kv'>CANDLE MODEL<b>{c['candle']} ({c['body_pct']}%)</b></div>"
        f"<div class='cp-mkt-kv'>12-BAR FLOW<b>{c['ratio_12b']} · Votes {c['votes']}</b></div>"
        f"<div class='cp-mkt-kv'>1D &amp; EMA STACK<b>1D {c['d1']} · {c['trend_tag']}</b></div>"
        f"<div class='cp-mkt-kv'>MOMENTUM<b>{c['rsi_adx']} · MACD {c['macd_str']}</b></div>"
        f"<div class='cp-mkt-kv'>VOLATILITY &amp; SPREAD<b>ATR {c['atr_str']} · {c['spread_pts']}</b></div>"
        f"<div class='cp-mkt-kv'>DONCHIAN S/R<b>{c['levels']}</b></div>"
        f"</div>"
        f"<div class='cp-mkt-sub'>Macro Context: {c['macro']}</div>"
        f"</div>"
    )

st.markdown(f"<div class='cp-mkt-cards'>{''.join(cards_html)}</div>", unsafe_allow_html=True)
st.markdown(
    f"<div class='cp-summary-rec'>"
    f"Judgment ({account_mode} · {timeframe.upper()} / {risk_profile}): {active_card['symbol']} favors <b>{active_card['action']}</b> via {strategy_name} ({mtf_skill}); "
    f"1m–1d gate {mtf_ready_pct:.0f}% · Top Drivers: {', '.join(top_indicators)} · News Weight {news_weight}% (Bias {news_bias:+.2f})."
    f"</div>",
    unsafe_allow_html=True,
)

# --- 10: Ai Training Data Set ---
hud_label("10", "Ai Training Data Set", target_epoch=next_learn_epoch, prefix="RE-LEARN IN")
pred_bias = "BUY EDGE" if ml_up_prob >= 0.54 else ("SELL EDGE" if ml_up_prob <= 0.46 else "NEUTRAL")
st_gold = asset_studies["GOLD"]
st_btc = asset_studies["BITCOIN"]
st_oil = asset_studies["OIL"]
gate_lbl = "GATE READY" if mtf_ready_pct >= 52.0 else "GATE HOLD"
st.markdown(
    f"<div class='cp-train-c'>"
    f"<div class='cp-train-box'><div class='cp-train-k'>Study Set ({account_mode})</div><div class='cp-train-v'>{FIXED_RELEARN_WINDOW} bars · 1m–1d USD/USC</div></div>"
    f"<div class='cp-train-box'><div class='cp-train-k'>Pre-Signal Gate</div><div class='cp-train-v' style='color:{CP_TEAL};'>{gate_lbl} ({mtf_ready_pct:.0f}%) · {mtf_skill}</div></div>"
    f"<div class='cp-train-box'><div class='cp-train-k'>[GOLD] XAUUSD Study</div><div class='cp-train-v'>{st_gold['strategy']} · {st_gold['ind']} ({st_gold['hit']:.0f}%)</div></div>"
    f"<div class='cp-train-box'><div class='cp-train-k'>[BITCOIN] BTCUSD Study</div><div class='cp-train-v'>{st_btc['strategy']} · {st_btc['ind']} ({st_btc['hit']:.0f}%)</div></div>"
    f"<div class='cp-train-box'><div class='cp-train-k'>[OIL] USOIL Study</div><div class='cp-train-v'>{st_oil['strategy']} · {st_oil['ind']} ({st_oil['hit']:.0f}%)</div></div>"
    f"<div class='cp-train-box'><div class='cp-train-k'>Evolving Confidence</div><div class='cp-train-v' style='color:{CP_YELLOW};'>{evolved_conf:.1f}% ({conf_delta:+.1f}% vs {prev_conf:.1f}% · {pred_bias})</div></div>"
    f"</div>",
    unsafe_allow_html=True,
)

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

# --- Bottom Header ---
st.markdown(
    f"<div class='cp-hdr'>"
    f"<div class='cp-brand'>J.A.T // <span style='color:{CP_YELLOW};'>Ai Signal</span></div>"
    f"<span class='cp-ver-pill'>{APP_VERSION}</span>"
    f"</div>",
    unsafe_allow_html=True,
)

if st.button("↻ REFRESH", key="floating_refresh_btn"):
    fetch_candles.clear()
    fetch_muar_weather.clear()
    learn_30m_matrix.clear()
    build_all_markets_summary.clear()
    evaluate_10m_signal_pack.clear()
    st.rerun()
