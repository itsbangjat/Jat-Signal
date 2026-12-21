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

APP_TITLE = "VOLT FX // AI SIGNAL"
MYT = timezone(timedelta(hours=8))

# Black & Yellow Glow Palette
BG_DARK = "#050505"
PANEL_GRAD = "linear-gradient(155deg, rgba(20, 18, 8, 0.96) 0%, rgba(9, 9, 10, 0.98) 65%, rgba(28, 22, 4, 0.95) 100%)"
YELLOW = "#ffd400"
YELLOW_SOFT = "#ffe875"
BORDER_GLOW = "rgba(255, 212, 0, 0.42)"
BUY_COL = "#22ff88"
SELL_COL = "#ff3b5c"
WAIT_COL = "#ffd400"
INK = "#f5f5f5"
MUTED = "#9c9678"

PAIRS = {
    "EURUSD": {"label": "EUR/USD", "ticker": "EURUSD=X", "digits": 5, "pip": 0.0001, "base": 1.08420},
    "GBPUSD": {"label": "GBP/USD", "ticker": "GBPUSD=X", "digits": 5, "pip": 0.0001, "base": 1.27150},
    "USDJPY": {"label": "USD/JPY", "ticker": "USDJPY=X", "digits": 3, "pip": 0.01, "base": 154.620},
    "XAUUSD": {"label": "XAU/USD", "ticker": "XAUUSD=X", "digits": 2, "pip": 0.10, "base": 2650.00},
}

TIMEFRAMES = ["5m", "15m", "1h", "4h"]
TF_CFG = {
    "5m": ("5m", "5d", 300),
    "15m": ("15m", "5d", 900),
    "1h": ("60m", "1mo", 3600),
    "4h": ("60m", "3mo", 14400),
}

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "Mozilla/5.0"})

# --- Black & Yellow Glow Layout CSS ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
      .stApp, [data-testid="stAppViewContainer"] {{
        background:
          radial-gradient(circle at 50% 0%, rgba(255, 212, 0, 0.14), transparent 48%),
          linear-gradient(180deg, #050505 0%, #0b0a05 52%, #050505 100%) !important;
        color: {INK};
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
      }}
      .block-container {{
        max-width: 720px;
        padding: 0.75rem 0.75rem 2.5rem 0.75rem !important;
      }}
      [data-testid="stElementContainer"] {{
        margin-bottom: 0.55rem !important;
      }}

      /* Individual Framed Section Boxes */
      .fx-box {{
        background: {PANEL_GRAD};
        border: 1px solid {BORDER_GLOW};
        border-radius: 10px;
        padding: 12px 14px;
        box-shadow:
          0 0 18px rgba(255, 212, 0, 0.10),
          inset 0 0 16px rgba(255, 212, 0, 0.04);
      }}
      .fx-box-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-family: 'Chakra Petch', sans-serif;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {YELLOW};
        text-shadow: 0 0 10px rgba(255, 212, 0, 0.45);
        padding-bottom: 6px;
        margin-bottom: 10px;
        border-bottom: 1px solid rgba(255, 212, 0, 0.22);
      }}
      .fx-box-head span {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: {MUTED};
        text-shadow: none;
        letter-spacing: 0.05em;
      }}

      /* Top Clock & Session Frame */
      .fx-banner {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        background: {PANEL_GRAD};
        border: 1px solid {YELLOW};
        border-radius: 10px;
        padding: 10px 14px;
        margin-top: 2.2rem;
        box-shadow: 0 0 22px rgba(255, 212, 0, 0.22);
      }}
      .fx-title {{
        font-family: 'Chakra Petch', sans-serif;
        font-weight: 700;
        font-size: 1.05rem;
        letter-spacing: 0.14em;
        color: {YELLOW};
        text-shadow: 0 0 12px rgba(255, 212, 0, 0.55);
      }}
      .fx-clock {{
        font-size: 0.85rem;
        color: {YELLOW_SOFT};
        text-shadow: 0 0 8px rgba(255, 212, 0, 0.35);
      }}

      /* Signal Readout */
      .fx-sig-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
      }}
      .fx-sig-badge {{
        font-family: 'Chakra Petch', sans-serif;
        font-weight: 700;
        font-size: 2.15rem;
        line-height: 1;
        letter-spacing: 0.08em;
      }}
      .fx-px-wrap {{ text-align: right; }}
      .fx-px-lbl {{ font-size: 0.68rem; color: {MUTED}; letter-spacing: 0.12em; }}
      .fx-px-val {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {YELLOW};
        text-shadow: 0 0 14px rgba(255, 212, 0, 0.45);
        line-height: 1.1;
      }}

      .fx-grid-4 {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 8px;
        margin-top: 10px;
      }}
      @media (max-width: 560px) {{
        .fx-grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      }}
      .fx-metric {{
        background: rgba(8, 8, 9, 0.85);
        border: 1px solid rgba(255, 212, 0, 0.25);
        border-radius: 7px;
        padding: 7px 9px;
      }}
      .fx-metric .k {{ font-size: 0.65rem; color: {MUTED}; text-transform: uppercase; }}
      .fx-metric .v {{ font-size: 0.92rem; font-weight: 700; margin-top: 2px; color: {INK}; }}

      .fx-note {{
        margin-top: 9px;
        font-size: 0.78rem;
        color: #dfd8b8;
        line-height: 1.45;
      }}

      /* Segmented Controls */
      div[data-testid="stSegmentedControl"] > div {{ gap: 6px !important; }}
      div[data-testid="stSegmentedControl"] button {{
        background: #0c0b06 !important;
        border: 1px solid rgba(255, 212, 0, 0.30) !important;
        color: {INK} !important;
        border-radius: 7px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.78rem !important;
      }}
      div[data-testid="stSegmentedControl"] button:hover {{
        border-color: {YELLOW} !important;
        box-shadow: 0 0 10px rgba(255, 212, 0, 0.25) !important;
      }}
      div[data-testid="stSegmentedControl"] button[aria-checked="true"],
      div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
      div[data-testid="stSegmentedControl"] button[data-selected="true"] {{
        background: linear-gradient(180deg, #ffe875 0%, #ffd400 100%) !important;
        border-color: {YELLOW} !important;
        color: #050505 !important;
        font-weight: 700 !important;
        box-shadow: 0 0 14px rgba(255, 212, 0, 0.5) !important;
      }}
      div[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
      div[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
      div[data-testid="stSegmentedControl"] button[data-selected="true"] * {{
        color: #050505 !important;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=25, show_spinner=False)
def fetch_fx_candles(pair_key: str, tf: str) -> tuple[pd.DataFrame, str]:
    cfg = PAIRS[pair_key]
    interval, rng, bar_secs = TF_CFG[tf]
    rows = []
    src = "YAHOO-FX"
    try:
        r = _HTTP.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(cfg['ticker'])}",
            params={"interval": interval, "range": rng},
            timeout=5,
        )
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        ts = res.get("timestamp") or []
        q = res["indicators"]["quote"][0]
        for t, o, h, l, c in zip(ts, q["open"], q["high"], q["low"], q["close"]):
            if None not in (o, h, l, c):
                rows.append({"Time": int(t), "Open": float(o), "High": float(h), "Low": float(l), "Close": float(c)})
    except Exception:
        rows = []

    if len(rows) < 60:
        src = "MODEL-FX"
        now_s = int(time.time())
        base, cur = cfg["base"], cfg["base"]
        rows = []
        for i in range(140):
            drift = math.sin(i / 9.0) * base * 0.0018 + ((i % 5) - 2) * cfg["pip"] * 1.6
            o = cur
            c = max(base * 0.5, cur + drift)
            h = max(o, c) + cfg["pip"] * 2.5
            l = min(o, c) - cfg["pip"] * 2.5
            rows.append({"Time": now_s - (140 - i) * bar_secs, "Open": o, "High": h, "Low": l, "Close": c})
            cur = c

    df = pd.DataFrame(rows[-140:])
    d = cfg["digits"]
    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col].astype(float).round(d)
    return df, src


def compute_ai_signal(df: pd.DataFrame, digits: int, pip: float, rr: float = 1.6) -> dict:
    c = df["Close"]
    ema_fast = c.ewm(span=12, adjust=False).mean()
    ema_slow = c.ewm(span=34, adjust=False).mean()
    ema_trend = c.ewm(span=89, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rsi = (100 - (100 / (1 + gain / loss))).fillna(50.0)

    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - c.shift()).abs(), (df["Low"] - c.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        atr = pip * 12

    price = float(c.iloc[-1])
    f_val, s_val, t_val = float(ema_fast.iloc[-1]), float(ema_slow.iloc[-1]), float(ema_trend.iloc[-1])
    r_val = float(rsi.iloc[-1])

    # Adaptive momentum + trend score
    slope = (f_val - float(ema_fast.iloc[-6])) / max(atr, 1e-9)
    score = 0.0
    score += 0.35 if f_val > s_val else -0.35
    score += 0.25 if price > t_val else -0.25
    score += float(np.clip(slope * 0.22, -0.25, 0.25))
    if r_val < 38:
        score += 0.15
    elif r_val > 62:
        score -= 0.15

    if score >= 0.28:
        signal = "BUY"
        conf = min(94.0, 56.0 + score * 42.0)
        sl = round(price - atr * 1.15, digits)
        tp = round(price + atr * 1.15 * rr, digits)
    elif score <= -0.28:
        signal = "SELL"
        conf = min(94.0, 56.0 + abs(score) * 42.0)
        sl = round(price + atr * 1.15, digits)
        tp = round(price - atr * 1.15 * rr, digits)
    else:
        signal = "WAIT"
        conf = max(45.0, 52.0 - abs(score) * 20.0)
        sl = None
        tp = None

    return {
        "signal": signal,
        "conf": conf,
        "price": price,
        "rsi": r_val,
        "atr": atr,
        "ema_fast": f_val,
        "ema_slow": s_val,
        "sl": sl,
        "tp": tp,
    }


def render_chart(df: pd.DataFrame, sig: dict, digits: int, bar_secs: int):
    tail = df.tail(75).reset_index(drop=True)
    seen = set()
    candles = []
    for i, (_, r) in enumerate(tail.iterrows()):
        t = int(r["Time"]) if int(r["Time"]) > 0 else (i + 1) * bar_secs
        while t in seen:
            t += 1
        seen.add(t)
        candles.append({
            "time": t,
            "open": float(r["Open"]),
            "high": float(r["High"]),
            "low": float(r["Low"]),
            "close": float(r["Close"]),
        })
    ema_line = [
        {"time": b["time"], "value": float(r["Close"])}
        for b, (_, r) in zip(candles, tail.iterrows())
    ]
    sl_val = sig["sl"] if sig["sl"] is not None else "null"
    tp_val = sig["tp"] if sig["tp"] is not None else "null"

    html = f"""
    <!DOCTYPE html><html><head>
      <script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body {{ margin:0; background:transparent; }}
        #chart {{
          width:100%; height:235px;
          background:#080704;
          border:1px solid rgba(255,212,0,0.32);
          border-radius:7px;
          overflow:hidden;
        }}
      </style>
    </head><body>
      <div id="chart"></div>
      <script>
        const candles = {json.dumps(candles)};
        const digits = {digits};
        const slVal = {sl_val};
        const tpVal = {tp_val};
        const el = document.getElementById('chart');
        if (window.LightweightCharts) {{
          const chart = LightweightCharts.createChart(el, {{
            width: el.clientWidth,
            height: 235,
            layout: {{ background: {{ type:'solid', color:'#080704' }}, textColor:'#b8b08a', fontFamily:'JetBrains Mono, monospace', fontSize:10 }},
            grid: {{ vertLines: {{ color:'rgba(255,212,0,0.06)' }}, horzLines: {{ color:'rgba(255,212,0,0.09)' }} }},
            rightPriceScale: {{ borderColor:'rgba(255,212,0,0.28)' }},
            timeScale: {{ borderColor:'rgba(255,212,0,0.28)', timeVisible:true, secondsVisible:false }},
          }});
          const cs = chart.addCandlestickSeries({{
            upColor:'{BUY_COL}', downColor:'{SELL_COL}', borderVisible:false,
            wickUpColor:'{BUY_COL}', wickDownColor:'{SELL_COL}',
            priceFormat: {{ type:'price', precision:digits, minMove:Math.pow(10,-digits) }},
          }});
          cs.setData(candles);
          if (slVal !== null) cs.createPriceLine({{ price:slVal, color:'{SELL_COL}', lineWidth:1.5, lineStyle:2, title:'SL' }});
          if (tpVal !== null) cs.createPriceLine({{ price:tp_val, color:'{BUY_COL}', lineWidth:1.5, lineStyle:2, title:'TP' }});
          window.addEventListener('resize', () => chart.applyOptions({{ width:el.clientWidth }}));
        }}
      </script>
    </body></html>
    """
    components.html(html, height=240)


# Sidebar (minimal)
st.sidebar.header("SIGNAL SETTINGS")
rr_ratio = st.sidebar.slider("Risk : Reward", 1.0, 3.0, 1.6, 0.1)

# 1. Clock & Title Banner
now_myt = datetime.now(MYT)
st.markdown(
    f"<div class='fx-banner'>"
    f"<div class='fx-title'>⚡ {APP_TITLE}</div>"
    f"<div class='fx-clock'>MYT {now_myt.strftime('%H:%M:%S')}</div>"
    f"</div>",
    unsafe_allow_html=True,
)

# 2. Controls Frame
st.markdown("<div class='fx-box'><div class='fx-box-head'>MARKET CONTROLS <span>PAIR · TIMEFRAME</span></div>", unsafe_allow_html=True)
c1, c2 = st.columns([3, 2])
with c1:
    pair_key = st.segmented_control(
        "Pair", list(PAIRS.keys()), default="EURUSD",
        format_func=lambda k: PAIRS[k]["label"],
        width="stretch", label_visibility="collapsed",
    ) or "EURUSD"
with c2:
    tf = st.segmented_control(
        "TF", TIMEFRAMES, default="15m",
        width="stretch", label_visibility="collapsed",
    ) or "15m"
st.markdown("</div>", unsafe_allow_html=True)

cfg = PAIRS[pair_key]
_, _, bar_secs = TF_CFG[tf]
df, src = fetch_fx_candles(pair_key, tf)
sig = compute_ai_signal(df, cfg["digits"], cfg["pip"], rr=rr_ratio)

sig_color = BUY_COL if sig["signal"] == "BUY" else (SELL_COL if sig["signal"] == "SELL" else WAIT_COL)
sl_txt = f"{sig['sl']:.{cfg['digits']}f}" if sig["sl"] is not None else "--"
tp_txt = f"{sig['tp']:.{cfg['digits']}f}" if sig["tp"] is not None else "--"

# 3. AI Signal Frame
st.markdown(
    f"<div class='fx-box' style='border-color:{sig_color};box-shadow:0 0 22px rgba(255,212,0,0.14);'>"
    f"<div class='fx-box-head'>AI ENTRY SIGNAL <span>{cfg['label']} · {tf.upper()} · {src}</span></div>"
    f"<div class='fx-sig-row'>"
    f"<div class='fx-sig-badge' style='color:{sig_color};text-shadow:0 0 16px {sig_color};'>{sig['signal']}</div>"
    f"<div class='fx-px-wrap'><div class='fx-px-lbl'>SPOT</div><div class='fx-px-val'>{sig['price']:.{cfg['digits']}f}</div></div>"
    f"</div>"
    f"<div class='fx-grid-4'>"
    f"<div class='fx-metric'><div class='k'>CONFIDENCE</div><div class='v' style='color:{YELLOW};'>{sig['conf']:.1f}%</div></div>"
    f"<div class='fx-metric'><div class='k'>RSI (14)</div><div class='v'>{sig['rsi']:.1f}</div></div>"
    f"<div class='fx-metric'><div class='k'>STOP LOSS</div><div class='v' style='color:{SELL_COL};'>{sl_txt}</div></div>"
    f"<div class='fx-metric'><div class='k'>TAKE PROFIT</div><div class='v' style='color:{BUY_COL};'>{tp_txt}</div></div>"
    f"</div></div>",
    unsafe_allow_html=True,
)

# 4. Candle Chart Frame
st.markdown(
    f"<div class='fx-box'><div class='fx-box-head'>PRICE ACTION <span>CANDLESTICKS · SL/TP LEVELS</span></div>",
    unsafe_allow_html=True,
)
render_chart(df, sig, cfg["digits"], bar_secs)
st.markdown("</div>", unsafe_allow_html=True)

# 5. Bias Notes Frame
bias_txt = (
    "Fast EMA above Slow EMA with supportive momentum — look for pullback entries."
    if sig["signal"] == "BUY"
    else (
        "Fast EMA below Slow EMA with bearish pressure — favor rejection entries."
        if sig["signal"] == "SELL"
        else "Mixed trend/RSI readings — wait for a clean break before entering."
    )
)
st.markdown(
    f"<div class='fx-box'><div class='fx-box-head'>AI NOTE <span>ATR {sig['atr']:.{cfg['digits']}f}</span></div>"
    f"<div class='fx-note'>{bias_txt}</div></div>",
    unsafe_allow_html=True,
)
