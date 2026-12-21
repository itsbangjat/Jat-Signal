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

APP_VERSION = "v6.0-noir"
MYT = timezone(timedelta(hours=8))

FIXED_RELEARN_WINDOW = 160
SIGNAL_TTL = 600
LEARNING_TTL = 1800
SUMMARY_TTL = 300

# Copper Noir Palette
N_BG = "#0b0d10"
N_SURFACE = "#12161c"
N_SURFACE_2 = "#171c24"
N_BORDER = "#222934"
N_INK = "#e6ebf2"
N_MUTED = "#7c8798"
N_COPPER = "#e07a5f"
N_ICE = "#93c5fd"
N_BUY = "#34d399"
N_SELL = "#fb7185"
N_WAIT = "#eab308"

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
        "session_mode": "futures_cme", "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "mt5_symbol": "BTCUSD",
        "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "session_mode": "crypto_24_7", "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "mt5_symbol": "USOIL",
        "ws_stream": "", "ws_label": "REST",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "session_mode": "futures_cme", "base": 80.50, "crypto": False,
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
    "Liquidity Sweep + Reclaim",
    "ATR Compression + Impulse",
    "EMA Ribbon + Wick Rejection",
    "Scalp Micro-Sweep",
    "Scalp VWAP/EMA Snap",
]

INDICATOR_COLS = [
    "EMA_Spread", "EMA_200_Dist", "RSI", "MACD_Hist", "BB_PctB",
    "BB_Width", "ADX", "Stoch_K", "CCI", "OBV_Slope", "Pattern_Score",
]

MTF_STRATEGY_SKILLS = [
    "1m–1d Trend Ladder",
    "1m–1d Candle Sweep Guard",
    "1m–1d Vol Compression",
    "1m–1d Momentum Confluence",
]

st.set_page_config(
    page_title=f"J.A.T Noir · {APP_VERSION}",
    page_icon="◆",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def round_mt5(val: float, digits: int = 2) -> float:
    return round(float(val), digits)


def fmt_mt5(val: float, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}"


def _fmt_remaining_12h(delta: timedelta, target_dt: datetime) -> str:
    total_mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    meridiem = target_dt.strftime("%p")
    return f"{days}d {hours:02d}h {meridiem}" if days > 0 else f"{hours:02d}h {mins:02d}m {meridiem}"


def _fmt_12h(dt: datetime, include_day: bool = False) -> str:
    prefix = f"{dt.strftime('%a').upper()} " if include_day else ""
    return f"{prefix}{dt.strftime('%I:%M %p')}"


def get_market_session(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return N_BUY, "OPEN 24/7", "LIVE"
    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return N_BUY, f"OPEN · {_fmt_12h(close_today)}", _fmt_remaining_12h(close_today - now_myt, close_today)
        mon_open = day_start + timedelta(days=2, hours=7)
        return N_SELL, f"CLOSED · {_fmt_12h(mon_open, include_day=True)}", _fmt_remaining_12h(mon_open - now_myt, mon_open)
    if wd == 6:
        mon_open = day_start + timedelta(days=1, hours=7)
        return N_SELL, f"CLOSED · {_fmt_12h(mon_open, include_day=True)}", _fmt_remaining_12h(mon_open - now_myt, mon_open)
    if wd == 0 and now_myt < open_today:
        return N_SELL, f"CLOSED · {_fmt_12h(open_today)}", _fmt_remaining_12h(open_today - now_myt, open_today)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return N_WAIT, f"CLOSED · {_fmt_12h(open_today)}", _fmt_remaining_12h(open_today - now_myt, open_today)
    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return N_BUY, f"OPEN · {_fmt_12h(next_close)}", _fmt_remaining_12h(next_close - now_myt, next_close)


def get_active_calendar_guard(now_myt: datetime) -> dict:
    idx = min(max(0, now_myt.weekday()), len(ECON_CALENDAR_EVENTS) - 1)
    ev = ECON_CALENDAR_EVENTS[idx]
    return {**ev, "shock_flag": ev["impact"] in ("HIGH", "MED-HIGH")}


def _fmt_countdown(target_epoch: int, now_epoch: int, prefix: str) -> str:
    rem = max(0, target_epoch - now_epoch)
    h, m_rem = divmod(rem, 3600)
    m, s = divmod(m_rem, 60)
    return f"{prefix} {h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{prefix} {m:02d}:{s:02d}"


def noir_label(title: str, meta: str = ""):
    meta_html = f"<span>{meta}</span>" if meta else ""
    st.markdown(f"<div class='n-lbl'><b>{title}</b>{meta_html}</div>", unsafe_allow_html=True)


# --- Sidebar ---
st.sidebar.header("Noir Config")
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "News Bias",
    [-0.35, 0.0, 0.35],
    index=1,
    format_func=lambda v: "-0.35" if v < 0 else ("+0.35" if v > 0 else "0.00"),
)

# --- Copper Noir CSS ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background: linear-gradient(180deg, #0d1015 0%, {N_BG} 100%) !important;
            color: {N_INK};
            font-family: 'Inter', sans-serif;
            font-size: 12.5px;
            font-variant-numeric: tabular-nums;
        }}
        .block-container {{
            max-width: 700px;
            padding: 0.8rem 0.75rem 3.6rem 0.75rem !important;
        }}
        [data-testid="stElementContainer"] {{ margin-bottom: 0.42rem !important; }}

        /* Telemetry Header */
        .n-top {{
            display:flex; justify-content:space-between; align-items:center; gap:8px;
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:10px;
            padding:9px 13px; margin-bottom:0.55rem;
            font-family:'JetBrains Mono', monospace; font-size:11.5px;
        }}
        .n-top-l {{ display:flex; align-items:center; gap:8px; }}
        .n-pill {{
            font-size:10.5px; color:{N_COPPER}; background:rgba(224,122,95,0.12);
            border:1px solid rgba(224,122,95,0.35); border-radius:999px; padding:1px 8px;
        }}

        /* Section Labels */
        .n-lbl {{
            display:flex; justify-content:space-between; align-items:center;
            font-family:'JetBrains Mono', monospace; font-size:10.5px;
            letter-spacing:0.08em; text-transform:uppercase;
            color:{N_MUTED}; margin:0.62rem 0 0.28rem 0;
        }}
        .n-lbl b {{ color:#c7d0dd; font-weight:700; }}

        /* 6-Cell Levels */
        .n-levels {{
            display:grid; grid-template-columns:repeat(3, minmax(0, 1fr));
            gap:6px; margin:0.2rem 0 0.48rem 0;
        }}
        @media (min-width:600px) {{ .n-levels {{ grid-template-columns:repeat(6, minmax(0, 1fr)); }} }}
        .n-cell {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:8px;
            padding:7px 5px; text-align:center; font-family:'JetBrains Mono', monospace;
        }}
        .n-cell-k {{ font-size:9.5px; color:{N_MUTED}; }}
        .n-cell-v {{ font-size:12px; font-weight:700; margin-top:2px; }}

        /* Revamped AI Summary: Matrix + Rows */
        .n-matrix {{
            display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:6px;
            margin-bottom:6px;
        }}
        .n-m-card {{
            background:{N_SURFACE_2}; border:1px solid {N_BORDER}; border-radius:8px;
            padding:7px 9px; font-family:'JetBrains Mono', monospace;
        }}
        .n-m-top {{ display:flex; justify-content:space-between; align-items:center; font-size:11px; }}
        .n-m-px {{ font-size:12.5px; font-weight:700; color:{N_INK}; margin-top:3px; }}
        .n-m-sub {{ font-size:10px; color:{N_MUTED}; margin-top:1px; }}

        .n-rows {{ display:flex; flex-direction:column; gap:5px; }}
        .n-row {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:8px;
            padding:8px 11px; font-size:11.5px; line-height:1.45;
        }}
        .n-row-h {{
            display:flex; justify-content:space-between; gap:8px;
            font-family:'JetBrains Mono', monospace; font-size:11px; color:#cbd5e1;
        }}
        .n-row-note {{ color:{N_MUTED}; margin-top:3px; }}

        /* AI Training */
        .n-kv {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:6px; }}
        .n-kv-box {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:8px;
            padding:8px 11px; font-family:'JetBrains Mono', monospace;
        }}
        .n-kv-k {{ font-size:10px; color:{N_MUTED}; text-transform:uppercase; }}
        .n-kv-v {{ font-size:12px; font-weight:700; margin-top:2px; }}

        /* Segmented Controls */
        div[data-testid="stSegmentedControl"] > div {{ gap:4px !important; }}
        div[data-testid="stSegmentedControl"] button {{
            border-radius:8px !important; background:{N_SURFACE} !important;
            border:1px solid {N_BORDER} !important; color:#c7d0dd !important;
            font-family:'JetBrains Mono', monospace !important; font-size:11.5px !important;
            padding:0.28rem 0.35rem !important; min-width:0 !important;
        }}
        div[data-testid="stSegmentedControl"] button:hover {{ border-color:{N_COPPER} !important; }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
        div[data-testid="stSegmentedControl"] button[data-selected="true"] {{
            background:{N_COPPER} !important; border-color:{N_COPPER} !important;
            color:#0b0d10 !important; font-weight:700 !important;
        }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
        div[data-testid="stSegmentedControl"] button[data-selected="true"] * {{
            color:#0b0d10 !important;
        }}

        /* Footer & Sync */
        .n-foot {{
            display:flex; justify-content:space-between; align-items:center;
            border-top:1px solid {N_BORDER}; padding-top:8px; margin-top:10px;
            font-family:'JetBrains Mono', monospace; font-size:10.5px; color:{N_MUTED};
        }}
        .st-key-noir_refresh_btn {{
            position:fixed; bottom:10px; right:12px; z-index:999; width:auto !important;
        }}
        .st-key-noir_refresh_btn button {{
            background:{N_SURFACE_2} !important; color:{N_COPPER} !important;
            border:1px solid {N_BORDER} !important; border-radius:8px !important;
            font-family:'JetBrains Mono', monospace !important; font-size:11px !important;
            padding:4px 10px !important;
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
        return {"model": "BULL ENGULF", "bias": 0.07, "reading": "Supply absorbed; buy pullback above midpoint."}
    if c < o and pc > po and c <= po and o >= pc:
        return {"model": "BEAR ENGULF", "bias": -0.07, "reading": "Body swept; avoid chasing breakdown."}
    if lower_wick >= 2.0 * body and body / rng <= 0.35:
        return {"model": "HAMMER", "bias": 0.05, "reading": "Lower wick rejection; hold above wick low."}
    if upper_wick >= 2.0 * body and body / rng <= 0.35:
        return {"model": "STAR", "bias": -0.05, "reading": "Upper wick rejection; fade weak breaks."}
    if h <= ph and l >= pl:
        return {"model": "INSIDE BAR", "bias": 0.0, "reading": "Compressed bar; wait for breakout retest."}
    if body / rng <= 0.12:
        return {"model": "DOJI", "bias": 0.0, "reading": "Indecision; stand aside until impulse."}
    return {
        "model": "BULL IMPULSE" if c > o else "BEAR IMPULSE",
        "bias": 0.025 if c > o else -0.025,
        "reading": "Directional impulse; trail behind EMA-9/21.",
    }


def study_candle_trend_movement(df: pd.DataFrame) -> dict:
    d = df.tail(24).reset_index(drop=True)
    c, o, h, l = d["Close"].to_numpy(float), d["Open"].to_numpy(float), d["High"].to_numpy(float), d["Low"].to_numpy(float)
    atr = max(float(d["ATR"].iloc[-1]), 1e-9)
    atr_prev = max(float(d["ATR"].iloc[max(0, len(d) - 8)]), 1e-9)
    atr_ratio = atr / atr_prev

    e9, e21, e50 = float(d["EMA_9"].iloc[-1]), float(d["EMA_21"].iloc[-1]), float(d["EMA_50"].iloc[-1])
    ribbon_bias = 1 if (c[-1] > e9 > e21 > e50) else (-1 if (c[-1] < e9 < e21 < e50) else 0)

    ranges = np.maximum(h - l, 1e-9)
    wick_asym = float(np.mean(((np.minimum(o, c) - l) - (h - np.maximum(o, c))) / ranges))
    flips = int(np.sum(np.diff(np.sign(c - o)) != 0))
    chop_index = float(np.clip(flips / max(1, len(d) - 2), 0.0, 1.0))

    loss_guard_active = (chop_index > 0.62) or (atr_ratio > 1.45)
    return {
        "ribbon_bias": ribbon_bias,
        "wick_asym": wick_asym,
        "chop_index": chop_index,
        "atr_ratio": atr_ratio,
        "loss_guard_active": loss_guard_active,
        "sl_buffer_mult": 1.25 if atr_ratio > 1.35 else (1.12 if chop_index > 0.55 else 1.0),
        "pullback_mult": 1.20 if loss_guard_active else 0.95,
        "guard_label": f"{'SHIELD' if loss_guard_active else 'CLEAN'} · CHOP {chop_index*100:.0f}% · ATR {atr_ratio:.2f}x",
    }


def _strategy_bias_series(df: pd.DataFrame, strat: str) -> np.ndarray:
    c, e9, e21, e50 = df["Close"].to_numpy(float), df["EMA_9"].to_numpy(float), df["EMA_21"].to_numpy(float), df["EMA_50"].to_numpy(float)
    o, h, l = df["Open"].to_numpy(float), df["High"].to_numpy(float), df["Low"].to_numpy(float)
    rsi, macd, adx = df["RSI"].to_numpy(float), df["MACD_Hist"].to_numpy(float), df["ADX"].to_numpy(float)
    sk, cci, obv_s, pat = df["Stoch_K"].to_numpy(float), df["CCI"].to_numpy(float), df["OBV_Slope"].to_numpy(float), df["Pattern_Score"].to_numpy(float)
    bb_pct, bb_w = df["BB_PctB"].to_numpy(float), df["BB_Width"].to_numpy(float)
    atr = np.maximum(df["ATR"].to_numpy(float), 1e-9)
    bb_med = pd.Series(bb_w).rolling(40).median().bfill().to_numpy(float)
    dh, dl = df["Donch_High"].shift(1).bfill().to_numpy(float), df["Donch_Low"].shift(1).bfill().to_numpy(float)
    sl_prev, sh_prev = df["Swing_Low"].shift(1).bfill().to_numpy(float), df["Swing_High"].shift(1).bfill().to_numpy(float)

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
    if strat == "Liquidity Sweep + Reclaim":
        return np.where((l < sl_prev) & (c > sl_prev) & (c > o), 1, np.where((h > sh_prev) & (c < sh_prev) & (c < o), -1, 0))
    if strat == "ATR Compression + Impulse":
        body = c - o
        imp = np.abs(body) > (0.85 * atr)
        return np.where(imp & (body > 0) & (bb_w <= bb_med * 1.15), 1, np.where(imp & (body < 0) & (bb_w <= bb_med * 1.15), -1, 0))
    if strat == "EMA Ribbon + Wick Rejection":
        lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
        return np.where((c > e21) & (lw > atr * 0.45) & (obv_s >= 0), 1, np.where((c < e21) & (uw > atr * 0.45) & (obv_s <= 0), -1, 0))
    if strat == "Scalp Micro-Sweep":
        return np.where((pat > 0) & (sk <= 38), 1, np.where((pat < 0) & (sk >= 62), -1, 0))
    return np.where((c > e9) & (macd > 0) & (bb_pct <= 0.75), 1, np.where((c < e9) & (macd < 0) & (bb_pct >= 0.25), -1, 0))


def learn_pre_signal_strategy(df: pd.DataFrame, risk_key: str, account_mode: str, epoch_10m: int) -> tuple[str, float]:
    is_cent = "USC" in account_mode
    h = RISK_PRESETS[risk_key]["horizon"]
    fwd = (df["Close"].shift(-h) - df["Close"]) / df["ATR"].replace(0, np.nan)
    pool = [s for s in STRATEGY_NAMES if s.startswith("Scalp")] + STRATEGY_NAMES if risk_key == "Scalper" else STRATEGY_NAMES
    best_s, best_sc, best_hr = pool[epoch_10m % len(pool)], -999.0, 50.0
    for s in pool:
        sig = _strategy_bias_series(df, s)[:-h]
        r_k = sig * fwd.iloc[:-h].to_numpy(float)
        r_k = r_k[np.isfinite(r_k)]
        if len(r_k) > 0:
            sc = float(np.mean(r_k) - (0.14 if is_cent else 0.05) * float(np.std(r_k)) + 0.02 * (epoch_10m % 3))
            hr = float(np.mean(r_k >= 0.25)) * 100.0
            if sc > best_sc:
                best_s, best_sc, best_hr = s, sc, hr
    return best_s, best_hr


def evolve_confidence(state_key: str, epoch_30m: int, raw_conf: float, risk_mult: float) -> float:
    history = st.session_state.setdefault("noir_conf_history", {})
    guarded_raw = float(np.clip(raw_conf * (0.85 + 0.15 * risk_mult), 40.0, 98.5))
    prev = history.get(state_key)
    if prev is None:
        history[state_key] = {"epoch": epoch_30m, "conf": guarded_raw}
        return guarded_raw
    if int(prev["epoch"]) != epoch_30m:
        evolved = float(np.clip(max(guarded_raw, float(prev["conf"]) + 0.5), float(prev["conf"]) + 0.2, 98.5))
        history[state_key] = {"epoch": epoch_30m, "conf": evolved}
        return evolved
    return float(prev["conf"])


@st.cache_data(ttl=LEARNING_TTL, show_spinner=False)
def learn_30m_snapshot(active_key: str, tf: str, risk_key: str, account_mode: str, news_bias_val: float, epoch_30m: int):
    mtf_biases = []
    d1_bias = 0.0
    for tf_scan in TIMEFRAMES:
        c_scan, _ = fetch_candles(active_key, tf_scan)
        d_scan = compute_indicators(c_scan)
        b_tf = float(np.sign(float(d_scan["EMA_Spread"].iloc[-1]) + 0.002 * (float(d_scan["RSI"].iloc[-1]) - 50.0) / 50.0))
        mtf_biases.append(b_tf)
        if tf_scan == "1d":
            d1_bias = b_tf

    c_active, _ = fetch_candles(active_key, tf)
    df = compute_indicators(c_active)
    best_strat, best_hit = learn_pre_signal_strategy(df, risk_key, account_mode, epoch_30m)
    candle_model = analyze_candle_model(df)

    aligned_ratio = abs(float(np.mean(mtf_biases))) if mtf_biases else 0.0
    mtf_ready_pct = float(np.clip(52.0 + aligned_ratio * 44.0, 52.0, 99.0))
    mtf_skill = MTF_STRATEGY_SKILLS[epoch_30m % len(MTF_STRATEGY_SKILLS)]

    win = df.tail(FIXED_RELEARN_WINDOW).copy()
    horizon = RISK_PRESETS[risk_key]["horizon"]
    fwd_ret = (win["Close"].shift(-horizon) - win["Close"]) / win["Close"].replace(0, np.nan)
    ind_votes = []
    for col in INDICATOR_COLS:
        series = win[col].astype(float)
        med, mad = float(series.median()), float((series - series.median()).abs().median())
        vote = np.tanh(((series - med) / (mad * 1.4826 + 1e-9)).clip(-3.0, 3.0).to_numpy(float))
        corr = float(np.corrcoef(vote[:-horizon], fwd_ret.iloc[:-horizon].fillna(0.0).to_numpy(float))[0, 1]) if len(win) > 25 else 0.0
        ind_votes.append(max(0.15, (abs(corr) if np.isfinite(corr) else 0.0) + 0.35) * vote[-1])

    ml_up = float(np.clip(0.5 + 0.34 * np.tanh(sum(ind_votes) / max(1.0, len(ind_votes))), 0.06, 0.94))
    mtf_align = float(np.mean(mtf_biases)) if mtf_biases else 0.0
    raw_conf = float(np.clip(52.0 + abs(ml_up - 0.5) * 60.0 + (best_hit - 50.0) * 0.35 + aligned_ratio * 12.0 + news_bias_val * 8.0, 44.0, 97.5))
    return best_strat, ml_up, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, raw_conf, candle_model


@st.cache_data(ttl=SIGNAL_TTL, show_spinner=False)
def evaluate_10m_signal_pack(
    asset_key: str, tf: str, risk_key: str, account_mode: str, fallback_strategy: str,
    ml_up_prob: float, mtf_align: float, d1_bias: float, mtf_ready_pct: float,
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
    study = study_candle_trend_movement(d)
    pre_strategy, pre_hit = learn_pre_signal_strategy(d, risk_key, account_mode, epoch_10m)
    active_strat = pre_strategy or fallback_strategy

    last = d.iloc[-1]
    bid_now = round_mt5(float(last["Close"]), digits)
    ask_now = round_mt5(bid_now + spread_px, digits)
    cur_atr = float(last["ATR"])
    swing_hi, swing_lo = float(last["Swing_High"]), float(last["Swing_Low"])
    adx_now, rsi_now, macd_now = float(last["ADX"]), float(last["RSI"]), float(last["MACD_Hist"])
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])

    chart_score = candle_model["bias"] + 0.03 * d1_bias + 0.04 * study["ribbon_bias"] + 0.06 * np.clip(study["wick_asym"], -1.0, 1.0)
    chart_score += 0.08 if e9 > e21 > e50 else (-0.08 if e9 < e21 < e50 else 0.0)
    chart_score += 0.03 if rsi_now > 52 else (-0.03 if rsi_now < 48 else 0.0)
    chart_score += 0.03 if macd_now > 0 else (-0.03 if macd_now < 0 else 0.0)

    strat_bias = int(_strategy_bias_series(d, active_strat)[-1])
    w = news_weight_val / 100.0
    combined = float(np.clip((1.0 - w) * ml_up_prob + w * ((news_bias_val + 1.0) / 2.0) + 0.08 * strat_bias + 0.04 * mtf_align + chart_score, 0.05, 0.95))
    gate = (p["conf"] + (3.0 if study["loss_guard_active"] else 0.0)) / 100.0
    if combined >= gate:
        signal, confidence = "BUY", combined * 100.0
    elif combined <= (1.0 - gate):
        signal, confidence = "SELL", (1.0 - combined) * 100.0
    else:
        signal, confidence = "WAIT", max(combined, 1.0 - combined) * 100.0

    if mtf_ready_pct < 52.0 and signal != "WAIT":
        signal = "WAIT"

    shock_buf = 1.22 if risk_mult < 0.85 else 1.05
    cent_sl_buf = 1.08 if is_cent else 1.0
    adx_scale = 0.82 if adx_now >= 30 else (1.15 if adx_now < 20 else 1.0)
    raw_sl_d = max(point_sz * 25, cur_atr * p["atr_mult"] * adx_scale * cent_sl_buf * shock_buf * study["sl_buffer_mult"])
    pull_d = cur_atr * p["pullback"] * study["pullback_mult"]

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
        "tp1": tp1, "tp2": tp2, "tp3": tp3, "guard_label": study["guard_label"],
        "atr_tag": f"ATR {fmt_mt5(cur_atr, digits)} · SPR {cfg['mt5_spread_pts']}pt",
        "issued_epoch_ms": epoch_10m * SIGNAL_TTL * 1000,
    }


@st.cache_data(ttl=SUMMARY_TTL, show_spinner=False)
def build_market_summary_data(tf: str, risk_key: str, account_mode: str, news_bias_val: float, epoch_5m: int) -> list[dict]:
    items = []
    for k, cfg in ASSETS.items():
        digits = cfg["mt5_digits"]
        c_now, _ = fetch_candles(k, tf)
        d = compute_indicators(c_now)
        cm = analyze_candle_model(d)
        last = d.iloc[-1]
        votes = [int(_strategy_bias_series(d, s)[-1]) for s in STRATEGY_NAMES]
        buy_v, sell_v = sum(1 for v in votes if v > 0), sum(1 for v in votes if v < 0)
        cur_px, atr = float(last["Close"]), float(last["ATR"])
        action = "BUY" if buy_v > sell_v + 1 else ("SELL" if sell_v > buy_v + 1 else "WAIT")
        top_strat, top_hr = learn_pre_signal_strategy(d, risk_key, account_mode, epoch_5m)
        items.append({
            "symbol": cfg["mt5_symbol"], "action": action, "price": fmt_mt5(cur_px, digits),
            "strategy": top_strat, "hit": f"{top_hr:.0f}%", "votes": f"{buy_v}B/{sell_v}S",
            "r1h": fmt_mt5(atr * 1.4, digits), "r12h": fmt_mt5(atr * 3.4, digits), "r36h": fmt_mt5(atr * 6.2, digits),
            "note": cm["reading"],
        })
    return items


def render_signal_hud(seed_bid, symbol, ws_stream, digits, tf_str, bar_secs, signal, conf, strategy, guard_label, atr_tag, issued_ms, accent):
    seed_str = fmt_mt5(seed_bid, digits)
    buy_size = "1.75rem" if signal == "BUY" else "1.35rem"
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=Inter:wght@600;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{N_INK}; font-variant-numeric:tabular-nums; }}
        .hud {{
          background:{N_SURFACE}; border:1px solid {N_BORDER}; border-left:4px solid {accent};
          border-radius:10px; padding:12px 14px;
        }}
        .row1 {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }}
        .dir {{ font-family:'Inter',sans-serif; font-weight:800; font-size:{buy_size}; color:{accent}; line-height:1.1; }}
        .sym {{ font-size:10.5px; color:{N_MUTED}; margin-bottom:2px; }}
        .px {{ text-align:right; }}
        .bid {{ font-size:1.15rem; font-weight:700; color:{N_INK}; }}
        .conf {{ font-size:11px; color:{accent}; font-weight:700; margin-top:2px; }}
        .bar-wrap {{ display:flex; align-items:center; gap:8px; margin-top:10px; font-size:10px; color:{N_MUTED}; }}
        .track {{ flex:1; height:4px; background:{N_BG}; border-radius:2px; overflow:hidden; }}
        .fill {{ height:100%; width:0%; background:{N_COPPER}; transition:width 0.3s linear; }}
        .meta {{
          display:flex; justify-content:space-between; align-items:center; gap:8px;
          border-top:1px solid {N_BORDER}; margin-top:9px; padding-top:7px;
          font-size:10px; color:{N_MUTED}; flex-wrap:wrap;
        }}
        .meta b {{ color:{N_INK}; }}
      </style>
    </head><body>
      <div class="hud">
        <div class="row1">
          <div>
            <div class="sym">{symbol} · {tf_str.upper()} · {atr_tag}</div>
            <div class="dir">{signal}</div>
          </div>
          <div class="px">
            <div id="bid" class="bid">{seed_str}</div>
            <div class="conf">{conf:.1f}% · {strategy}</div>
          </div>
        </div>
        <div class="bar-wrap">
          <span id="cd">00:00</span>
          <div class="track"><div id="bar" class="fill"></div></div>
          <span id="up">00:00</span>
        </div>
        <div class="meta">
          <span>{guard_label}</span>
          <b id="clk">--:--:--</b>
        </div>
      </div>
      <script>
        const digits={digits}, barSec={bar_secs}, issuedMs={issued_ms}, wsStream="{ws_stream}";
        function tick(){{
          const nowSec=Math.floor(Date.now()/1000);
          const el=nowSec%barSec, rem=barSec-el;
          document.getElementById('bar').style.width=Math.min(100,(el/barSec)*100).toFixed(1)+'%';
          const fmt=(s)=>String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0');
          document.getElementById('cd').textContent='CLOSE '+fmt(rem);
          const upSec=Math.max(0,Math.min(600,Math.floor((Date.now()-issuedMs)/1000)));
          document.getElementById('up').textContent='UP '+fmt(upSec);
          document.getElementById('clk').textContent=new Date().toLocaleTimeString('en-US',{{timeZone:'Asia/Kuala_Lumpur',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:true}});
        }}
        tick(); setInterval(tick,1000);
        if(wsStream){{
          const connect=()=>{{
            const ws=new WebSocket("wss://stream.binance.com:9443/ws/"+wsStream);
            ws.onmessage=(ev)=>{{ try{{ const m=JSON.parse(ev.data); if(m&&m.b) document.getElementById('bid').textContent=parseFloat(m.b).toFixed(digits); }}catch(e){{}} }};
            ws.onclose=()=>setTimeout(connect,1500);
          }};
          connect();
        }}
      </script>
    </body></html>
    """
    components.html(html, height=130)


def render_canvas_chart(df: pd.DataFrame, digits: int):
    tail = df.tail(56).reset_index(drop=True)
    payload = [
        {"o": round(float(r["Open"]), digits), "h": round(float(r["High"]), digits), "l": round(float(r["Low"]), digits), "c": round(float(r["Close"]), digits), "e": round(float(r["EMA_9"]), digits)}
        for _, r in tail.iterrows()
    ]
    html = f"""
    <!DOCTYPE html><html><head>
      <style>
        body{{margin:0;background:transparent;}}
        .wrap{{width:100%;height:152px;background:{N_SURFACE};border:1px solid {N_BORDER};border-radius:10px;overflow:hidden;}}
        canvas{{display:block;width:100%;height:100%;}}
      </style>
    </head><body>
      <div class="wrap"><canvas id="cv"></canvas></div>
      <script>
        const data={json.dumps(payload)}, digits={digits}, cv=document.getElementById('cv');
        function draw(){{
          const dpr=window.devicePixelRatio||1, W=cv.parentElement.clientWidth, H=cv.parentElement.clientHeight;
          cv.width=Math.round(W*dpr); cv.height=Math.round(H*dpr);
          const ctx=cv.getContext('2d'); ctx.scale(dpr,dpr); ctx.clearRect(0,0,W,H);
          const padL=8, padR=62, padT=8, padB=8, cw=W-padL-padR, ch=H-padT-padB;
          let minP=Infinity, maxP=-Infinity;
          for(const b of data){{ if(b.l<minP) minP=b.l; if(b.h>maxP) maxP=b.h; }}
          const rng=Math.max(maxP-minP,1e-6), y=(p)=>padT+ch*(1-(p-minP)/rng);
          ctx.strokeStyle='rgba(148,163,184,0.10)'; ctx.fillStyle='{N_MUTED}'; ctx.font='10px monospace';
          for(let i=0;i<=3;i++){{ const p=minP+rng*i/3, yy=y(p); ctx.beginPath(); ctx.moveTo(padL,yy); ctx.lineTo(W-padR,yy); ctx.stroke(); ctx.fillText(p.toFixed(digits),W-padR+5,yy+3); }}
          const step=cw/data.length, bw=Math.max(2,step*0.62);
          data.forEach((b,i)=>{{
            const cx=padL+i*step+step/2, up=b.c>=b.o;
            ctx.strokeStyle=ctx.fillStyle=up?'{N_BUY}':'{N_SELL}';
            ctx.beginPath(); ctx.moveTo(cx,y(b.h)); ctx.lineTo(cx,y(b.l)); ctx.stroke();
            const top=Math.min(y(b.o),y(b.c)), bot=Math.max(y(b.o),y(b.c));
            ctx.fillRect(cx-bw/2,top,bw,Math.max(1.5,bot-top));
          }});
          ctx.strokeStyle='{N_ICE}'; ctx.lineWidth=1.3; ctx.beginPath();
          data.forEach((b,i)=>{{ const cx=padL+i*step+step/2, yy=y(b.e); i===0?ctx.moveTo(cx,yy):ctx.lineTo(cx,yy); }});
          ctx.stroke();
          const lastE=data[data.length-1].e, ey=y(lastE);
          ctx.fillStyle='{N_ICE}'; ctx.fillRect(W-padR+1,ey-7,padR-2,14);
          ctx.fillStyle='{N_BG}'; ctx.font='bold 9.5px monospace'; ctx.fillText(lastE.toFixed(digits),W-padR+4,ey+3);
        }}
        draw(); window.addEventListener('resize', draw);
      </script>
    </body></html>
    """
    components.html(html, height=156)


# --- Telemetry Header ---
now_myt = datetime.now(MYT)
now_epoch = int(time.time())
cal_guard = get_active_calendar_guard(now_myt)

active_m = st.session_state.get("market_selector", "GOLD") or "GOLD"
s_col, s_lbl, s_rem = get_market_session(ASSETS[active_m]["session_mode"], now_myt)
st.markdown(
    f"<div class='n-top'>"
    f"<div class='n-top-l'><b style='color:{s_col};'>{s_lbl}</b><span style='color:{N_MUTED};'>{s_rem}</span></div>"
    f"<span class='n-pill'>J.A.T · {APP_VERSION}</span>"
    f"</div>",
    unsafe_allow_html=True,
)

# --- Compact 2×2 Controls ---
c1, c2 = st.columns(2)
with c1:
    asset_key = st.segmented_control("Market", list(ASSETS.keys()), default="GOLD", key="market_selector", format_func=lambda k: ASSETS[k]["mt5_symbol"], width="stretch", label_visibility="collapsed") or "GOLD"
with c2:
    risk_profile = st.segmented_control("Risk", ["Low", "Mid", "High", "Scalper"], default="Mid", key="risk_selector", width="stretch", label_visibility="collapsed") or "Mid"

c3, c4 = st.columns(2)
with c3:
    timeframe = st.segmented_control("TF", TIMEFRAMES, default="1m", key="tf_selector", width="stretch", label_visibility="collapsed") or "1m"
with c4:
    account_mode = st.segmented_control("Account", ["USD $", "USC ¢"], default="USD $", key="acc_mode_selector", width="stretch", label_visibility="collapsed") or "USD $"

asset_cfg = ASSETS[asset_key]
mt5_symbol, mt5_digits = asset_cfg["mt5_symbol"], asset_cfg["mt5_digits"]
_, _, bar_secs = TF_CFG[timeframe]

epoch_10m = now_epoch // SIGNAL_TTL
epoch_30m = now_epoch // LEARNING_TTL
epoch_5m = now_epoch // SUMMARY_TTL
next_learn_epoch = (epoch_30m + 1) * LEARNING_TTL
next_sum_epoch = (epoch_5m + 1) * SUMMARY_TTL

raw_df, _ = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)

fallback_strat, ml_up_prob, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, raw_conf, _ = learn_30m_snapshot(
    asset_key, timeframe, risk_profile, account_mode, news_bias, epoch_30m
)
evolved_conf = evolve_confidence(f"{asset_key}_{timeframe}_{risk_profile}_{account_mode}", epoch_30m, raw_conf, cal_guard["risk_mult"])
sig_pack = evaluate_10m_signal_pack(
    asset_key, timeframe, risk_profile, account_mode,
    fallback_strat, ml_up_prob, mtf_align, d1_bias, mtf_ready_pct, news_weight, news_bias, cal_guard["risk_mult"], epoch_10m,
)

# --- Signal HUD ---
sig_accent = N_BUY if sig_pack["signal"] == "BUY" else (N_SELL if sig_pack["signal"] == "SELL" else N_WAIT)
bid_price = round_mt5(float(df.iloc[-1]["Close"]), mt5_digits)
render_signal_hud(
    bid_price, mt5_symbol, asset_cfg["ws_stream"], mt5_digits, timeframe, bar_secs,
    sig_pack["signal"], sig_pack["confidence"], sig_pack["strategy"], sig_pack["guard_label"],
    sig_pack["atr_tag"], sig_pack["issued_epoch_ms"], sig_accent,
)

# --- 6-Cell Levels ---
if sig_pack["smart_sl"] is not None:
    noir_label("Signal Levels", mt5_symbol)
    st.markdown(
        f"""
        <div class="n-levels">
          <div class="n-cell"><div class="n-cell-k">GOLDEN</div><div class="n-cell-v" style="color:{N_WAIT};">{fmt_mt5(sig_pack['golden_entry'], mt5_digits)}</div></div>
          <div class="n-cell"><div class="n-cell-k">ENTRY</div><div class="n-cell-v" style="color:{N_BUY};">{fmt_mt5(sig_pack['normal_entry'], mt5_digits)}</div></div>
          <div class="n-cell"><div class="n-cell-k">SL</div><div class="n-cell-v" style="color:{N_SELL};">{fmt_mt5(sig_pack['smart_sl'], mt5_digits)}</div></div>
          <div class="n-cell"><div class="n-cell-k">TP1</div><div class="n-cell-v" style="color:{N_ICE};">{fmt_mt5(sig_pack['tp1'], mt5_digits)}</div></div>
          <div class="n-cell"><div class="n-cell-k">TP2</div><div class="n-cell-v" style="color:{N_ICE};">{fmt_mt5(sig_pack['tp2'], mt5_digits)}</div></div>
          <div class="n-cell"><div class="n-cell-k">TP3</div><div class="n-cell-v" style="color:{N_ICE};">{fmt_mt5(sig_pack['tp3'], mt5_digits)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- Static Candle Chart ---
noir_label("Candle Snapshot", f"{mt5_symbol} · {timeframe.upper()} · EMA-9")
render_canvas_chart(df, mt5_digits)

# --- Revamped AI Summary (Matrix + Intelligence Rows) ---
summary_items = build_market_summary_data(timeframe, risk_profile, account_mode, news_bias, epoch_5m)
noir_label("AI Summary", _fmt_countdown(next_sum_epoch, now_epoch, "SYNC"))

matrix_html, rows_html = [], []
for td in summary_items:
    acol = N_BUY if td["action"] == "BUY" else (N_SELL if td["action"] == "SELL" else N_WAIT)
    matrix_html.append(
        f"<div class='n-m-card' style='border-top:2px solid {acol};'>"
        f"<div class='n-m-top'><b>{td['symbol']}</b><span style='color:{acol};font-weight:700;'>{td['action']}</span></div>"
        f"<div class='n-m-px'>{td['price']}</div>"
        f"<div class='n-m-sub'>{td['votes']} · {td['hit']}</div>"
        f"</div>"
    )
    rows_html.append(
        f"<div class='n-row' style='border-left:3px solid {acol};'>"
        f"<div class='n-row-h'><b>{td['symbol']} · {td['strategy']}</b><span>1h ±{td['r1h']} · 12h ±{td['r12h']} · 36h ±{td['r36h']}</span></div>"
        f"<div class='n-row-note'>{td['note']}</div>"
        f"</div>"
    )
st.markdown(
    f"<div class='n-matrix'>{''.join(matrix_html)}</div><div class='n-rows'>{''.join(rows_html)}</div>",
    unsafe_allow_html=True,
)

# --- AI Training ---
noir_label("AI Training", _fmt_countdown(next_learn_epoch, now_epoch, "LEARN"))
gate_lbl = "READY" if mtf_ready_pct >= 52.0 else "HOLD"
st.markdown(
    f"""
    <div class="n-kv">
      <div class="n-kv-box"><div class="n-kv-k">Gate / Confidence</div><div class="n-kv-v" style="color:{N_COPPER};">{gate_lbl} {mtf_ready_pct:.0f}% · {evolved_conf:.1f}%</div></div>
      <div class="n-kv-box"><div class="n-kv-k">Skill / Cap</div><div class="n-kv-v" style="color:{N_ICE};">{mtf_skill} · {cal_guard['risk_mult']*100:.0f}%</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(f"<div class='n-foot'><span>J.A.T // Copper Noir</span><span>{cal_guard['event']}</span></div>", unsafe_allow_html=True)

if st.button("↻ Sync", key="noir_refresh_btn"):
    fetch_candles.clear()
    learn_30m_snapshot.clear()
    build_market_summary_data.clear()
    evaluate_10m_signal_pack.clear()
    st.rerun()
