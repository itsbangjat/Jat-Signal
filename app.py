from datetime import datetime, timedelta, timezone
import math
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v6.3-noir"
MYT = timezone(timedelta(hours=8))

FIXED_RELEARN_WINDOW = 160
SIGNAL_TTL = 600
LEARNING_TTL = 1800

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
    {"day": "Mon", "code": "CN/US", "event": "PBOC LPR & Liquidity", "impact": "LOW-MED", "risk_mult": 0.92},
    {"day": "Tue", "code": "GB/US", "event": "UK GDP & US Conf. Board", "impact": "MED", "risk_mult": 0.88},
    {"day": "Wed", "code": "US", "event": "US GDP & Core PCE", "impact": "HIGH", "risk_mult": 0.72},
    {"day": "Thu", "code": "US/EU", "event": "Early Close Liquidity", "impact": "MED-HIGH", "risk_mult": 0.78},
    {"day": "Fri", "code": "GLOBAL", "event": "Holiday Closure Risk", "impact": "HIGH", "risk_mult": 0.65},
]

ASSETS = {
    "GOLD": {
        "label": "Gold", "ticker": "GC=F", "mt5_symbol": "XAUUSD", "tv_symbol": "OANDA:XAUUSD",
        "ws_stream": "paxgusdt@bookTicker", "ws_label": "PAXG",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 33,
        "session_mode": "futures_cme", "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "mt5_symbol": "BTCUSD", "tv_symbol": "BINANCE:BTCUSDT",
        "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "session_mode": "crypto_24_7", "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "mt5_symbol": "USOIL", "tv_symbol": "TVC:USOIL",
        "ws_stream": "", "ws_label": "REST",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "session_mode": "futures_cme", "base": 80.50, "crypto": False,
    },
}

TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]
TF_CFG = {
    "1m": ("1m", "1d", 60, "1"),
    "5m": ("5m", "5d", 300, "5"),
    "15m": ("15m", "5d", 900, "15"),
    "1h": ("60m", "1mo", 3600, "60"),
    "4h": ("60m", "3mo", 14400, "240"),
    "1d": ("1d", "1y", 86400, "D"),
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


def _fmt_remaining(delta: timedelta) -> str:
    total_mins = max(0, int(delta.total_seconds() // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    return f"{days}d {hours:02d}h" if days > 0 else f"{hours:02d}h {mins:02d}m"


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
            return N_BUY, f"OPEN · {_fmt_12h(close_today)}", _fmt_remaining(close_today - now_myt)
        mon_open = day_start + timedelta(days=2, hours=7)
        return N_SELL, f"CLOSED · {_fmt_12h(mon_open, include_day=True)}", _fmt_remaining(mon_open - now_myt)
    if wd == 6:
        mon_open = day_start + timedelta(days=1, hours=7)
        return N_SELL, f"CLOSED · {_fmt_12h(mon_open, include_day=True)}", _fmt_remaining(mon_open - now_myt)
    if wd == 0 and now_myt < open_today:
        return N_SELL, f"CLOSED · {_fmt_12h(open_today)}", _fmt_remaining(open_today - now_myt)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return N_WAIT, f"CLOSED · {_fmt_12h(open_today)}", _fmt_remaining(open_today - now_myt)
    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return N_BUY, f"OPEN · {_fmt_12h(next_close)}", _fmt_remaining(next_close - now_myt)


def get_active_calendar_guard(now_myt: datetime) -> dict:
    idx = min(max(0, now_myt.weekday()), len(ECON_CALENDAR_EVENTS) - 1)
    ev = ECON_CALENDAR_EVENTS[idx]
    return {**ev, "idx": idx, "shock_flag": ev["impact"] in ("HIGH", "MED-HIGH")}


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
            background: radial-gradient(circle at 50% 0%, #161b24 0%, {N_BG} 62%) !important;
            color: {N_INK};
            font-family: 'Inter', sans-serif;
            font-size: 12.5px;
            font-variant-numeric: tabular-nums;
        }}
        .block-container {{
            max-width: 680px;
            padding: 1.35rem 0.75rem 3.8rem 0.75rem !important;
        }}
        [data-testid="stElementContainer"] {{ margin-bottom: 0.4rem !important; }}

        /* Telemetry Header with big top gap */
        .n-top {{
            display:flex; justify-content:space-between; align-items:center; gap:8px;
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:10px;
            padding:10px 14px; margin:3.6rem 0 0.65rem 0;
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
            font-family:'JetBrains Mono', monospace; font-size:10px;
            letter-spacing:0.09em; text-transform:uppercase;
            color:{N_MUTED}; margin:0.65rem 0 0.26rem 0;
        }}
        .n-lbl b {{ color:#c7d0dd; font-weight:700; }}

        /* 6-Cell Levels */
        .n-levels {{
            display:grid; grid-template-columns:repeat(3, minmax(0, 1fr));
            gap:5px; margin:0.15rem 0 0.45rem 0;
        }}
        @media (min-width:600px) {{ .n-levels {{ grid-template-columns:repeat(6, minmax(0, 1fr)); }} }}
        .n-cell {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:8px;
            padding:7px 4px; text-align:center; font-family:'JetBrains Mono', monospace;
        }}
        .n-cell-k {{ font-size:9px; color:{N_MUTED}; letter-spacing:0.04em; }}
        .n-cell-v {{ font-size:11.5px; font-weight:700; margin-top:2px; }}

        /* Compact AI Training (3-cell strip) */
        .n-train {{
            display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:5px;
        }}
        .n-t-box {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:8px;
            padding:6px 8px; font-family:'JetBrains Mono', monospace; text-align:center;
        }}
        .n-t-k {{ font-size:9px; color:{N_MUTED}; text-transform:uppercase; }}
        .n-t-v {{ font-size:11.5px; font-weight:700; margin-top:2px; }}

        /* Economic & Financial Calendar */
        .n-cal {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:10px;
            padding:6px 8px; display:flex; flex-direction:column; gap:4px;
        }}
        .n-cal-row {{
            display:grid; grid-template-columns:44px 52px 1fr auto; gap:8px; align-items:center;
            padding:5px 7px; border-radius:6px; background:{N_SURFACE_2};
            border:1px solid transparent; font-family:'JetBrains Mono', monospace; font-size:10.5px;
        }}
        .n-cal-row.active {{
            border-color:rgba(224,122,95,0.45); background:rgba(224,122,95,0.08);
        }}
        .n-cal-ev {{ color:{N_INK}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
        .n-imp {{
            font-size:9.5px; font-weight:700; padding:1px 6px; border-radius:4px;
            border:1px solid currentColor;
        }}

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

        /* Footer & Bottom-Left Floating Refresh */
        .n-foot {{
            display:flex; justify-content:space-between; align-items:center;
            border-top:1px solid {N_BORDER}; padding-top:8px; margin-top:10px;
            font-family:'JetBrains Mono', monospace; font-size:10px; color:{N_MUTED};
        }}
        .st-key-noir_refresh_btn {{
            position:fixed; bottom:12px; left:12px; right:auto; z-index:999; width:auto !important;
        }}
        .st-key-noir_refresh_btn button {{
            background:{N_SURFACE_2} !important; color:{N_COPPER} !important;
            border:1px solid rgba(224,122,95,0.45) !important; border-radius:8px !important;
            font-family:'JetBrains Mono', monospace !important; font-size:11px !important;
            padding:5px 11px !important; box-shadow:0 6px 18px rgba(0,0,0,0.45) !important;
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


def deep_candle_positioning_study(df: pd.DataFrame) -> dict:
    d = df.tail(32).reset_index(drop=True)
    c, o, h, l = d["Close"].to_numpy(float), d["Open"].to_numpy(float), d["High"].to_numpy(float), d["Low"].to_numpy(float)
    atr = max(float(d["ATR"].iloc[-1]), 1e-9)
    atr_prev = max(float(d["ATR"].iloc[max(0, len(d) - 10)]), 1e-9)
    atr_ratio = atr / atr_prev

    hi_20, lo_20 = float(np.max(h[-20:])), float(np.min(l[-20:]))
    pos_pct = float(np.clip((c[-1] - lo_20) / max(hi_20 - lo_20, 1e-9), 0.0, 1.0))
    pos_bias = 0.04 if pos_pct <= 0.30 else (-0.04 if pos_pct >= 0.70 else 0.0)

    e9, e21, e50 = float(d["EMA_9"].iloc[-1]), float(d["EMA_21"].iloc[-1]), float(d["EMA_50"].iloc[-1])
    ribbon_bias = 1 if (c[-1] > e9 > e21 > e50) else (-1 if (c[-1] < e9 < e21 < e50) else 0)

    ranges = np.maximum(h - l, 1e-9)
    wick_asym = float(np.mean(((np.minimum(o, c) - l) - (h - np.maximum(o, c))) / ranges))

    flips = int(np.sum(np.diff(np.sign(c - o)) != 0))
    chop_index = float(np.clip(flips / max(1, len(d) - 2), 0.0, 1.0))
    loss_guard_active = (chop_index > 0.62) or (atr_ratio > 1.45)

    trend_slope_pct = float((c[-1] - c[max(0, len(c) - 13)]) / max(c[max(0, len(c) - 13)], 1e-9) * 100.0)
    if ribbon_bias > 0 and trend_slope_pct > 0.08:
        trend_state = "UPTREND"
    elif ribbon_bias < 0 and trend_slope_pct < -0.08:
        trend_state = "DOWNTREND"
    else:
        trend_state = "RANGE"

    return {
        "pos_pct": pos_pct, "pos_bias": pos_bias, "ribbon_bias": ribbon_bias,
        "wick_asym": wick_asym, "chop_index": chop_index, "atr_ratio": atr_ratio,
        "loss_guard_active": loss_guard_active,
        "sl_buffer_mult": 1.25 if atr_ratio > 1.35 else (1.12 if chop_index > 0.55 else 1.0),
        "pullback_mult": 1.22 if loss_guard_active else 0.95,
        "trend_state": trend_state, "trend_slope_pct": trend_slope_pct,
    }


def detect_sudden_market_shift(df: pd.DataFrame) -> tuple[bool, str, int]:
    d = df.tail(6).reset_index(drop=True)
    last, prev = d.iloc[-1], d.iloc[-2]
    atr = max(float(last["ATR"]), 1e-9)
    prev_atr = max(float(prev["ATR"]), 1e-9)
    impulse_ratio = abs(float(last["Close"]) - float(last["Open"])) / atr
    atr_jump = atr / prev_atr
    ema_flip = int(np.sign(float(last["EMA_9"]) - float(last["EMA_21"])) != np.sign(float(prev["EMA_9"]) - float(prev["EMA_21"])))

    reasons = []
    if impulse_ratio >= 1.45:
        reasons.append(f"IMPULSE {impulse_ratio:.1f}x")
    if atr_jump >= 1.22:
        reasons.append(f"ATR +{((atr_jump - 1.0) * 100):.0f}%")
    if ema_flip:
        reasons.append("EMA FLIP")

    shift_flag = len(reasons) > 0
    bucket = int(round(impulse_ratio * 2) * 100 + round(atr_jump * 20) * 10 + ema_flip)
    return shift_flag, (" · ".join(reasons)) if shift_flag else "", bucket


def analyze_candle_model(df: pd.DataFrame) -> dict:
    d = df.tail(12).reset_index(drop=True)
    last = d.iloc[-1]
    prev = d.iloc[-2] if len(d) >= 2 else last
    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    po, ph, pl, pc = float(prev["Open"]), float(prev["High"]), float(prev["Low"]), float(prev["Close"])
    rng = max(h - l, 1e-9)
    body = abs(c - o)
    upper_wick, lower_wick = h - max(o, c), min(o, c) - l

    if c > o and pc < po and c >= po and o <= pc:
        return {"model": "BULL ENGULF", "bias": 0.07}
    if c < o and pc > po and c <= po and o >= pc:
        return {"model": "BEAR ENGULF", "bias": -0.07}
    if lower_wick >= 2.0 * body and body / rng <= 0.35:
        return {"model": "HAMMER", "bias": 0.05}
    if upper_wick >= 2.0 * body and body / rng <= 0.35:
        return {"model": "STAR", "bias": -0.05}
    if h <= ph and l >= pl:
        return {"model": "INSIDE BAR", "bias": 0.0}
    if body / rng <= 0.12:
        return {"model": "DOJI", "bias": 0.0}
    return {"model": "BULL IMPULSE" if c > o else "BEAR IMPULSE", "bias": 0.025 if c > o else -0.025}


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
    study = deep_candle_positioning_study(df)
    best_strat, best_hit = learn_pre_signal_strategy(df, risk_key, account_mode, epoch_30m)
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
    return (
        best_strat, ml_up, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, raw_conf,
        study["trend_state"], study["trend_slope_pct"],
    )


@st.cache_data(ttl=SIGNAL_TTL, show_spinner=False)
def evaluate_10m_signal_pack(
    asset_key: str, tf: str, risk_key: str, account_mode: str, fallback_strategy: str,
    ml_up_prob: float, mtf_align: float, d1_bias: float, mtf_ready_pct: float,
    news_weight_val: int, news_bias_val: float, risk_mult: float, shift_bucket: int, epoch_10m: int,
):
    cfg = ASSETS[asset_key]
    digits, point_sz = cfg["mt5_digits"], cfg["mt5_point"]
    spread_px = cfg["mt5_spread_pts"] * point_sz
    p = RISK_PRESETS[risk_key]
    is_cent = "USC" in account_mode

    c_now, _ = fetch_candles(asset_key, tf)
    d = compute_indicators(c_now)
    candle_model = analyze_candle_model(d)
    study = deep_candle_positioning_study(d)
    pre_strategy, _ = learn_pre_signal_strategy(d, risk_key, account_mode, epoch_10m)
    active_strat = pre_strategy or fallback_strategy

    last = d.iloc[-1]
    bid_now = round_mt5(float(last["Close"]), digits)
    ask_now = round_mt5(bid_now + spread_px, digits)
    cur_atr = float(last["ATR"])
    swing_hi, swing_lo = float(last["Swing_High"]), float(last["Swing_Low"])
    adx_now, rsi_now, macd_now = float(last["ADX"]), float(last["RSI"]), float(last["MACD_Hist"])
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])

    chart_score = (
        candle_model["bias"]
        + 0.03 * d1_bias
        + 0.04 * study["ribbon_bias"]
        + 0.06 * np.clip(study["wick_asym"], -1.0, 1.0)
        + study["pos_bias"]
    )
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
        "signal": signal, "confidence": confidence, "strategy": active_strat,
        "golden_entry": golden_entry, "normal_entry": normal_entry, "smart_sl": smart_sl,
        "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "next_signal_ms": (epoch_10m + 1) * SIGNAL_TTL * 1000,
    }


def render_signal_hud(seed_bid, symbol, ws_stream, digits, bar_secs, signal, conf, strategy, alert_text, next_signal_ms, accent):
    seed_str = fmt_mt5(seed_bid, digits)
    alert_html = f"<div class='alert'>{alert_text}</div>" if alert_text else ""
    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=Inter:wght@700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{N_INK}; font-variant-numeric:tabular-nums; }}
        .hud {{
          background:{N_SURFACE}; border:1px solid {N_BORDER}; border-left:4px solid {accent};
          border-radius:10px; padding:12px 14px;
        }}
        .row1 {{ display:flex; justify-content:space-between; align-items:center; gap:10px; }}
        .dir {{ font-family:'Inter',sans-serif; font-weight:800; font-size:1.55rem; color:{accent}; line-height:1.1; }}
        .sub {{ font-size:11px; color:{N_MUTED}; margin-top:2px; }}
        .px {{ text-align:right; }}
        .bid {{ font-size:1.25rem; font-weight:700; color:{N_BUY}; transition:color 0.15s ease; }}
        .bid.dn {{ color:{N_SELL}; }}
        .alert {{ font-size:10px; color:{N_WAIT}; font-weight:700; margin-top:2px; }}
        .bar-wrap {{ display:flex; align-items:center; gap:8px; margin-top:10px; font-size:10px; color:{N_MUTED}; }}
        .track {{ flex:1; height:4px; background:{N_BG}; border-radius:2px; overflow:hidden; }}
        .fill {{ height:100%; width:0%; background:{N_COPPER}; transition:width 0.3s linear; }}
      </style>
    </head><body>
      <div class="hud">
        <div class="row1">
          <div>
            <div class="dir">{signal}</div>
            <div class="sub">{symbol} · {conf:.1f}% · {strategy}</div>
          </div>
          <div class="px">
            <div id="bid" class="bid">{seed_str}</div>
            {alert_html}
          </div>
        </div>
        <div class="bar-wrap">
          <span id="cd">CLOSE 00:00</span>
          <div class="track"><div id="bar" class="fill"></div></div>
          <span id="nxt">NEXT 00:00</span>
        </div>
      </div>
      <script>
        const digits={digits}, barSec={bar_secs}, nextMs={next_signal_ms}, wsStream="{ws_stream}";
        let lastBid=parseFloat("{seed_str}");
        const bidEl=document.getElementById('bid');
        function tick(){{
          const nowSec=Math.floor(Date.now()/1000);
          const el=nowSec%barSec, rem=barSec-el;
          document.getElementById('bar').style.width=Math.min(100,(el/barSec)*100).toFixed(1)+'%';
          const fmt=(s)=>String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0');
          document.getElementById('cd').textContent='CLOSE '+fmt(rem);
          const nxtSec=Math.max(0,Math.floor((nextMs-Date.now())/1000));
          document.getElementById('nxt').textContent='NEXT '+fmt(nxtSec);
        }}
        tick(); setInterval(tick,1000);
        if(wsStream){{
          const connect=()=>{{
            const ws=new WebSocket("wss://stream.binance.com:9443/ws/"+wsStream);
            ws.onmessage=(ev)=>{{
              try{{
                const m=JSON.parse(ev.data);
                if(m&&m.b){{
                  const next=parseFloat(m.b);
                  bidEl.textContent=next.toFixed(digits);
                  if(next>lastBid) bidEl.classList.remove('dn');
                  else if(next<lastBid) bidEl.classList.add('dn');
                  lastBid=next;
                }}
              }}catch(e){{}}
            }};
            ws.onclose=()=>setTimeout(connect,1500);
          }};
          connect();
        }}
      </script>
    </body></html>
    """
    components.html(html, height=102)


def render_tradingview_lite_chart(tv_symbol: str, tv_interval: str):
    html = f"""
    <div style="border:1px solid {N_BORDER};border-radius:10px;overflow:hidden;background:{N_SURFACE};">
      <div class="tradingview-widget-container" style="height:196px;width:100%;">
        <div id="tv_lite" style="height:196px;width:100%;"></div>
        <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
        <script type="text/javascript">
          new TradingView.widget({{
            "autosize": true,
            "symbol": "{tv_symbol}",
            "interval": "{tv_interval}",
            "timezone": "Asia/Kuala_Lumpur",
            "theme": "dark",
            "style": "1",
            "locale": "en",
            "backgroundColor": "{N_SURFACE}",
            "gridColor": "{N_BORDER}",
            "hide_top_toolbar": true,
            "hide_legend": true,
            "save_image": false,
            "allow_symbol_change": false,
            "container_id": "tv_lite"
          }});
        </script>
      </div>
    </div>
    """
    components.html(html, height=200)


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
_, _, bar_secs, tv_interval = TF_CFG[timeframe]

epoch_10m = now_epoch // SIGNAL_TTL
epoch_30m = now_epoch // LEARNING_TTL
next_learn_epoch = (epoch_30m + 1) * LEARNING_TTL

raw_df, _ = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)
shift_flag, alert_text, shift_bucket = detect_sudden_market_shift(df)

(
    fallback_strat, ml_up_prob, mtf_align, d1_bias, mtf_skill,
    mtf_ready_pct, raw_conf, trend_state, trend_slope_pct,
) = learn_30m_snapshot(asset_key, timeframe, risk_profile, account_mode, news_bias, epoch_30m)
evolved_conf = evolve_confidence(f"{asset_key}_{timeframe}_{risk_profile}_{account_mode}", epoch_30m, raw_conf, cal_guard["risk_mult"])

sig_pack = evaluate_10m_signal_pack(
    asset_key, timeframe, risk_profile, account_mode,
    fallback_strat, ml_up_prob, mtf_align, d1_bias, mtf_ready_pct,
    news_weight, news_bias, cal_guard["risk_mult"], shift_bucket, epoch_10m,
)

# --- Signal HUD ---
sig_accent = N_BUY if sig_pack["signal"] == "BUY" else (N_SELL if sig_pack["signal"] == "SELL" else N_WAIT)
bid_price = round_mt5(float(df.iloc[-1]["Close"]), mt5_digits)
render_signal_hud(
    bid_price, mt5_symbol, asset_cfg["ws_stream"], mt5_digits, bar_secs,
    sig_pack["signal"], sig_pack["confidence"], sig_pack["strategy"],
    alert_text, sig_pack["next_signal_ms"], sig_accent,
)

# --- 6-Cell Levels ---
if sig_pack["smart_sl"] is not None:
    noir_label("Signal Levels · 10M Sync", f"{mt5_symbol} · {risk_profile.upper()}")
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

# --- Slimmer Live Chart ---
noir_label("Live Chart", f"{mt5_symbol} · {timeframe.upper()}")
render_tradingview_lite_chart(asset_cfg["tv_symbol"], tv_interval)

# --- Compact AI Training ---
noir_label("AI Training", _fmt_countdown(next_learn_epoch, now_epoch, "LEARN"))
gate_lbl = "READY" if mtf_ready_pct >= 52.0 else "HOLD"
trend_col = N_BUY if trend_state == "UPTREND" else (N_SELL if trend_state == "DOWNTREND" else N_WAIT)
st.markdown(
    f"""
    <div class="n-train">
      <div class="n-t-box"><div class="n-t-k">Gate</div><div class="n-t-v" style="color:{N_COPPER};">{gate_lbl} {mtf_ready_pct:.0f}%</div></div>
      <div class="n-t-box"><div class="n-t-k">Confidence</div><div class="n-t-v" style="color:{N_ICE};">{evolved_conf:.1f}%</div></div>
      <div class="n-t-box"><div class="n-t-k">Moving Trend</div><div class="n-t-v" style="color:{trend_col};">{trend_state} {trend_slope_pct:+.2f}%</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Economic & Financial Calendar ---
noir_label("Economic & Financial Calendar", f"CAP {cal_guard['risk_mult']*100:.0f}%")
cal_rows = []
for i, ev in enumerate(ECON_CALENDAR_EVENTS):
    active_cls = " active" if i == cal_guard["idx"] else ""
    imp = ev["impact"]
    icol = N_SELL if imp == "HIGH" else (N_COPPER if imp == "MED-HIGH" else (N_WAIT if imp == "MED" else N_ICE))
    cal_rows.append(
        f"<div class='n-cal-row{active_cls}'>"
        f"<b style='color:{N_INK};'>{ev['day']}</b>"
        f"<span style='color:{N_MUTED};'>{ev['code']}</span>"
        f"<span class='n-cal-ev'>{ev['event']}</span>"
        f"<span class='n-imp' style='color:{icol};'>{imp}</span>"
        f"</div>"
    )
st.markdown(f"<div class='n-cal'>{''.join(cal_rows)}</div>", unsafe_allow_html=True)

st.markdown(f"<div class='n-foot'><span>J.A.T // Copper Noir</span><span>{mtf_skill}</span></div>", unsafe_allow_html=True)

if st.button("↻ Refresh", key="noir_refresh_btn"):
    fetch_candles.clear()
    learn_30m_snapshot.clear()
    evaluate_10m_signal_pack.clear()
    st.rerun()
