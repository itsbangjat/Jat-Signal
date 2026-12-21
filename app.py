from datetime import datetime, timedelta, timezone
import math
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v6.5-noir"
MYT = timezone(timedelta(hours=8))

FIXED_RELEARN_WINDOW = 200
SIGNAL_TTL = 300     # 5-minute signal cycle
LEARNING_TTL = 600   # 10-minute Next Re-Learn cycle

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

AUTO_RELOAD_OPTIONS = {"30s": 30, "1m": 60, "2m": 120}

ECON_CALENDAR_EVENTS = [
    {"day": "Mon", "code": "CN/US", "event": "PBOC LPR & Liquidity", "impact": "LOW-MED", "risk_mult": 0.92},
    {"day": "Tue", "code": "GB/US", "event": "UK GDP & US Conf. Board", "impact": "MED", "risk_mult": 0.88},
    {"day": "Wed", "code": "US", "event": "US GDP & Core PCE", "impact": "HIGH", "risk_mult": 0.72},
    {"day": "Thu", "code": "US/EU", "event": "Early Close Liquidity", "impact": "MED-HIGH", "risk_mult": 0.78},
    {"day": "Fri", "code": "GLOBAL", "event": "Holiday Closure Risk", "impact": "HIGH", "risk_mult": 0.65},
]

ASSETS = {
    "GOLD": {
        "ticker": "GC=F", "mt5_symbol": "XAUUSD", "tv_symbol": "OANDA:XAUUSD",
        "ws_stream": "paxgusdt@bookTicker", "ws_label": "PAXG",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 33,
        "session_mode": "futures_cme", "base": 3658.03, "crypto": False,
    },
    "BITCOIN": {
        "ticker": "BTC-USD", "mt5_symbol": "BTCUSD", "tv_symbol": "BINANCE:BTCUSDT",
        "ws_stream": "btcusdt@bookTicker", "ws_label": "BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "session_mode": "crypto_24_7", "base": 46425.72, "crypto": True,
    },
    "OIL": {
        "ticker": "CL=F", "mt5_symbol": "USOIL", "tv_symbol": "TVC:USOIL",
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
    "Low": {"atr_mult": 1.8, "rr": 2.5, "conf": 57, "horizon": 2, "pullback": 0.36},
    "Mid": {"atr_mult": 1.5, "rr": 2.0, "conf": 53, "horizon": 1, "pullback": 0.26},
    "High": {"atr_mult": 1.0, "rr": 1.5, "conf": 50, "horizon": 1, "pullback": 0.18},
    "Scalper": {"atr_mult": 0.65, "rr": 1.35, "conf": 55, "horizon": 1, "pullback": 0.14},
}

STRATEGY_NAMES = [
    "EMA Stack + Pullback", "BB Squeeze Breakout", "RSI Mean Reversion",
    "ADX + MACD Trend", "Stoch/CCI Reversal", "Donchian Breakout",
    "Liquidity Sweep + Reclaim", "ATR Compression + Impulse",
    "EMA Ribbon + Wick Rejection", "Scalp Micro-Sweep", "Scalp VWAP/EMA Snap",
]

INDICATOR_COLS = [
    "EMA_Spread", "EMA_200_Dist", "RSI", "MACD_Hist", "BB_PctB",
    "BB_Width", "ADX", "Stoch_K", "CCI", "OBV_Slope", "Pattern_Score",
]

MTF_STRATEGY_SKILLS = [
    "1m–1d Trend Ladder", "1m–1d Candle Sweep Guard",
    "1m–1d Vol Compression", "1m–1d Momentum Confluence",
]

st.set_page_config(
    page_title=f"J.A.T Noir · {APP_VERSION}",
    page_icon="◆",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def fmt_px(val: float, digits: int = 2) -> str:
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
    return {**ev, "idx": idx}


def _fmt_countdown(target_epoch: int, now_epoch: int, prefix: str) -> str:
    rem = max(0, target_epoch - now_epoch)
    h, m_rem = divmod(rem, 3600)
    m, s = divmod(m_rem, 60)
    return f"{prefix} {h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{prefix} {m:02d}:{s:02d}"


def section_label(title: str, meta: str = ""):
    meta_html = f"<span>{meta}</span>" if meta else ""
    st.markdown(f"<div class='n-lbl'><b>{title}</b>{meta_html}</div>", unsafe_allow_html=True)


# --- Sidebar Config ---
st.sidebar.header("Noir Config")
reload_label = st.sidebar.selectbox(
    "Auto Reload",
    list(AUTO_RELOAD_OPTIONS.keys()),
    index=0,  # Default: 30s
    key="auto_reload_selector",
)
reload_secs = AUTO_RELOAD_OPTIONS[reload_label]
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "News Bias",
    [-0.35, 0.0, 0.35],
    index=1,
    format_func=lambda v: "-0.35" if v < 0 else ("+0.35" if v > 0 else "0.00"),
)

# --- Copper Noir Theme ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background: radial-gradient(circle at 50% 0%, #161b24 0%, {N_BG} 62%) !important;
            color: {N_INK}; font-family: 'Inter', sans-serif; font-size: 12.5px;
            font-variant-numeric: tabular-nums;
        }}
        .block-container {{ max-width: 680px; padding: 1.35rem 0.75rem 3.8rem 0.75rem !important; }}
        [data-testid="stElementContainer"] {{ margin-bottom: 0.4rem !important; }}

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
        .n-lbl {{
            display:flex; justify-content:space-between; align-items:center;
            font-family:'JetBrains Mono', monospace; font-size:10px;
            letter-spacing:0.09em; text-transform:uppercase;
            color:{N_MUTED}; margin:0.65rem 0 0.26rem 0;
        }}
        .n-lbl b {{ color:#c7d0dd; font-weight:700; }}

        .n-levels {{
            display:grid; grid-template-columns:repeat(3, minmax(0, 1fr));
            gap:5px; margin:0.15rem 0 0.45rem 0;
        }}
        @media (min-width:600px) {{ .n-levels {{ grid-template-columns:repeat(6, minmax(0, 1fr)); }} }}
        .n-cell {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:8px;
            padding:7px 4px; text-align:center; font-family:'JetBrains Mono', monospace;
        }}
        .n-cell-k {{ font-size:9px; color:{N_MUTED}; }}
        .n-cell-v {{ font-size:11.5px; font-weight:700; margin-top:2px; }}

        .n-train {{ display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:5px; }}
        .n-t-box {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:8px;
            padding:6px 8px; font-family:'JetBrains Mono', monospace; text-align:center;
        }}
        .n-t-k {{ font-size:9px; color:{N_MUTED}; text-transform:uppercase; }}
        .n-t-v {{ font-size:11.5px; font-weight:700; margin-top:2px; }}

        .n-cal {{
            background:{N_SURFACE}; border:1px solid {N_BORDER}; border-radius:10px;
            padding:6px 8px; display:flex; flex-direction:column; gap:4px;
        }}
        .n-cal-row {{
            display:grid; grid-template-columns:44px 52px 1fr auto; gap:8px; align-items:center;
            padding:5px 7px; border-radius:6px; background:{N_SURFACE_2};
            border:1px solid transparent; font-family:'JetBrains Mono', monospace; font-size:10.5px;
        }}
        .n-cal-row.active {{ border-color:rgba(224,122,95,0.45); background:rgba(224,122,95,0.08); }}
        .n-cal-ev {{ color:{N_INK}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
        .n-imp {{ font-size:9.5px; font-weight:700; padding:1px 6px; border-radius:4px; border:1px solid currentColor; }}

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
def fetch_candles(key: str, tf: str) -> pd.DataFrame:
    cfg = ASSETS[key]
    interval, rng, _, _ = TF_CFG[tf]
    rows = []
    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}[tf]
            r = requests.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 240}, timeout=6)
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
        base, cur = cfg["base"], cfg["base"]
        rows = []
        for i in range(240):
            step = math.sin(i / 8.5) * base * 0.0018 + ((i % 7) - 3) * base * 0.00035
            o, c = cur, max(base * 0.7, cur + step)
            rows.append({"Open": o, "High": max(o, c) + base * 0.001, "Low": min(o, c) - base * 0.001, "Close": c, "Vol": 100.0 + (i % 15) * 12.0})
            cur = c

    df_out = pd.DataFrame(rows[-240:])
    digits = cfg["mt5_digits"]
    for col in ("Open", "High", "Low", "Close"):
        df_out[col] = df_out[col].astype(float).round(digits)
    return df_out


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Vol"] = d.get("Vol", 1.0)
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


def study_market_candles(df: pd.DataFrame) -> dict:
    """Refined candle & range-positioning research study."""
    d = df.tail(48).reset_index(drop=True)
    c, o, h, l = d["Close"].to_numpy(float), d["Open"].to_numpy(float), d["High"].to_numpy(float), d["Low"].to_numpy(float)
    atr = max(float(d["ATR"].iloc[-1]), 1e-9)
    atr_prev = max(float(d["ATR"].iloc[max(0, len(d) - 12)]), 1e-9)
    atr_ratio = atr / atr_prev

    hi_24, lo_24 = float(np.max(h[-24:])), float(np.min(l[-24:]))
    pos_pct = float(np.clip((c[-1] - lo_24) / max(hi_24 - lo_24, 1e-9), 0.0, 1.0))

    e9, e21, e50, e200 = float(d["EMA_9"].iloc[-1]), float(d["EMA_21"].iloc[-1]), float(d["EMA_50"].iloc[-1]), float(d["EMA_200"].iloc[-1])
    ribbon_bias = 1 if (c[-1] > e9 > e21 > e50) else (-1 if (c[-1] < e9 < e21 < e50) else 0)
    macro_bias = 1 if c[-1] >= e200 else -1

    # Recent sweep-and-reclaim detection on last 3 bars
    sweep_bias = 0.0
    if l[-1] < np.min(l[-12:-1]) and c[-1] > o[-1]:
        sweep_bias = 0.06
    elif h[-1] > np.max(h[-12:-1]) and c[-1] < o[-1]:
        sweep_bias = -0.06

    ranges = np.maximum(h - l, 1e-9)
    wick_asym = float(np.mean(((np.minimum(o, c) - l) - (h - np.maximum(o, c))) / ranges))
    flips = int(np.sum(np.diff(np.sign(c - o)) != 0))
    chop_index = float(np.clip(flips / max(1, len(d) - 2), 0.0, 1.0))
    loss_guard_
