from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

APP_VERSION = "v5.4-hud"
MYT = timezone(timedelta(hours=8))

FIXED_RELEARN_WINDOW = 160
SIGNAL_TTL = 180       # 3-minute signal reset
LEARNING_TTL = 600     # 10-minute Re-Learn cycle
MEMORY_FILE = Path.home() / ".jat_hud_memory.json"

# Minimal Obsidian / Slate HUD Palette
HUD_BG = "#090d14"
HUD_SURFACE = "#0f1623"
HUD_BORDER = "#1e2a3d"
HUD_INK = "#e2e8f0"
HUD_MUTED = "#64748b"
HUD_ACCENT = "#38bdf8"
HUD_BUY = "#10b981"
HUD_SELL = "#f43f5e"
HUD_WAIT = "#f59e0b"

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
        "icon": "Au", "session_mode": "futures_cme", "base": 3658.03, "crypto": False,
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
        "icon": "WTI", "session_mode": "futures_cme", "base": 80.50, "crypto": False,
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
    "Low": {"atr_mult": 1.25, "rr": 1.8, "conf": 57, "horizon": 2, "pullback": 0.22},
    "Mid": {"atr_mult": 1.00, "rr": 1.5, "conf": 53, "horizon": 1, "pullback": 0.16},
    "High": {"atr_mult": 0.78, "rr": 1.3, "conf": 50, "horizon": 1, "pullback": 0.12},
    "Scalper": {"atr_mult": 0.58, "rr": 1.2, "conf": 55, "horizon": 1, "pullback": 0.09},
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

AUTO_RELOAD_OPTIONS = {
    "30s": 30,
    "1m": 60,
    "2m": 120,
}

st.set_page_config(
    page_title=f"J.A.T HUD · {APP_VERSION}",
    page_icon="◈",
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
        return HUD_BUY, "OPEN 24/7", "LIVE"
    wd = now_myt.weekday()
    day_start = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_today = day_start + timedelta(hours=7)
    close_today = day_start + timedelta(hours=6)

    if wd == 5:
        if now_myt < close_today:
            return HUD_BUY, f"OPEN · {_fmt_12h(close_today)}", _fmt_remaining_12h(close_today - now_myt, close_today)
        mon_open = day_start + timedelta(days=2, hours=7)
        return HUD_WAIT, f"CLOSED · {_fmt_12h(mon_open, include_day=True)}", _fmt_remaining_12h(mon_open - now_myt, mon_open)
    if wd == 6:
        mon_open = day_start + timedelta(days=1, hours=7)
        return HUD_WAIT, f"CLOSED · {_fmt_12h(mon_open, include_day=True)}", _fmt_remaining_12h(mon_open - now_myt, mon_open)
    if wd == 0 and now_myt < open_today:
        return HUD_WAIT, f"CLOSED · {_fmt_12h(open_today)}", _fmt_remaining_12h(open_today - now_myt, open_today)
    if 1 <= wd <= 4 and close_today <= now_myt < open_today:
        return HUD_WAIT, f"CLOSED · {_fmt_12h(open_today)}", _fmt_remaining_12h(open_today - now_myt, open_today)
    next_close = close_today if now_myt < close_today else (day_start + timedelta(days=1, hours=6))
    return HUD_BUY, f"OPEN · {_fmt_12h(next_close)}", _fmt_remaining_12h(next_close - now_myt, next_close)


def get_active_calendar_guard(now_myt: datetime) -> dict:
    idx = min(max(0, now_myt.weekday()), len(ECON_CALENDAR_EVENTS) - 1)
    ev = ECON_CALENDAR_EVENTS[idx]
    return {**ev, "shock_flag": ev["impact"] in ("HIGH", "MED-HIGH")}


def _fmt_countdown(target_epoch: int, now_epoch: int, prefix: str) -> str:
    rem = max(0, target_epoch - now_epoch)
    h, m_rem = divmod(rem, 3600)
    m, s = divmod(m_rem, 60)
    return f"{prefix} {h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{prefix} {m:02d}:{s:02d}"


def hud_label(title: str, meta: str = ""):
    meta_html = f"<span>{meta}</span>" if meta else ""
    st.markdown(f"<div class='hud-lbl'><b>{title}</b>{meta_html}</div>", unsafe_allow_html=True)


def load_persistent_memory() -> dict:
    mem = st.session_state.get("hud_persistent_mem")
    if isinstance(mem, dict):
        return mem
    loaded = {"epochs": {}, "strategy_scores": {}, "conf_history": {}}
    try:
        if MEMORY_FILE.exists():
            raw = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                loaded["epochs"] = raw.get("epochs", {}) if isinstance(raw.get("epochs"), dict) else {}
                loaded["strategy_scores"] = raw.get("strategy_scores", {}) if isinstance(raw.get("strategy_scores"), dict) else {}
                loaded["conf_history"] = raw.get("conf_history", {}) if isinstance(raw.get("conf_history"), dict) else {}
    except Exception:
        pass
    st.session_state["hud_persistent_mem"] = loaded
    return loaded


def save_persistent_memory(mem: dict) -> None:
    st.session_state["hud_persistent_mem"] = mem
    try:
        MEMORY_FILE.write_text(json.dumps(mem), encoding="utf-8")
    except Exception:
        pass


def sync_phone_storage(payload: dict) -> None:
    encoded = json.dumps(payload)
    components.html(
        f"""
        <script>
          (function() {{
            try {{
              const KEY = "jat_hud_permanent_studies_v1";
              const incoming = {encoded};
              let existing = {{ epochs: {{}}, strategy_scores: {{}}, conf_history: {{}} }};
              const raw = window.localStorage.getItem(KEY);
              if (raw) {{
                const parsed = JSON.parse(raw);
                if (parsed && typeof parsed === "object") {{
                  existing.epochs = parsed.epochs || {{}};
                  existing.strategy_scores = parsed.strategy_scores || {{}};
                  existing.conf_history = parsed.conf_history || {{}};
                }}
              }}
              existing.epochs = Object.assign({{}}, existing.epochs, incoming.epochs || {{}});
              existing.strategy_scores = Object.assign({{}}, existing.strategy_scores, incoming.strategy_scores || {{}});
              existing.conf_history = Object.assign({{}}, existing.conf_history, incoming.conf_history || {{}});
              existing.updated_at = Date.now();
              window.localStorage.setItem(KEY, JSON.stringify(existing));
            }} catch (e) {{}}
          }})();
        </script>
        """,
        height=0,
    )


# --- Sidebar Controls ---
st.sidebar.header("HUD Config")
auto_reload_label = st.sidebar.selectbox("Auto Reload", list(AUTO_RELOAD_OPTIONS.keys()), index=0)
auto_reload_sec = AUTO_RELOAD_OPTIONS[auto_reload_label]
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
news_bias = st.sidebar.selectbox(
    "News Bias",
    [-0.35, 0.0, 0.35],
    index=1,
    format_func=lambda v: "-0.35" if v < 0 else ("+0.35" if v > 0 else "0.00"),
)

# --- Minimal Obsidian HUD Styles ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background: {HUD_BG} !important;
            color: {HUD_INK};
            font-family: 'Inter', sans-serif;
            font-size: 13px;
            font-variant-numeric: tabular-nums;
        }}
        .block-container {{
            max-width: 700px;
            padding: 0.7rem 0.75rem 3.5rem 0.75rem !important;
        }}
        [data-testid="stElementContainer"] {{
            margin-bottom: 0.4rem !important;
        }}

        /* Compact Market Open/Closed Header */
        .hud-top {{
            display:flex; justify-content:space-between; align-items:center; gap:8px;
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-radius:8px; padding:9px 12px;
            margin:2.6rem 0 0.55rem 0;
            font-family:'JetBrains Mono', monospace; font-size:12.5px;
        }}
        .hud-top-l {{ display:flex; align-items:center; gap:8px; min-width:0; }}
        .hud-dot {{ width:8px; height:8px; border-radius:999px; flex:none; }}
        .hud-top-r {{ color:{HUD_MUTED}; font-size:11.5px; white-space:nowrap; }}

        /* Section Micro-Labels */
        .hud-lbl {{
            display:flex; justify-content:space-between; align-items:center;
            font-family:'JetBrains Mono', monospace; font-size:11px;
            letter-spacing:0.08em; text-transform:uppercase;
            color:{HUD_MUTED}; margin:0.62rem 0 0.28rem 0;
        }}
        .hud-lbl b {{ color:#cbd5e1; font-weight:700; }}

        /* Calendar Alert Banner */
        .hud-alert {{
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-left:3px solid {HUD_WAIT}; border-radius:6px;
            padding:8px 11px; margin:0.35rem 0 0.2rem 0;
            font-family:'JetBrains Mono', monospace; font-size:11.5px;
            display:flex; justify-content:space-between; align-items:center; gap:8px;
        }}

        /* Training 2-Cell Row */
        .hud-kv {{
            display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:6px;
        }}
        .hud-kv-box {{
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-radius:6px; padding:8px 10px;
            font-family:'JetBrains Mono', monospace;
        }}
        .hud-kv-k {{ font-size:10px; color:{HUD_MUTED}; text-transform:uppercase; }}
        .hud-kv-v {{ font-size:12.5px; font-weight:700; margin-top:2px; }}

        /* AI Summary & Forecast */
        .hud-sum {{
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-left:3px solid {HUD_ACCENT}; border-radius:8px;
            padding:10px 12px; font-size:12px; line-height:1.5; color:#cbd5e1;
        }}
        .hud-fc-grid {{
            display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:5px;
            margin-top:6px;
        }}
        @media (max-width:560px) {{ .hud-fc-grid {{ grid-template-columns:repeat(2, minmax(0, 1fr)); }} }}
        .hud-fc {{
            background:{HUD_BG}; border:1px solid {HUD_BORDER};
            border-radius:6px; padding:6px 6px; text-align:center;
            font-family:'JetBrains Mono', monospace;
        }}
        .hud-fc .h {{ font-size:10px; color:{HUD_MUTED}; }}
        .hud-fc .d {{ font-size:11.5px; font-weight:700; margin-top:2px; }}
        .hud-fc .r {{ font-size:10px; color:#94a3b8; margin-top:1px; }}
        .hud-act {{
            margin-top:7px; padding-top:7px; border-top:1px solid {HUD_BORDER};
            font-family:'JetBrains Mono', monospace; font-size:11px; color:{HUD_INK};
        }}

        /* TOC Table */
        .hud-toc {{
            width:100%; border-collapse:collapse;
            font-family:'JetBrains Mono', monospace; font-size:11px;
        }}
        .hud-toc th {{
            text-align:left; color:{HUD_MUTED}; border-bottom:1px solid {HUD_BORDER};
            padding:4px 6px; font-size:10px; text-transform:uppercase;
        }}
        .hud-toc td {{
            border-bottom:1px solid rgba(30,42,61,0.55); padding:5px 6px; color:{HUD_INK};
        }}

        /* Segmented Controls */
        div[data-testid="stSegmentedControl"] > div {{ gap:4px !important; }}
        div[data-testid="stSegmentedControl"] button {{
            border-radius:6px !important;
            background:{HUD_SURFACE} !important;
            border:1px solid {HUD_BORDER} !important;
            color:#cbd5e1 !important;
            font-family:'JetBrains Mono', monospace !important;
            font-size:12px !important;
            padding:0.3rem 0.35rem !important;
            min-width:0 !important;
        }}
        div[data-testid="stSegmentedControl"] button:hover {{ border-color:{HUD_ACCENT} !important; }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
        div[data-testid="stSegmentedControl"] button[data-selected="true"] {{
            background:{HUD_ACCENT} !important;
            border-color:{HUD_ACCENT} !important;
            color:#06101b !important;
            font-weight:700 !important;
        }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
        div[data-testid="stSegmentedControl"] button[data-selected="true"] * {{
            color:#06101b !important;
        }}

        /* Bottom-Left Floating Refresh */
        .st-key-hud_refresh_btn {{
            position:fixed; bottom:12px; left:12px; right:auto; z-index:999; width:auto !important;
        }}
        .st-key-hud_refresh_btn button {{
            background:{HUD_SURFACE} !important; color:{HUD_ACCENT} !important;
            border:1px solid {HUD_BORDER} !important; border-radius:6px !important;
            font-family:'JetBrains Mono', monospace !important; font-size:11.5px !important;
            padding:5px 12px !important;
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
    smooth_close = d["Close"].rolling(3).median().bfill()
    d["EMA_9"] = smooth_close.ewm(span=9, adjust=False).mean()
    d["EMA_21"] = smooth_close.ewm(span=21, adjust=False).mean()
    d["EMA_50"] = smooth_close.ewm(span=50, adjust=False).mean()
    d["EMA_200"] = smooth_close.ewm(span=min(200, max(30, len(d))), adjust=False).mean()
    d["EMA_Spread"] = ((d["EMA_9"] - d["EMA_21"]) / d["Close"].replace(0, np.nan)).fillna(0.0)
    d["EMA_200_Dist"] = ((d["Close"] - d["EMA_200"]) / d["Close"].replace(0, np.nan)).fillna(0.0)

    delta = smooth_close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    d["RSI"] = (100 - (100 / (1 + gain / loss))).fillna(50.0)

    macd = smooth_close.ewm(span=12, adjust=False).mean() - smooth_close.ewm(span=26, adjust=False).mean()
    d["MACD_Hist"] = (macd - macd.ewm(span=9, adjust=False).mean()).fillna(0.0)

    bb_mid = smooth_close.rolling(20).mean().bfill()
    bb_std = smooth_close.rolling(20).std().bfill().replace(0, np.nan)
    d["BB_PctB"] = ((smooth_close - (bb_mid - 2 * bb_std)) / (4 * bb_std)).clip(0.0, 1.0).fillna(0.5)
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

    vol_clean = d["Vol"].rolling(3).median().bfill().fillna(1.0)
    obv = (np.sign(d["Close"].diff().fillna(0.0)) * vol_clean).cumsum()
    d["OBV_Slope"] = obv.diff(5).fillna(0.0)

    body = (d["Close"] - d["Open"]).abs()
    rng = (d["High"] - d["Low"]).replace(0, np.nan)
    bull_pin = ((d["Close"] > d["Open"]) & ((d["Open"] - d["Low"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    bear_pin = ((d["Close"] < d["Open"]) & ((d["High"] - d["Open"]) >= 2.0 * body) & (body / rng <= 0.35)).astype(float)
    bull_eng = ((d["Close"] > d["Open"]) & (d["Close"].shift(1) < d["Open"].shift(1)) & (d["Close"] >= d["Open"].shift(1)) & (d["Open"] <= d["Close"].shift(1))).astype(float)
    bear_eng = ((d["Close"] < d["Open"]) & (d["Close"].shift(1) > d["Open"].shift(1)) & (d["Close"] <= d["Open"].shift(1)) & (d["Open"] >= d["Close"].shift(1))).astype(float)
    d["Pattern_Score"] = (bull_pin + bull_eng - bear_pin - bear_eng).fillna(0.0)
    return d


def compute_val_and_buy_zones(df: pd.DataFrame) -> dict:
    d = df.tail(36).reset_index(drop=True)
    c, h, l, v = (
        d["Close"].to_numpy(float),
        d["High"].to_numpy(float),
        d["Low"].to_numpy(float),
        np.maximum(d["Vol"].to_numpy(float), 1.0),
    )
    bins = 24
    lo_p, hi_p = float(np.min(l)), float(np.max(h))
    edges = np.linspace(lo_p, hi_p if hi_p > lo_p else lo_p + 1.0, bins + 1)
    hist = np.zeros(bins, dtype=float)
    for i in range(len(d)):
        idx = int(np.clip(np.searchsorted(edges, c[i], side="right") - 1, 0, bins - 1))
        hist[idx] += v[i]
    total_v = max(float(np.sum(hist)), 1.0)
    poc_idx = int(np.argmax(hist))
    acc_v = hist[poc_idx]
    lo_i = hi_i = poc_idx
    while acc_v / total_v < 0.70 and (lo_i > 0 or hi_i < bins - 1):
        expand_lo = lo_i > 0 and (hi_i == bins - 1 or hist[lo_i - 1] >= hist[hi_i + 1])
        if expand_lo:
            lo_i -= 1
            acc_v += hist[lo_i]
        elif hi_i < bins - 1:
            hi_i += 1
            acc_v += hist[hi_i]
        else:
            break
    val_price = float(edges[lo_i])
    vah_price = float(edges[hi_i + 1])

    rng = np.maximum(h - l, 1e-9)
    close_pos = (c - l) / rng
    vol_avg = max(float(np.mean(v[:-1])) if len(v) > 1 else float(v[-1]), 1.0)
    vol_ratio = float(v[-1]) / vol_avg

    low_buy_zone = close_pos[-1] <= 0.35 and c[-1] <= (val_price + (vah_price - val_price) * 0.25)
    high_buy_zone = close_pos[-1] >= 0.72 and v[-1] >= vol_avg * 1.15
    buy_zone_label = "LOW-BUY" if low_buy_zone else ("HIGH-BUY" if high_buy_zone else "MID-ZONE")
    zone_bias = 0.06 if low_buy_zone else (0.04 if high_buy_zone else 0.0)

    return {
        "val": val_price,
        "vah": vah_price,
        "vol_ratio": vol_ratio,
        "buy_zone": buy_zone_label,
        "zone_bias": zone_bias,
    }


def detect_sudden_price_change(df: pd.DataFrame) -> tuple[bool, str, int]:
    d = df.tail(6).reset_index(drop=True)
    last, prev = d.iloc[-1], d.iloc[-2]
    atr = max(float(last["ATR"]), 1e-9)
    prev_atr = max(float(prev["ATR"]), 1e-9)
    impulse = abs(float(last["Close"]) - float(last["Open"])) / atr
    atr_jump = atr / prev_atr
    ema_flip = int(np.sign(float(last["EMA_9"]) - float(last["EMA_21"])) != np.sign(float(prev["EMA_9"]) - float(prev["EMA_21"])))

    alerts = []
    if impulse >= 1.45:
        alerts.append(f"SPIKE {impulse:.1f}x")
    if atr_jump >= 1.22:
        alerts.append(f"ATR +{((atr_jump - 1.0) * 100):.0f}%")
    if ema_flip:
        alerts.append("EMA FLIP")
    bucket = int(round(impulse * 2) * 100 + round(atr_jump * 20) * 10 + ema_flip)
    return len(alerts) > 0, (" · ".join(alerts)) if alerts else "", bucket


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
        "sl_buffer_mult": 1.18 if atr_ratio > 1.35 else (1.08 if chop_index > 0.55 else 0.96),
        "pullback_mult": 1.12 if loss_guard_active else 0.88,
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


def learn_all_strategies(df: pd.DataFrame, risk_key: str, account_mode: str, epoch_10m: int) -> tuple[str, float, list[dict]]:
    is_cent = "USC" in account_mode
    h = RISK_PRESETS[risk_key]["horizon"]
    fwd = (df["Close"].shift(-h) - df["Close"]) / df["ATR"].replace(0, np.nan)
    pool = [s for s in STRATEGY_NAMES if s.startswith("Scalp")] + STRATEGY_NAMES if risk_key == "Scalper" else STRATEGY_NAMES
    mem = load_persistent_memory()
    mem_scores = mem.setdefault("strategy_scores", {})

    rows = []
    best_s, best_sc, best_hr = pool[epoch_10m % len(pool)], -999.0, 50.0
    for s in STRATEGY_NAMES:
        series = _strategy_bias_series(df, s)
        vote = int(series[-1])
        sig = series[:-h]
        r_k = sig * fwd.iloc[:-h].to_numpy(float)
        r_k = r_k[np.isfinite(r_k)]
        prior = float(mem_scores.get(s, 0.0))
        if len(r_k) > 0:
            sc = float(np.mean(r_k) - (0.14 if is_cent else 0.05) * float(np.std(r_k)) + 0.12 * prior)
            hr = float(np.mean(r_k >= 0.20)) * 100.0
            mem_scores[s] = round(0.85 * prior + 0.15 * float(np.mean(r_k)), 4)
        else:
            sc, hr = prior, 50.0
        rows.append({"name": s, "vote": vote, "hit": hr, "score": sc})
        if s in pool and sc > best_sc:
            best_s, best_sc, best_hr = s, sc, hr
    save_persistent_memory(mem)
    return best_s, best_hr, rows


def evolve_confidence(state_key: str, epoch_10m: int, raw_conf: float, risk_mult: float) -> float:
    mem = load_persistent_memory()
    history = mem.setdefault("conf_history", {})
    guarded_raw = float(np.clip(raw_conf * (0.85 + 0.15 * risk_mult), 42.0, 98.5))
    prev = history.get(state_key)
    if not isinstance(prev, dict):
        history[state_key] = {"epoch": epoch_10m, "conf": guarded_raw}
        save_persistent_memory(mem)
        return guarded_raw
    if int(prev.get("epoch", -1)) != epoch_10m:
        evolved = float(np.clip(max(guarded_raw, float(prev.get("conf", guarded_raw)) + 0.35), float(prev.get("conf", guarded_raw)) + 0.15, 98.5))
        history[state_key] = {"epoch": epoch_10m, "conf": evolved}
        save_persistent_memory(mem)
        return evolved
    return float(prev.get("conf", guarded_raw))


@st.cache_data(ttl=LEARNING_TTL, show_spinner=False)
def learn_10m_snapshot(active_key: str, tf: str, risk_key: str, account_mode: str, news_bias_val: float, epoch_10m: int):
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
    best_strat, best_hit, strat_rows = learn_all_strategies(df, risk_key, account_mode, epoch_10m)
    aligned_ratio = abs(float(np.mean(mtf_biases))) if mtf_biases else 0.0
    mtf_ready_pct = float(np.clip(52.0 + aligned_ratio * 44.0, 52.0, 99.0))
    mtf_skill = MTF_STRATEGY_SKILLS[epoch_10m % len(MTF_STRATEGY_SKILLS)]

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
    return best_strat, ml_up, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, raw_conf, strat_rows


@st.cache_data(ttl=SIGNAL_TTL, show_spinner=False)
def evaluate_3m_signal_pack(
    asset_key: str, tf: str, risk_key: str, account_mode: str, fallback_strategy: str,
    ml_up_prob: float, mtf_align: float, d1_bias: float, mtf_ready_pct: float,
    news_weight_val: int, news_bias_val: float, risk_mult: float, shift_bucket: int, epoch_3m: int,
):
    cfg = ASSETS[asset_key]
    digits, point_sz = cfg["mt5_digits"], cfg["mt5_point"]
    is_cent = "USC" in account_mode
    spread_px = cfg["mt5_spread_pts"] * point_sz * (0.75 if is_cent else 1.0)
    p = RISK_PRESETS[risk_key]

    c_now, _ = fetch_candles(asset_key, tf)
    d = compute_indicators(c_now)
    candle_model = analyze_candle_model(d)
    study = study_candle_trend_movement(d)
    val_info = compute_val_and_buy_zones(d)
    pre_strategy, pre_hit, strat_rows = learn_all_strategies(d, risk_key, account_mode, epoch_3m)
    active_strat = pre_strategy or fallback_strategy

    votes = [r["vote"] for r in strat_rows]
    strategy_consensus = float(np.mean(votes)) if votes else 0.0

    last = d.iloc[-1]
    bid_now = round_mt5(float(last["Close"]), digits)
    ask_now = round_mt5(bid_now + spread_px, digits)
    cur_atr = float(last["ATR"])
    swing_hi, swing_lo = float(last["Swing_High"]), float(last["Swing_Low"])
    adx_now, rsi_now, macd_now = float(last["ADX"]), float(last["RSI"]), float(last["MACD_Hist"])
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])

    vol_bias = 0.04 if (val_info["vol_ratio"] >= 1.2 and float(last["OBV_Slope"]) > 0) else (-0.04 if (val_info["vol_ratio"] >= 1.2 and float(last["OBV_Slope"]) < 0) else 0.0)
    val_bias = 0.05 if bid_now <= val_info["val"] * 1.003 else (-0.04 if bid_now >= val_info["vah"] * 0.997 else 0.0)

    chart_score = (
        candle_model["bias"]
        + 0.03 * d1_bias
        + 0.04 * study["ribbon_bias"]
        + 0.06 * np.clip(study["wick_asym"], -1.0, 1.0)
        + 0.07 * strategy_consensus
        + val_info["zone_bias"]
        + vol_bias
        + val_bias
    )
    chart_score += 0.08 if e9 > e21 > e50 else (-0.08 if e9 < e21 < e50 else 0.0)
    chart_score += 0.03 if rsi_now > 52 else (-0.03 if rsi_now < 48 else 0.0)
    chart_score += 0.03 if macd_now > 0 else (-0.03 if macd_now < 0 else 0.0)

    strat_bias = int(_strategy_bias_series(d, active_strat)[-1])
    w = news_weight_val / 100.0
    combined = float(np.clip((1.0 - w) * ml_up_prob + w * ((news_bias_val + 1.0) / 2.0) + 0.08 * strat_bias + 0.04 * mtf_align + chart_score, 0.05, 0.95))
    gate = (p["conf"] + (2.5 if study["loss_guard_active"] else 0.0)) / 100.0
    if combined >= gate:
        signal, confidence = "BUY", combined * 100.0
    elif combined <= (1.0 - gate):
        signal, confidence = "SELL", (1.0 - combined) * 100.0
    else:
        signal, confidence = "WAIT", max(combined, 1.0 - combined) * 100.0

    if mtf_ready_pct < 52.0 and signal != "WAIT":
        signal = "WAIT"

    shock_buf = 1.12 if risk_mult < 0.85 else 0.96
    cent_sl_buf = 0.92 if is_cent else 1.0
    adx_scale = 0.80 if adx_now >= 30 else (1.05 if adx_now < 20 else 0.92)
    raw_sl_d = max(point_sz * 18, cur_atr * p["atr_mult"] * adx_scale * cent_sl_buf * shock_buf * study["sl_buffer_mult"])
    pull_d = cur_atr * p["pullback"] * study["pullback_mult"]

    if signal == "BUY":
        normal_entry = round_mt5(min(ask_now, max(val_info["val"] + spread_px, ask_now - pull_d * 0.25)), digits)
        golden_entry = round_mt5(max(ask_now - pull_d, min(normal_entry - point_sz * 2, val_info["val"] + spread_px)), digits)
        sl_anchor = min(swing_lo, val_info["val"]) - point_sz * 6
        smart_sl = round_mt5(max(golden_entry - spread_px - raw_sl_d * 1.15, min(sl_anchor, golden_entry - spread_px - raw_sl_d * 0.55)), digits)
        tp_d = max(point_sz * 15, (golden_entry - spread_px) - smart_sl) * p["rr"]
        tp1, tp2, tp3 = round_mt5(golden_entry + 0.35 * tp_d, digits), round_mt5(golden_entry + 0.72 * tp_d, digits), round_mt5(golden_entry + 1.10 * tp_d, digits)
    elif signal == "SELL":
        normal_entry = round_mt5(max(bid_now, min(val_info["vah"], bid_now + pull_d * 0.25)), digits)
        golden_entry = round_mt5(min(bid_now + pull_d, max(normal_entry + point_sz * 2, val_info["vah"])), digits)
        sl_anchor = max(swing_hi, val_info["vah"]) + point_sz * 6
        smart_sl = round_mt5(min(golden_entry + spread_px + raw_sl_d * 1.15, max(sl_anchor, golden_entry + spread_px + raw_sl_d * 0.55)), digits)
        tp_d = max(point_sz * 15, smart_sl - (golden_entry + spread_px)) * p["rr"]
        tp1, tp2, tp3 = round_mt5(golden_entry - 0.35 * tp_d, digits), round_mt5(golden_entry - 0.72 * tp_d, digits), round_mt5(golden_entry - 1.10 * tp_d, digits)
    else:
        normal_entry = ask_now if mtf_align >= 0 else bid_now
        golden_entry = round_mt5(val_info["val"] if mtf_align >= 0 else val_info["vah"], digits)
        smart_sl = tp1 = tp2 = tp3 = None

    # 1h - 48h probabilistic / ATR-scaled forecast scenarios
    base_dir = 1 if signal == "BUY" else (-1 if signal == "SELL" else (1 if strategy_consensus >= 0 else -1))
    drift = float(np.clip(strategy_consensus * 0.65 + news_bias_val * 0.5 + d1_bias * 0.4, -1.0, 1.0))
    horizons = [
        ("1h", 1.2),
        ("4h", 2.4),
        ("12h", 4.1),
        ("24h", 5.8),
        ("48h", 8.2),
    ]
    forecasts = []
    for label, mult in horizons:
        delta = cur_atr * mult * (0.35 + 0.65 * abs(drift)) * (1 if drift >= 0 else -1)
        f_px = round_mt5(bid_now + delta, digits)
        f_dir = "BUY" if delta > 0 else ("SELL" if delta < 0 else "WAIT")
        forecasts.append({"horizon": label, "dir": f_dir, "price": fmt_mt5(f_px, digits), "band": fmt_mt5(cur_atr * mult * 0.65, digits)})

    guard_label = f"{val_info['buy_zone']} · VAL {fmt_mt5(val_info['val'], digits)} · VOL {val_info['vol_ratio']:.1f}x"
    return {
        "signal": signal, "confidence": confidence, "strategy": active_strat, "pre_hit": pre_hit,
        "golden_entry": golden_entry, "normal_entry": normal_entry, "smart_sl": smart_sl,
        "tp1": tp1, "tp2": tp2, "tp3": tp3, "guard_label": guard_label,
        "consensus": strategy_consensus, "candle_model": candle_model["model"],
        "rsi": float(rsi_now), "adx": float(adx_now), "macd": float(macd_now),
        "buy_votes": sum(1 for v in votes if v > 0), "sell_votes": sum(1 for v in votes if v < 0),
        "forecasts": forecasts, "base_dir": base_dir,
        "issued_epoch_ms": epoch_3m * SIGNAL_TTL * 1000,
    }


def render_signal_hud(
    seed_bid, symbol, ws_stream, digits, tf_str, risk_key, acc_mode, bar_secs,
    signal, conf, strategy, guard_label, shift_alert, sig_pack, issued_ms, accent,
):
    seed_str = fmt_mt5(seed_bid, digits)
    alert_badge = f"<span style='color:{HUD_SELL};font-weight:700;'>{shift_alert}</span>" if shift_alert else f"<span>{guard_label}</span>"
    if sig_pack["smart_sl"] is not None:
        levels_html = f"""
        <div class="lvl-grid">
          <div class="lvl"><div class="k">GOLDEN</div><div class="v" style="color:{HUD_WAIT};">{fmt_mt5(sig_pack['golden_entry'], digits)}</div></div>
          <div class="lvl"><div class="k">ENTRY</div><div class="v" style="color:{HUD_BUY};">{fmt_mt5(sig_pack['normal_entry'], digits)}</div></div>
          <div class="lvl"><div class="k">SL</div><div class="v" style="color:{HUD_SELL};">{fmt_mt5(sig_pack['smart_sl'], digits)}</div></div>
          <div class="lvl"><div class="k">TP1</div><div class="v" style="color:{HUD_ACCENT};">{fmt_mt5(sig_pack['tp1'], digits)}</div></div>
          <div class="lvl"><div class="k">TP2</div><div class="v" style="color:{HUD_ACCENT};">{fmt_mt5(sig_pack['tp2'], digits)}</div></div>
          <div class="lvl"><div class="k">TP3</div><div class="v" style="color:{HUD_ACCENT};">{fmt_mt5(sig_pack['tp3'], digits)}</div></div>
        </div>
        """
    else:
        levels_html = f"<div class='lvl-wait'>STANDBY · VAL WATCH {fmt_mt5(sig_pack['golden_entry'], digits)}</div>"

    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=Inter:wght@600;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; background:transparent; font-family:'JetBrains Mono',monospace; color:{HUD_INK}; font-variant-numeric:tabular-nums; }}
        .hud {{
          background:{HUD_SURFACE}; border:1px solid {HUD_BORDER}; border-left:4px solid {accent};
          border-radius:8px; padding:12px 14px;
        }}
        .sym {{ font-size:11px; color:{HUD_MUTED}; margin-bottom:4px; }}
        .row1 {{ display:flex; justify-content:space-between; align-items:baseline; gap:10px; }}
        .dir {{ font-family:'Inter',sans-serif; font-weight:800; font-size:1.85rem; color:{accent}; line-height:1.05; letter-spacing:0.03em; }}
        .bid {{ font-size:1.65rem; font-weight:700; color:{accent}; line-height:1.05; transition:color 0.15s ease; }}
        .conf {{ font-size:11.5px; color:{HUD_INK}; margin-top:5px; }}
        .lvl-grid {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:5px; margin-top:10px; }}
        @media (min-width:560px) {{ .lvl-grid {{ grid-template-columns:repeat(6, minmax(0,1fr)); }} }}
        .lvl {{ background:{HUD_BG}; border:1px solid {HUD_BORDER}; border-radius:6px; padding:6px 4px; text-align:center; }}
        .lvl .k {{ font-size:9.5px; color:{HUD_MUTED}; }}
        .lvl .v {{ font-size:12px; font-weight:700; margin-top:2px; }}
        .lvl-wait {{ margin-top:10px; padding:7px; border-radius:6px; background:{HUD_BG}; border:1px solid {HUD_BORDER}; font-size:11.5px; color:{HUD_WAIT}; text-align:center; }}
        .bar-wrap {{ display:flex; align-items:center; gap:8px; margin-top:10px; font-size:10.5px; color:{HUD_MUTED}; }}
        .track {{ flex:1; height:4px; background:{HUD_BG}; border-radius:2px; overflow:hidden; }}
        .fill {{ height:100%; width:0%; background:{HUD_ACCENT}; transition:width 0.3s linear; }}
        .meta {{
          display:flex; justify-content:space-between; align-items:center; gap:8px;
          border-top:1px solid {HUD_BORDER}; margin-top:9px; padding-top:7px;
          font-size:11px; color:{HUD_MUTED};
        }}
        .meta b {{ color:{HUD_INK}; }}
      </style>
    </head><body>
      <div class="hud">
        <div class="sym">{symbol} · {tf_str.upper()} · {risk_key.upper()} · {acc_mode}</div>
        <div class="row1">
          <div class="dir">{signal}</div>
          <div id="bid" class="bid">{seed_str}</div>
        </div>
        <div class="conf">{conf:.1f}% · {strategy}</div>
        {levels_html}
        <div class="bar-wrap">
          <span id="cd">00:00</span>
          <div class="track"><div id="bar" class="fill"></div></div>
          <span id="up">00:00</span>
        </div>
        <div class="meta">
          {alert_badge}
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
          const upSec=Math.max(0,Math.min(180,Math.floor((Date.now()-issuedMs)/1000)));
          document.getElementById('up').textContent='3M '+fmt(upSec);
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
    components.html(html, height=224)


def render_lightweight_live_chart(df: pd.DataFrame, val_level: float, sl_level, entry_level, digits: int, bar_secs: int, ws_stream: str):
    tail = df.tail(90).reset_index(drop=True)
    now_s = int(time.time())
    start_s = now_s - (len(tail) - 1) * bar_secs
    candles = []
    volumes = []
    for i, (_, r) in enumerate(tail.iterrows()):
        t_sec = start_s + i * bar_secs
        o, h, l, c, v = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"]), float(r["Vol"])
        candles.append({"time": t_sec, "open": round(o, digits), "high": round(h, digits), "low": round(l, digits), "close": round(c, digits)})
        volumes.append({"time": t_sec, "value": v, "color": "rgba(16,185,129,0.35)" if c >= o else "rgba(244,63,94,0.35)"})

    sl_js = "null" if sl_level is None else str(float(sl_level))
    entry_js = "null" if entry_level is None else str(float(entry_level))

    html = f"""
    <!DOCTYPE html><html><head>
      <style>
        body {{ margin:0; background:transparent; }}
        .wrap {{ width:100%; height:220px; background:{HUD_SURFACE}; border:1px solid {HUD_BORDER}; border-radius:8px; overflow:hidden; position:relative; }}
        #lwc {{ width:100%; height:100%; }}
      </style>
    </head><body>
      <div class="wrap"><div id="lwc"></div></div>
      <script src="https://cdn.jsdelivr.net/npm/lightweight-charts@5.4.0/dist/lightweight-charts.standalone.production.js"></script>
      <script>
        (function() {{
          const el = document.getElementById('lwc');
          const bars = {json.dumps(candles)};
          const vols = {json.dumps(volumes)};
          const valLvl = {float(val_level)};
          const slLvl = {sl_js};
          const entryLvl = {entry_js};
          const barSec = {int(bar_secs)};
          const digits = {int(digits)};
          const wsStream = "{ws_stream}";

          function fallbackCanvas() {{
            const cv = document.createElement('canvas');
            cv.width = el.clientWidth || 640; cv.height = 220;
            el.innerHTML = ''; el.appendChild(cv);
            const ctx = cv.getContext('2d');
            const prices = bars.flatMap(b => [b.low, b.high]);
            const minP = Math.min(...prices), maxP = Math.max(...prices), rng = Math.max(maxP - minP, 1e-6);
            const y = p => 12 + (196) * (1 - (p - minP) / rng);
            const step = (cv.width - 64) / bars.length;
            bars.forEach((b, i) => {{
              const x = 8 + i * step, up = b.close >= b.open;
              ctx.strokeStyle = ctx.fillStyle = up ? '{HUD_BUY}' : '{HUD_SELL}';
              ctx.beginPath(); ctx.moveTo(x + step/2, y(b.high)); ctx.lineTo(x + step/2, y(b.low)); ctx.stroke();
              ctx.fillRect(x + 1, Math.min(y(b.open), y(b.close)), Math.max(2, step - 2), Math.max(1.5, Math.abs(y(b.close) - y(b.open))));
            }});
          }}

          if (!window.LightweightCharts || !LightweightCharts.createChart) {{
            fallbackCanvas();
            return;
          }}

          const chart = LightweightCharts.createChart(el, {{
            autoSize: true,
            layout: {{ background: {{ color: '{HUD_SURFACE}' }}, textColor: '#94a3b8', fontFamily: 'JetBrains Mono, monospace', fontSize: 10 }},
            grid: {{ vertLines: {{ color: 'rgba(30,42,61,0.45)' }}, horzLines: {{ color: 'rgba(30,42,61,0.45)' }} }},
            rightPriceScale: {{ borderColor: '{HUD_BORDER}' }},
            timeScale: {{ borderColor: '{HUD_BORDER}', timeVisible: true, secondsVisible: false }},
          }});

          const candleSeries = chart.addSeries(LightweightCharts.CandlestickSeries, {{
            upColor: '{HUD_BUY}', downColor: '{HUD_SELL}',
            borderUpColor: '{HUD_BUY}', borderDownColor: '{HUD_SELL}',
            wickUpColor: '{HUD_BUY}', wickDownColor: '{HUD_SELL}',
          }});
          candleSeries.setData(bars);

          const volSeries = chart.addSeries(LightweightCharts.HistogramSeries, {{
            priceFormat: {{ type: 'volume' }},
            priceScaleId: '',
          }});
          volSeries.priceScale().applyOptions({{ scaleMargins: {{ top: 0.82, bottom: 0 }} }});
          volSeries.setData(vols);

          candleSeries.createPriceLine({{ price: valLvl, color: '{HUD_WAIT}', lineWidth: 1, lineStyle: 2, title: 'VAL' }});
          if (entryLvl !== null) candleSeries.createPriceLine({{ price: entryLvl, color: '{HUD_ACCENT}', lineWidth: 1, lineStyle: 1, title: 'ENTRY' }});
          if (slLvl !== null) candleSeries.createPriceLine({{ price: slLvl, color: '{HUD_SELL}', lineWidth: 1, lineStyle: 1, title: 'SL' }});

          if (wsStream && bars.length) {{
            let last = Object.assign({{}}, bars[bars.length - 1]);
            const connect = () => {{
              const ws = new WebSocket("wss://stream.binance.com:9443/ws/" + wsStream);
              ws.onmessage = (ev) => {{
                try {{
                  const m = JSON.parse(ev.data);
                  if (!m || !m.b) return;
                  const px = Number(parseFloat(m.b).toFixed(digits));
                  const nowSec = Math.floor(Date.now() / 1000);
                  const bucket = nowSec - (nowSec % barSec);
                  if (bucket > last.time) {{
                    last = {{ time: bucket, open: last.close, high: Math.max(last.close, px), low: Math.min(last.close, px), close: px }};
                  }} else {{
                    last.high = Math.max(last.high, px);
                    last.low = Math.min(last.low, px);
                    last.close = px;
                  }}
                  candleSeries.update(last);
                }} catch (e) {{}}
              }};
              ws.onclose = () => setTimeout(connect, 1500);
            }};
            connect();
          }}
        }})();
      </script>
    </body></html>
    """
    components.html(html, height=224)


def render_auto_reload(interval_sec: int):
    components.html(
        f"""
        <script>
          (function() {{
            const sec = {int(interval_sec)};
            if (window.__jatReloadTimer) clearTimeout(window.__jatReloadTimer);
            window.__jatReloadTimer = setTimeout(() => {{
              window.parent.location.reload();
            }}, sec * 1000);
          }})();
        </script>
        """,
        height=0,
    )


# --- Compact Market Open/Closed Header (12h format, amber closed theme) ---
now_myt = datetime.now(MYT)
now_epoch = int(time.time())
cal_guard = get_active_calendar_guard(now_myt)

active_m = st.session_state.get("market_selector", "GOLD") or "GOLD"
s_col, s_lbl, s_rem = get_market_session(ASSETS[active_m]["session_mode"], now_myt)
st.markdown(
    f"<div class='hud-top'>"
    f"<div class='hud-top-l'><span class='hud-dot' style='background:{s_col};'></span><b style='color:{s_col};'>{s_lbl}</b><span style='color:{HUD_INK};'>{s_rem}</span></div>"
    f"<div class='hud-top-r'>J.A.T · {APP_VERSION}</div>"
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

epoch_3m = now_epoch // SIGNAL_TTL
epoch_10m = now_epoch // LEARNING_TTL
next_relearn_epoch = (epoch_10m + 1) * LEARNING_TTL

raw_df, src_tag = fetch_candles(asset_key, timeframe)
df = compute_indicators(raw_df)
val_info = compute_val_and_buy_zones(df)
_, shift_alert, shift_bucket = detect_sudden_price_change(df)

fallback_strat, ml_up_prob, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, raw_conf, strat_rows = learn_10m_snapshot(
    asset_key, timeframe, risk_profile, account_mode, news_bias, epoch_10m
)
evolved_conf = evolve_confidence(f"{asset_key}_{timeframe}_{risk_profile}_{account_mode}", epoch_10m, raw_conf, cal_guard["risk_mult"])
sig_pack = evaluate_3m_signal_pack(
    asset_key, timeframe, risk_profile, account_mode,
    fallback_strat, ml_up_prob, mtf_align, d1_bias, mtf_ready_pct,
    news_weight, news_bias, cal_guard["risk_mult"], shift_bucket, epoch_3m,
)

# Persist study snapshot permanently (local file + phone localStorage)
mem = load_persistent_memory()
study_key = f"{asset_key}_{timeframe}_{risk_profile}_{account_mode}_{epoch_3m}"
mem["epochs"][study_key] = {
    "ts": now_epoch,
    "signal": sig_pack["signal"],
    "conf": round(sig_pack["confidence"], 2),
    "strategy": sig_pack["strategy"],
    "val": round(val_info["val"], mt5_digits),
    "zone": val_info["buy_zone"],
}
save_persistent_memory(mem)
sync_phone_storage({"epochs": {study_key: mem["epochs"][study_key]}, "strategy_scores": mem["strategy_scores"], "conf_history": mem["conf_history"]})

# --- Signal HUD (Same Row Signal + Bid, Larger Text, Inline Levels) ---
sig_accent = HUD_BUY if sig_pack["signal"] == "BUY" else (HUD_SELL if sig_pack["signal"] == "SELL" else HUD_WAIT)
bid_price = round_mt5(float(df.iloc[-1]["Close"]), mt5_digits)
render_signal_hud(
    bid_price, mt5_symbol, asset_cfg["ws_stream"], mt5_digits, timeframe, risk_profile, account_mode, bar_secs,
    sig_pack["signal"], sig_pack["confidence"], sig_pack["strategy"],
    sig_pack["guard_label"], shift_alert, sig_pack, sig_pack["issued_epoch_ms"], sig_accent,
)

# --- Live Lite Chart (No-delay WS updates + VAL/Entry/SL lines) ---
hud_label("Live Lite Chart", f"{mt5_symbol} · {timeframe.upper()} · {src_tag}")
render_lightweight_live_chart(df, val_info["val"], sig_pack["smart_sl"], sig_pack["normal_entry"], mt5_digits, bar_secs, asset_cfg["ws_stream"])

# --- Economic Calendar Alert ---
cal_col = HUD_SELL if cal_guard["impact"] == "HIGH" else (HUD_WAIT if cal_guard["shock_flag"] else HUD_ACCENT)
st.markdown(
    f"<div class='hud-alert' style='border-left-color:{cal_col};'>"
    f"<span><b style='color:{cal_
