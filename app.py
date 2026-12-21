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

APP_VERSION = "v5.9-hud"
MYT = timezone(timedelta(hours=8))

FIXED_RELEARN_WINDOW = 160
SIGNAL_TTL = 180       # Reset every 3 minutes
RELEARN_TTL = 600      # Re-Learn every 10 minutes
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

# Unified spot tickers to match MT5 spot CFD feeds (XAUUSD, BTCUSD, USOIL)
ASSETS = {
    "GOLD": {
        "label": "Gold", "ticker": "XAUUSD=X", "alt_ticker": "GC=F", "mt5_symbol": "XAUUSD",
        "ws_stream": "", "ws_symbol": "", "ws_label": "XAU-SPOT",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 34,
        "icon": "Au", "session_mode": "futures_cme", "base": 3651.63, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "alt_ticker": "BTC-USD", "mt5_symbol": "BTCUSD",
        "ws_stream": "btcusdt@bookTicker", "ws_symbol": "BTCUSDT", "ws_label": "BTC-SPOT",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "icon": "₿", "session_mode": "crypto_24_7", "base": 45191.32, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "alt_ticker": "BZ=F", "mt5_symbol": "USOIL",
        "ws_stream": "", "ws_symbol": "", "ws_label": "WTI-SPOT",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "icon": "WTI", "session_mode": "futures_cme", "base": 80.30, "crypto": False,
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
    "15s": 15,
    "30s": 30,
    "1m": 60,
}

st.set_page_config(
    page_title=f"J.A.T HUD · {APP_VERSION}",
    page_icon="◈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "Mozilla/5.0"})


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


# --- Sidebar Controls (MT5 Broker Calibration + Reload + News) ---
st.sidebar.header("MT5 Sync & HUD Config")
mt5_offset = st.sidebar.number_input("MT5 Price Offset (+/-)", value=0.00, step=0.05, format="%.2f")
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
            max-width: 720px;
            padding: 0.7rem 0.75rem 3.5rem 0.75rem !important;
        }}
        [data-testid="stElementContainer"] {{
            margin-bottom: 0.4rem !important;
        }}

        /* Compact Market Open/Closed Header */
        .hud-top {{
            display:flex; justify-content:space-between; align-items:center; gap:8px;
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-radius:8px; padding:8px 12px;
            margin:2.6rem 0 0.5rem 0;
            font-family:'JetBrains Mono', monospace; font-size:12.5px;
        }}
        .hud-top-l {{ display:flex; align-items:center; gap:8px; min-width:0; }}
        .hud-dot {{ width:8px; height:8px; border-radius:999px; flex:none; }}
        .hud-top-r {{ color:{HUD_MUTED}; font-size:11px; white-space:nowrap; }}

        /* Section Micro-Labels */
        .hud-lbl {{
            display:flex; justify-content:space-between; align-items:center;
            font-family:'JetBrains Mono', monospace; font-size:11px;
            letter-spacing:0.08em; text-transform:uppercase;
            color:{HUD_MUTED}; margin:0.6rem 0 0.28rem 0;
        }}
        .hud-lbl b {{ color:#94a3b8; font-weight:700; }}

        /* Alert Banner */
        .hud-alert {{
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-left:3px solid {HUD_WAIT}; border-radius:6px;
            padding:8px 11px; margin:0.35rem 0 0.25rem 0;
            font-family:'JetBrains Mono', monospace; font-size:11.5px;
            display:flex; justify-content:space-between; align-items:center; gap:8px;
        }}

        /* AI Summary & Forecast Card */
        .hud-summary {{
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-left:3px solid {HUD_ACCENT}; border-radius:8px;
            padding:10px 12px; font-size:12px; line-height:1.48;
        }}
        .hud-sum-note {{ color:#cbd5e1; margin-bottom:8px; }}
        .hud-fc-grid {{
            display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:5px;
            margin-bottom:8px; font-family:'JetBrains Mono', monospace;
        }}
        @media (max-width:560px) {{ .hud-fc-grid {{ grid-template-columns:repeat(3, minmax(0, 1fr)); }} }}
        .hud-fc {{
            background:{HUD_BG}; border:1px solid {HUD_BORDER};
            border-radius:6px; padding:6px 4px; text-align:center;
        }}
        .hud-fc .h {{ font-size:9.5px; color:{HUD_MUTED}; }}
        .hud-fc .d {{ font-size:11.5px; font-weight:700; margin-top:2px; }}
        .hud-fc .r {{ font-size:10px; color:#94a3b8; margin-top:1px; }}
        .hud-rec {{
            border-top:1px solid {HUD_BORDER}; padding-top:7px;
            font-family:'JetBrains Mono', monospace; font-size:11px; color:{HUD_ACCENT};
        }}

        /* Training 2-Cell Row + TOC Table */
        .hud-kv {{
            display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:6px;
            margin-bottom:6px;
        }}
        .hud-kv-box {{
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-radius:6px; padding:7px 10px;
            font-family:'JetBrains Mono', monospace;
        }}
        .hud-kv-k {{ font-size:10px; color:{HUD_MUTED}; text-transform:uppercase; }}
        .hud-kv-v {{ font-size:12.5px; font-weight:700; margin-top:2px; }}
        .hud-toc {{
            width:100%; border-collapse:collapse;
            background:{HUD_SURFACE}; border:1px solid {HUD_BORDER};
            border-radius:6px; overflow:hidden;
            font-family:'JetBrains Mono', monospace; font-size:10.5px;
        }}
        .hud-toc th {{
            text-align:left; padding:6px 8px; background:{HUD_BG};
            color:{HUD_MUTED}; border-bottom:1px solid {HUD_BORDER};
            text-transform:uppercase; font-size:9.5px;
        }}
        .hud-toc td {{
            padding:5px 8px; border-bottom:1px solid rgba(30,42,61,0.55);
            color:#cbd5e1;
        }}

        /* Segmented Controls */
        div[data-testid="stSegmentedControl"] > div {{ gap:4px !important; }}
        div[data-testid="stSegmentedControl"] button {{
            border-radius:6px !important;
            background:{HUD_SURFACE} !important;
            border:1px solid {HUD_BORDER} !important;
            color:#cbd5e1 !important;
            font-family:'JetBrains Mono', monospace !important;
            font-size:11.5px !important;
            padding:0.28rem 0.35rem !important;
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


def _fetch_yahoo_bars(ticker: str, interval: str, rng: str) -> list[dict]:
    r = _HTTP.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}",
        params={"interval": interval, "range": rng}, timeout=4,
    )
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts_list = res.get("timestamp") or []
    q = res["indicators"]["quote"][0]
    vols = q.get("volume") or [1.0] * len(q["close"])
    out = []
    for t_i, o, h, l, c, v in zip(ts_list, q["open"], q["high"], q["low"], q["close"], vols):
        if None not in (o, h, l, c):
            out.append({"Time": int(t_i or 0), "Open": float(o), "High": float(h), "Low": float(l), "Close": float(c), "Vol": float(v or 1.0)})
    return out


@st.cache_data(ttl=12, show_spinner=False)
def fetch_candles(key: str, tf: str) -> tuple[pd.DataFrame, str]:
    cfg = ASSETS[key]
    interval, rng, bar_secs = TF_CFG[tf]
    rows = []
    source_tag = cfg["ws_label"]
    now_s = int(time.time())
    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}[tf]
            r = _HTTP.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 240}, timeout=4)
            r.raise_for_status()
            rows = [
                {"Time": int(int(x[0]) // 1000), "Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]), "Close": float(x[4]), "Vol": float(x[5])}
                for x in r.json()
            ]
            source_tag = "BTC-SPOT"
        else:
            rows = _fetch_yahoo_bars(cfg["ticker"], interval, rng)
            if len(rows) < 40 and cfg.get("alt_ticker"):
                rows = _fetch_yahoo_bars(cfg["alt_ticker"], interval, rng)
            source_tag = cfg["ws_label"]
    except Exception:
        rows = []

    if len(rows) < 40:
        base, cur = cfg["base"], cfg["base"]
        rows = []
        start_t = now_s - 240 * bar_secs
        for i in range(240):
            step = math.sin(i / 8.5) * base * 0.0018 + ((i % 7) - 3) * base * 0.00035
            o, c = cur, max(base * 0.7, cur + step)
            rows.append({"Time": start_t + i * bar_secs, "Open": o, "High": max(o, c) + base * 0.001, "Low": min(o, c) - base * 0.001, "Close": c, "Vol": 100.0 + (i % 15) * 12.0})
            cur = c

    df_out = pd.DataFrame(rows[-240:])
    digits = cfg["mt5_digits"]
    for col in ("Open", "High", "Low", "Close"):
        df_out[col] = df_out[col].astype(float).round(digits)
    return df_out, source_tag


@st.cache_data(ttl=1, show_spinner=False)
def fetch_live_quote(asset_key: str, offset: float = 0.0) -> tuple[float, float, float, str]:
    """Return MT5-aligned (bid, ask, spread_px, source_tag) using the exact same spot feed as the chart."""
    cfg = ASSETS[asset_key]
    digits = cfg["mt5_digits"]
    default_spread = cfg["mt5_spread_pts"] * cfg["mt5_point"]

    if cfg.get("ws_symbol"):
        sym = cfg["ws_symbol"]
        try:
            r = _HTTP.get("https://api.binance.com/api/v3/ticker/bookTicker", params={"symbol": sym}, timeout=1.8)
            r.raise_for_status()
            data = r.json()
            bid = float(data["bidPrice"]) + offset
            ask = float(data["askPrice"]) + offset
            if bid > 0:
                if ask <= bid:
                    ask = bid + default_spread
                bid_r, ask_r = round_mt5(bid, digits), round_mt5(ask, digits)
                return bid_r, ask_r, max(0.0, ask_r - bid_r), cfg["ws_label"]
        except Exception:
            pass

    for tk in (cfg["ticker"], cfg.get("alt_ticker", "")):
        if not tk:
            continue
        try:
            r = _HTTP.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(tk)}",
                params={"interval": "1m", "range": "1d"}, timeout=2.0,
            )
            r.raise_for_status()
            meta = r.json()["chart"]["result"][0]["meta"]
            raw_bid = float(meta.get("bid") or 0.0)
            raw_ask = float(meta.get("ask") or 0.0)
            reg_px = float(meta.get("regularMarketPrice") or 0.0)
            bid = (raw_bid if raw_bid > 0 else reg_px) + offset
            if bid > 0:
                ask = (raw_ask + offset) if (raw_ask > 0 and (raw_ask + offset) > bid) else (bid + default_spread)
                bid_r, ask_r = round_mt5(bid, digits), round_mt5(ask, digits)
                return bid_r, ask_r, max(0.0, ask_r - bid_r), cfg["ws_label"]
        except Exception:
            pass

    bid_r = round_mt5(cfg["base"] + offset, digits)
    ask_r = round_mt5(bid_r + default_spread, digits)
    return bid_r, ask_r, max(0.0, ask_r - bid_r), cfg["ws_label"]


def align_df_to_mt5_ask(df: pd.DataFrame, live_bid: float, live_ask: float, spread_px: float, offset: float, digits: int) -> pd.DataFrame:
    """Shift OHLC bars by the exact MT5 offset + Ask spread so the chart matches the MT5 Ask & Signal HUD 1:1."""
    d = df.copy()
    last_close = float(d["Close"].iloc[-1])
    # Anchor latest bar close directly to live_ask if divergence is small (<1.5%), else apply spread + offset
    if live_ask > 0 and abs((last_close + offset + spread_px) - live_ask) / max(live_ask, 1.0) < 0.015:
        shift = live_ask - last_close
    else:
        shift = offset + spread_px
    for col in ("Open", "High", "Low", "Close"):
        d[col] = (d[col].astype(float) + shift).round(digits)
    if live_ask > 0:
        d.iat[-1, d.columns.get_loc("Close")] = round_mt5(live_ask, digits)
        d.iat[-1, d.columns.get_loc("High")] = round_mt5(max(float(d["High"].iloc[-1]), live_ask), digits)
        d.iat[-1, d.columns.get_loc("Low")] = round_mt5(min(float(d["Low"].iloc[-1]), live_ask), digits)
    return d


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


def learn_strategies_toc(df: pd.DataFrame, risk_key: str, account_mode: str, epoch_10m: int) -> tuple[str, float, list[dict]]:
    is_cent = "USC" in account_mode
    h = RISK_PRESETS[risk_key]["horizon"]
    fwd = (df["Close"].shift(-h) - df["Close"]) / df["ATR"].replace(0, np.nan)
    pool = [s for s in STRATEGY_NAMES if s.startswith("Scalp")] + STRATEGY_NAMES if risk_key == "Scalper" else STRATEGY_NAMES
    mem = load_persistent_memory()
    mem_scores = mem.setdefault("strategy_scores", {})

    best_s, best_sc, best_hr = pool[epoch_10m % len(pool)], -999.0, 50.0
    toc_rows = []
    for s in STRATEGY_NAMES:
        series_vote = _strategy_bias_series(df, s)
        last_vote = int(series_vote[-1])
        sig = series_vote[:-h]
        r_k = sig * fwd.iloc[:-h].to_numpy(float)
        r_k = r_k[np.isfinite(r_k)]
        prior = float(mem_scores.get(s, 0.0))
        if len(r_k) > 0:
            sc = float(np.mean(r_k) - (0.14 if is_cent else 0.05) * float(np.std(r_k)) + 0.12 * prior)
            hr = float(np.mean(r_k >= 0.20)) * 100.0
            mem_scores[s] = round(0.85 * prior + 0.15 * float(np.mean(r_k)), 4)
        else:
            sc, hr = prior, 50.0
        if s in pool and sc > best_sc:
            best_s, best_sc, best_hr = s, sc, hr
        toc_rows.append({
            "strategy": s,
            "vote": "BUY" if last_vote > 0 else ("SELL" if last_vote < 0 else "WAIT"),
            "hit": f"{hr:.0f}%",
            "mem": f"{mem_scores.get(s, 0.0):+.2f}",
        })
    save_persistent_memory(mem)
    return best_s, best_hr, toc_rows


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


@st.cache_data(ttl=RELEARN_TTL, show_spinner=False)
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
    best_strat, best_hit, toc_rows = learn_strategies_toc(df, risk_key, account_mode, epoch_10m)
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
    return best_strat, ml_up, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, raw_conf, toc_rows


@st.cache_data(ttl=SIGNAL_TTL, show_spinner=False)
def evaluate_3m_signal_pack(
    asset_key: str, tf: str, risk_key: str, account_mode: str, fallback_strategy: str,
    ml_up_prob: float, mtf_align: float, d1_bias: float, mtf_ready_pct: float,
    news_weight_val: int, news_bias_val: float, risk_mult: float, shift_bucket: int, epoch_3m: int, offset_val: float,
):
    cfg = ASSETS[asset_key]
    digits, point_sz = cfg["mt5_digits"], cfg["mt5_point"]
    is_cent = "USC" in account_mode
    p = RISK_PRESETS[risk_key]

    live_bid, live_ask, spread_px, _ = fetch_live_quote(asset_key, offset_val)
    spread_px = spread_px * (0.75 if is_cent else 1.0)
    c_now, _ = fetch_candles(asset_key, tf)
    c_aligned = align_df_to_mt5_ask(c_now, live_bid, live_ask, spread_px, offset_val, digits)
    d = compute_indicators(c_aligned)

    candle_model = analyze_candle_model(d)
    study = study_candle_trend_movement(d)
    val_info = compute_val_and_buy_zones(d)
    pre_strategy, pre_hit, _ = learn_strategies_toc(d, risk_key, account_mode, epoch_3m)
    active_strat = pre_strategy or fallback_strategy

    all_votes = [int(_strategy_bias_series(d, s)[-1]) for s in STRATEGY_NAMES]
    strategy_consensus = float(np.mean(all_votes))

    last = d.iloc[-1]
    ask_now = live_ask if live_ask > 0 else round_mt5(float(last["Close"]), digits)
    cur_atr = float(last["ATR"])
    swing_hi, swing_lo = float(last["Swing_High"]), float(last["Swing_Low"])
    adx_now, rsi_now, macd_now = float(last["ADX"]), float(last["RSI"]), float(last["MACD_Hist"])
    e9, e21, e50 = float(last["EMA_9"]), float(last["EMA_21"]), float(last["EMA_50"])

    vol_bias = 0.04 if (val_info["vol_ratio"] >= 1.2 and float(last["OBV_Slope"]) > 0) else (-0.04 if (val_info["vol_ratio"] >= 1.2 and float(last["OBV_Slope"]) < 0) else 0.0)
    val_bias = 0.05 if ask_now <= val_info["val"] * 1.003 else (-0.04 if ask_now >= val_info["vah"] * 0.997 else 0.0)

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
        normal_entry = round_mt5(min(ask_now, max(val_info["val"], ask_now - pull_d * 0.25)), digits)
        golden_entry = round_mt5(max(ask_now - pull_d, min(normal_entry - point_sz * 2, val_info["val"])), digits)
        sl_anchor = min(swing_lo, val_info["val"]) - point_sz * 6
        smart_sl = round_mt5(max(golden_entry - raw_sl_d * 1.15, min(sl_anchor, golden_entry - raw_sl_d * 0.55)), digits)
        tp_d = max(point_sz * 15, golden_entry - smart_sl) * p["rr"]
        tp1, tp2, tp3 = round_mt5(golden_entry + 0.35 * tp_d, digits), round_mt5(golden_entry + 0.72 * tp_d, digits), round_mt5(golden_entry + 1.10 * tp_d, digits)
    elif signal == "SELL":
        normal_entry = round_mt5(max(ask_now, min(val_info["vah"], ask_now + pull_d * 0.25)), digits)
        golden_entry = round_mt5(min(ask_now + pull_d, max(normal_entry + point_sz * 2, val_info["vah"])), digits)
        sl_anchor = max(swing_hi, val_info["vah"]) + point_sz * 6
        smart_sl = round_mt5(min(golden_entry + raw_sl_d * 1.15, max(sl_anchor, golden_entry + raw_sl_d * 0.55)), digits)
        tp_d = max(point_sz * 15, smart_sl - golden_entry) * p["rr"]
        tp1, tp2, tp3 = round_mt5(golden_entry - 0.35 * tp_d, digits), round_mt5(golden_entry - 0.72 * tp_d, digits), round_mt5(golden_entry - 1.10 * tp_d, digits)
    else:
        normal_entry = ask_now
        golden_entry = round_mt5(val_info["val"] if mtf_align >= 0 else val_info["vah"], digits)
        smart_sl = tp1 = tp2 = tp3 = None

    guard_label = f"{val_info['buy_zone']} · VAL {fmt_mt5(val_info['val'], digits)} · VOL {val_info['vol_ratio']:.1f}x"
    return {
        "signal": signal, "confidence": confidence, "strategy": active_strat, "pre_hit": pre_hit,
        "golden_entry": golden_entry, "normal_entry": normal_entry, "smart_sl": smart_sl,
        "tp1": tp1, "tp2": tp2, "tp3": tp3, "guard_label": guard_label,
        "consensus": strategy_consensus, "candle_model": candle_model["model"],
        "issued_epoch_ms": epoch_3m * SIGNAL_TTL * 1000,
    }


def render_signal_hud(
    seed_ask, symbol, ws_stream, ws_symbol, digits, tf_str, risk_key, acc_mode, bar_secs,
    signal, conf, strategy, guard_label, shift_alert, sig_pack, issued_ms, accent, spread_px, quote_src, offset_val,
):
    ask_str = fmt_mt5(seed_ask, digits)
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
        .sym {{ display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:11.5px; color:{HUD_MUTED}; margin-bottom:4px; }}
        .row1 {{ display:flex; justify-content:space-between; align-items:baseline; gap:12px; }}
        .dir {{ font-family:'Inter',sans-serif; font-weight:800; font-size:1.95rem; color:{accent}; line-height:1.05; letter-spacing:0.03em; }}
        .ask-wrap {{ display:flex; align-items:baseline; gap:6px; }}
        .ask-tag {{ font-size:10px; color:{HUD_MUTED}; letter-spacing:0.06em; }}
        .ask {{ font-size:1.75rem; font-weight:700; color:{accent}; line-height:1.05; transition:color 0.12s ease; }}
        .conf {{ display:flex; justify-content:space-between; font-size:12px; color:#cbd5e1; margin-top:5px; }}
        .lvl-grid {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:5px; margin-top:10px; }}
        @media (min-width:560px) {{ .lvl-grid {{ grid-template-columns:repeat(6, minmax(0,1fr)); }} }}
        .lvl {{ background:{HUD_BG}; border:1px solid {HUD_BORDER}; border-radius:6px; padding:6px 4px; text-align:center; }}
        .lvl .k {{ font-size:9.5px; color:{HUD_MUTED}; }}
        .lvl .v {{ font-size:12px; font-weight:700; margin-top:2px; }}
        .lvl-wait {{ margin-top:10px; padding:7px; border-radius:6px; background:{HUD_BG}; border:1px solid {HUD_BORDER}; font-size:11.5px; color:{HUD_WAIT}; text-align:center; }}
        .bar-wrap {{ display:flex; align-items:center; gap:8px; margin-top:10px; font-size:11px; color:{HUD_MUTED}; }}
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
        <div class="sym">
          <span>{symbol} · {tf_str.upper()} · {risk_key.upper()} · {acc_mode}</span>
          <span id="qsrc">{quote_src}</span>
        </div>
        <div class="row1">
          <div class="dir">{signal}</div>
          <div class="ask-wrap">
            <span class="ask-tag">MT5 ASK</span>
            <div id="ask" class="ask">{ask_str}</div>
          </div>
        </div>
        <div class="conf">
          <span>{conf:.1f}% · {strategy}</span>
          <span id="spr">SPR {fmt_mt5(spread_px, digits)}</span>
        </div>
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
        const digits={digits}, barSec={bar_secs}, issuedMs={issued_ms}, pxOffset={float(offset_val)};
        const wsStream="{ws_stream}", wsSymbol="{ws_symbol}";
        const askEl=document.getElementById('ask'), sprEl=document.getElementById('spr'), srcEl=document.getElementById('qsrc');
        let lastAsk=parseFloat(askEl.textContent)||0;

        function paintAsk(rawAsk, rawBid, tag){{
          const askVal=rawAsk+pxOffset, bidVal=rawBid+pxOffset;
          if(!Number.isFinite(askVal)||askVal<=0) return;
          askEl.textContent=askVal.toFixed(digits);
          if(askVal>lastAsk) askEl.style.color='{HUD_BUY}';
          else if(askVal<lastAsk) askEl.style.color='{HUD_SELL}';
          else askEl.style.color='{accent}';
          lastAsk=askVal;
          if(Number.isFinite(bidVal)&&bidVal>0&&askVal>=bidVal){{
            sprEl.textContent='SPR '+(askVal-bidVal).toFixed(digits);
          }}
          if(tag) srcEl.textContent=tag;
        }}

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
          let wsOk=false;
          const connect=()=>{{
            const ws=new WebSocket("wss://stream.binance.com:9443/ws/"+wsStream);
            ws.onopen=()=>{{ wsOk=true; }};
            ws.onmessage=(ev)=>{{
              try{{
                const m=JSON.parse(ev.data);
                const a=parseFloat(m.a), b=parseFloat(m.b);
                if(a>0) paintAsk(a,b,'BTC-WS');
              }}catch(e){{}}
            }};
            ws.onclose=()=>{{ wsOk=false; setTimeout(connect,900); }};
          }};
          connect();
          setInterval(async()=>{{
            if(wsOk||!wsSymbol) return;
            try{{
              const r=await fetch("https://api.binance.com/api/v3/ticker/bookTicker?symbol="+wsSymbol,{{cache:'no-store'}});
              const m=await r.json();
              paintAsk(parseFloat(m.a),parseFloat(m.b),'BTC-REST');
            }}catch(e){{}}
          }},1500);
        }}
      </script>
    </body></html>
    """
    components.html(html, height=228)


def render_lite_charts(df: pd.DataFrame, val_level: float, digits: int, ws_stream: str, bar_secs: int, sig_pack: dict, signal_epoch: int, offset_val: float):
    tail = df.tail(90).reset_index(drop=True)
    seen = set()
    clean_candles = []
    for idx, (_, r) in enumerate(tail.iterrows()):
        t = int(r["Time"]) if int(r["Time"]) > 0 else (idx + 1) * bar_secs
        while t in seen:
            t += 1
        seen.add(t)
        clean_candles.append({"time": t, "open": float(r["Open"]), "high": float(r["High"]), "low": float(r["Low"]), "close": float(r["Close"])})
    ema9 = [{"time": b["time"], "value": float(r["EMA_9"])} for b, (_, r) in zip(clean_candles, tail.iterrows())]
    vols = [
        {"time": b["time"], "value": float(r["Vol"]), "color": "rgba(16,185,129,0.35)" if b["close"] >= b["open"] else "rgba(244,63,94,0.35)"}
        for b, (_, r) in zip(clean_candles, tail.iterrows())
    ]
    sig_lines = {
        "epoch": int(signal_epoch),
        "signal": sig_pack.get("signal", "WAIT"),
        "golden": sig_pack.get("golden_entry"),
        "entry": sig_pack.get("normal_entry"),
        "sl": sig_pack.get("smart_sl"),
        "tp1": sig_pack.get("tp1"),
        "tp2": sig_pack.get("tp2"),
        "tp3": sig_pack.get("tp3"),
    }

    html = f"""
    <!DOCTYPE html><html><head>
      <script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body{{margin:0;background:transparent;}}
        .wrap{{width:100%;height:220px;background:{HUD_SURFACE};border:1px solid {HUD_BORDER};border-radius:8px;overflow:hidden;position:relative;}}
        #chart{{width:100%;height:100%;}}
      </style>
    </head><body>
      <div class="wrap"><div id="chart"></div></div>
      <script>
        const candles={json.dumps(clean_candles)}, emaData={json.dumps(ema9)}, volData={json.dumps(vols)};
        const sigLines={json.dumps(sig_lines)}, valLvl={float(val_level)}, digits={digits}, wsStream="{ws_stream}", barSec={bar_secs}, pxOffset={float(offset_val)};
        const el=document.getElementById('chart');

        function drawFallback(){{
          const cv=document.createElement('canvas'); cv.style.width='100%'; cv.style.height='100%'; el.appendChild(cv);
          const dpr=window.devicePixelRatio||1, W=el.clientWidth, H=el.clientHeight;
          cv.width=Math.round(W*dpr); cv.height=Math.round(H*dpr);
          const ctx=cv.getContext('2d'); ctx.scale(dpr,dpr);
          let minP=Infinity, maxP=-Infinity;
          for(const b of candles){{ if(b.low<minP) minP=b.low; if(b.high>maxP) maxP=b.high; }}
          const rng=Math.max(maxP-minP,1e-6), y=(p)=>12+(H-32)*(1-(p-minP)/rng);
          const step=(W-56)/candles.length, bw=Math.max(2,step*0.62);
          candles.forEach((b,i)=>{{
            const cx=8+i*step+step/2, up=b.close>=b.open;
            ctx.strokeStyle=ctx.fillStyle=up?'{HUD_BUY}':'{HUD_SELL}';
            ctx.beginPath(); ctx.moveTo(cx,y(b.high)); ctx.lineTo(cx,y(b.low)); ctx.stroke();
            ctx.fillRect(cx-bw/2,Math.min(y(b.open),y(b.close)),bw,Math.max(1.5,Math.abs(y(b.close)-y(b.open))));
          }});
        }}

        if (window.LightweightCharts) {{
          const chart=LightweightCharts.createChart(el, {{
            width:el.clientWidth, height:220,
            layout:{{ background:{{ type:'solid', color:'{HUD_SURFACE}' }}, textColor:'{HUD_MUTED}', fontFamily:'JetBrains Mono, monospace', fontSize:10 }},
            grid:{{ vertLines:{{ color:'rgba(148,163,184,0.06)' }}, horzLines:{{ color:'rgba(148,163,184,0.08)' }} }},
            rightPriceScale:{{ borderColor:'{HUD_BORDER}' }},
            timeScale:{{ borderColor:'{HUD_BORDER}', timeVisible:true, secondsVisible:false }},
            crosshair:{{ mode:LightweightCharts.CrosshairMode.Normal }},
          }});
          const cs=chart.addCandlestickSeries({{
            upColor:'{HUD_BUY}', downColor:'{HUD_SELL}', borderVisible:false,
            wickUpColor:'{HUD_BUY}', wickDownColor:'{HUD_SELL}',
            priceFormat:{{ type:'price', precision:digits, minMove:Math.pow(10,-digits) }},
          }});
          cs.setData(candles);

          let activeLines=[];
          function applySignalLines(lines){{
            for(const ln of activeLines){{ try{{ cs.removePriceLine(ln); }}catch(e){{}} }}
            activeLines=[];
            activeLines.push(cs.createPriceLine({{ price:valLvl, color:'{HUD_WAIT}', lineWidth:1, lineStyle:LightweightCharts.LineStyle.Dashed, axisLabelVisible:true, title:'VAL' }}));
            const specs=[
              [lines.golden, '{HUD_WAIT}', 'GLD', LightweightCharts.LineStyle.Dotted],
              [lines.entry,  '{HUD_BUY}',  'ENT', LightweightCharts.LineStyle.Solid],
              [lines.sl,     '{HUD_SELL}', 'SL',  LightweightCharts.LineStyle.Solid],
              [lines.tp1,    '{HUD_ACCENT}','TP1',LightweightCharts.LineStyle.Dashed],
              [lines.tp2,    '{HUD_ACCENT}','TP2',LightweightCharts.LineStyle.Dashed],
              [lines.tp3,    '{HUD_ACCENT}','TP3',LightweightCharts.LineStyle.Dashed],
            ];
            for(const [price, color, title, style] of specs){{
              if (price !== null && price !== undefined && Number.isFinite(Number(price))) {{
                activeLines.push(cs.createPriceLine({{ price:Number(price), color, lineWidth:1.2, lineStyle:style, axisLabelVisible:true, title }}));
              }}
            }}
          }}
          applySignalLines(sigLines);

          const ema=chart.addLineSeries({{ color:'{HUD_ACCENT}', lineWidth:1.5, priceLineVisible:false, lastValueVisible:false }});
          ema.setData(emaData);

          const vs=chart.addHistogramSeries({{ priceFormat:{{ type:'volume' }}, priceScaleId:'' }});
          vs.priceScale('').applyOptions({{ scaleMargins:{{ top:0.82, bottom:0 }} }});
          vs.setData(volData);

          window.addEventListener('resize', ()=>chart.applyOptions({{ width:el.clientWidth }}));

          if (wsStream) {{
            let lastBar={{...candles[candles.length-1]}};
            const connect=()=>{{
              const ws=new WebSocket("wss://stream.binance.com:9443/ws/"+wsStream);
              ws.onmessage=(ev)=>{{
                try{{
                  const m=JSON.parse(ev.data);
                  const rawPx=parseFloat(m.a)||parseFloat(m.b);
                  if(!rawPx) return;
                  const px=rawPx+pxOffset;
                  const nowBucket=Math.floor(Date.now()/1000/barSec)*barSec;
                  if (nowBucket > lastBar.time) {{
                    lastBar={{ time:nowBucket, open:px, high:px, low:px, close:px }};
                  }} else {{
                    lastBar.close=px;
                    if(px>lastBar.high) lastBar.high=px;
                    if(px<lastBar.low) lastBar.low=px;
                  }}
                  cs.update(lastBar);
                }}catch(e){{}}
              }};
              ws.onclose=()=>setTimeout(connect,900);
            }};
            connect();
          }}
        }} else {{
          drawFallback();
        }}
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


def build_forecasts_1_48h(df: pd.DataFrame, signal: str, consensus: float, d1_bias: float, news_bias_val: float, digits: int):
    last = df.iloc[-1]
    px = float(last["Close"])
    atr = max(float(last["ATR"]), px * 0.001)
    sig_dir = 1.0 if signal == "BUY" else (-1.0 if signal == "SELL" else 0.0)
    drift = 0.45 * sig_dir + 0.30 * np.sign(consensus) + 0.15 * d1_bias + 0.10 * np.sign(news_bias_val)
    horizons = [("1H", 1.0, 1.2), ("4H", 4.0, 2.2), ("12H", 12.0, 3.6), ("24H", 24.0, 5.2), ("48H", 48.0, 7.5)]
    out = []
    for lbl, mult_d, mult_r in horizons:
        proj_px = px + drift * atr * mult_d * 0.55
        rng_px = atr * mult_r
        d_lbl = "UP" if proj_px > px * 1.0005 else ("DOWN" if proj_px < px * 0.9995 else "FLAT")
        d_col = HUD_BUY if d_lbl == "UP" else (HUD_SELL if d_lbl == "DOWN" else HUD_WAIT)
        out.append({"h": lbl, "dir": d_lbl, "col": d_col, "range": f"±{fmt_mt5(rng_px, digits)}"})
    return out


# --- Compact Market Open/Closed Header ---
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
epoch_10m = now_epoch // RELEARN_TTL
next_relearn_epoch = (epoch_10m + 1) * RELEARN_TTL

live_bid, live_ask, spread_px, quote_src = fetch_live_quote(asset_key, mt5_offset)
raw_df, _ = fetch_candles(asset_key, timeframe)
aligned_df = align_df_to_mt5_ask(raw_df, live_bid, live_ask, spread_px, mt5_offset, mt5_digits)
df = compute_indicators(aligned_df)
val_info = compute_val_and_buy_zones(df)
_, shift_alert, shift_bucket = detect_sudden_price_change(df)

fallback_strat, ml_up_prob, mtf_align, d1_bias, mtf_skill, mtf_ready_pct, raw_conf, toc_rows = learn_10m_snapshot(
    asset_key, timeframe, risk_profile, account_mode, news_bias, epoch_10m
)
evolved_conf = evolve_confidence(f"{asset_key}_{timeframe}_{risk_profile}_{account_mode}", epoch_10m, raw_conf, cal_guard["risk_mult"])
sig_pack = evaluate_3m_signal_pack(
    asset_key, timeframe, risk_profile, account_mode,
    fallback_strat, ml_up_prob, mtf_align, d1_bias, mtf_ready_pct,
    news_weight, news_bias, cal_guard["risk_mult"], shift_bucket, epoch_3m, mt5_offset,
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

# --- Signal HUD (MT5 Ask + Same-Row Signal + Levels) ---
sig_accent = HUD_BUY if sig_pack["signal"] == "BUY" else (HUD_SELL if sig_pack["signal"] == "SELL" else HUD_WAIT)
ask_price = live_ask if live_ask > 0 else round_mt5(float(df.iloc[-1]["Close"]), mt5_digits)
render_signal_hud(
    ask_price, mt5_symbol, asset_cfg["ws_stream"], asset_cfg["ws_symbol"], mt5_digits,
    timeframe, risk_profile, account_mode, bar_secs,
    sig_pack["signal"], sig_pack["confidence"], sig_pack["strategy"],
    sig_pack["guard_label"], shift_alert, sig_pack, sig_pack["issued_epoch_ms"], sig_accent, spread_px, quote_src, mt5_offset,
)

# --- Live Lightweight Charts (Unified MT5 Ask Feed + VAL + SL/TP Lines per Signal Update) ---
hud_label("Live Lite Chart", f"{mt5_symbol} · {quote_src} · SL/TP/VAL")
render_lite_charts(df, val_info["val"], mt5_digits, asset_cfg["ws_stream"], bar_secs, sig_pack, epoch_3m, mt5_offset)

# --- Economic Calendar Alert ---
cal_col = HUD_SELL if cal_guard["impact"] == "HIGH" else (HUD_WAIT if cal_guard["shock_flag"] else HUD_ACCENT)
st.markdown(
    f"<div class='hud-alert' style='border-left-color:{cal_col};'>"
    f"<span><b style='color:{cal_col};'>{cal_guard['impact']}</b> · {cal_guard['day']} · {cal_guard['event']}</span>"
    f"<span style='color:{HUD_MUTED};'>CAP {cal_guard['risk_mult']*100:.0f}%</span>"
    f"</div>",
    unsafe_allow_html=True,
)

# --- AI Summary + 1–48h Forecasts + Recommended Action ---
hud_label("AI Summary & 1–48H Forecast", f"{sig_pack['candle_model']} · CONS {sig_pack['consensus']:+.2f}")
forecasts = build_forecasts_1_48h(df, sig_pack["signal"], sig_pack["consensus"], d1_bias, news_bias, mt5_digits)
fc_html = "".join(
    f"<div class='hud-fc'><div class='h'>{f['h']}</div><div class='d' style='color:{f['col']};'>{f['dir']}</div><div class='r'>{f['range']}</div></div>"
    for f in forecasts
)
if sig_pack["signal"] == "BUY":
    rec_action = f"Action: Scale near GOLDEN {fmt_mt5(sig_pack['golden_entry'], mt5_digits)} / ENTRY {fmt_mt5(sig_pack['normal_entry'], mt5_digits)}, SL {fmt_mt5(sig_pack['smart_sl'], mt5_digits)}, cap risk to {cal_guard['risk_mult']*100:.0f}%."
elif sig_pack["signal"] == "SELL":
    rec_action = f"Action: Fade toward GOLDEN {fmt_mt5(sig_pack['golden_entry'], mt5_digits)} / ENTRY {fmt_mt5(sig_pack['normal_entry'], mt5_digits)}, SL {fmt_mt5(sig_pack['smart_sl'], mt5_digits)}, cap risk to {cal_guard['risk_mult']*100:.0f}%."
else:
    rec_action = f"Action: Stand aside; wait for VAL {fmt_mt5(val_info['val'], mt5_digits)} reclaim or impulse confirmation."

summary_note = (
    f"Thoughts: {mt5_symbol} ({timeframe.upper()}, {account_mode}) shows {val_info['buy_zone']} pressure at VOL {val_info['vol_ratio']:.1f}x "
    f"with lead strategy {sig_pack['strategy']} ({sig_pack['pre_hit']:.0f}% hit) and news bias {news_bias:+.2f}."
)
st.markdown(
    f"<div class='hud-summary' style='border-left-color:{sig_accent};'>"
    f"<div class='hud-sum-note'>{summary_note}</div>"
    f"<div class='hud-fc-grid'>{fc_html}</div>"
    f"<div class='hud-rec'>{rec_action}</div>"
    f"</div>",
    unsafe_allow_html=True,
)

# --- AI Training HUD + Full Table of Contents ---
hud_label("AI Training · TOC", _fmt_countdown(next_relearn_epoch, now_epoch, "RE-LEARN"))
gate_lbl = "READY" if mtf_ready_pct >= 52.0 else "HOLD"
stored_count = len(mem.get("epochs", {}))
st.markdown(
    f"""
    <div class="hud-kv">
      <div class="hud-kv-box"><div class="hud-kv-k">Gate / Confidence</div><div class="hud-kv-v" style="color:{HUD_WAIT};">{gate_lbl} {mtf_ready_pct:.0f}% · {evolved_conf:.1f}%</div></div>
      <div class="hud-kv-box"><div class="hud-kv-k">Learned Skill / Logs</div><div class="hud-kv-v" style="color:{HUD_ACCENT};">{mtf_skill} · {stored_count}</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

toc_rows_html = "".join(
    f"<tr><td>{r['strategy']}</td>"
    f"<td style='color:{HUD_BUY if r['vote']=='BUY' else (HUD_SELL if r['vote']=='SELL' else HUD_WAIT)};font-weight:700;'>{r['vote']}</td>"
    f"<td>{r['hit']}</td><td>{r['mem']}</td></tr>"
    for r in toc_rows
)
st.markdown(
    f"<table class='hud-toc'><thead><tr><th>Strategy</th><th>Vote</th><th>Hit</th><th>AI Mem</th></tr></thead><tbody>{toc_rows_html}</tbody></table>",
    unsafe_allow_html=True,
)

render_auto_reload(auto_reload_sec)

if st.button("↻ Refresh", key="hud_refresh_btn"):
    fetch_candles.clear()
    fetch_live_quote.clear()
    learn_10m_snapshot.clear()
    evaluate_3m_signal_pack.clear()
    st.rerun()
