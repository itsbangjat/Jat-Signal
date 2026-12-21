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

APP_VERSION = "NETRUNNER // v7.5"
MYT = timezone(timedelta(hours=8))

RELEARN_TTL = 600
MEMORY_FILE = Path.home() / ".netrunner_ai_memory.json"

# Cyberpunk 2077 Palette
CP_BG = "#06070c"
CP_PANEL = "#0b0f19"
CP_PANEL_2 = "#101726"
CP_BORDER = "#1f2b42"
CP_YELLOW = "#fcee0a"
CP_CYAN = "#00f0ff"
CP_RED = "#ff003c"
CP_GREEN = "#00ff9f"
CP_TEXT = "#e6edf3"
CP_MUTED = "#6b7c93"

ASSETS = {
    "GOLD": {
        "label": "Gold", "ticker": "XAUUSD=X", "alt_ticker": "GC=F", "mt5_symbol": "XAUUSD",
        "ws_stream": "", "ws_symbol": "", "ws_label": "MT5/SPOT",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 34,
        "session_mode": "futures_cme", "base": 3670.44, "crypto": False,
    },
    "BITCOIN": {
        "label": "Bitcoin", "ticker": "BTC-USD", "alt_ticker": "BTC-USD", "mt5_symbol": "BTCUSD",
        "ws_stream": "btcusdt@bookTicker", "ws_symbol": "BTCUSDT", "ws_label": "MT5/BTC",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 2976,
        "session_mode": "crypto_24_7", "base": 44960.12, "crypto": True,
    },
    "OIL": {
        "label": "Oil", "ticker": "CL=F", "alt_ticker": "BZ=F", "mt5_symbol": "USOIL",
        "ws_stream": "", "ws_symbol": "", "ws_label": "MT5/WTI",
        "mt5_digits": 2, "mt5_point": 0.01, "mt5_spread_pts": 5,
        "session_mode": "futures_cme", "base": 80.84, "crypto": False,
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
    "Low": {"atr_mult": 1.30, "rr": 1.9, "conf": 58, "horizon": 3, "pullback": 0.24},
    "Mid": {"atr_mult": 1.00, "rr": 1.5, "conf": 53, "horizon": 2, "pullback": 0.16},
    "High": {"atr_mult": 0.78, "rr": 1.3, "conf": 50, "horizon": 1, "pullback": 0.11},
    "Scalper": {"atr_mult": 0.56, "rr": 1.2, "conf": 55, "horizon": 1, "pullback": 0.08},
}

INDICATOR_COLS = [
    "EMA_Spread", "EMA_200_Dist", "RSI", "MACD_Hist", "BB_PctB", "BB_Width",
    "ADX", "Stoch_K", "CCI", "OBV_Slope", "Will_R", "ROC", "VWAP_Dist",
    "ATR_Ratio", "Pattern_Score", "Body_Bias",
]

STRATEGIES = [
    "EMA Stack + Pullback", "BB Squeeze Breakout", "RSI Mean Reversion", "ADX + MACD Trend",
    "Stoch/CCI Reversal", "Donchian Breakout", "Liquidity Sweep + Reclaim", "ATR Compression + Impulse",
    "VWAP Snapback", "Williams %R Reversal", "EMA Ribbon + Wick Rejection", "Scalp Micro-Sweep",
]

ECON_EVENTS = [
    {"day": "MON 21 DEC", "event": "PBOC LPR & Holiday Liquidity", "impact": "MED", "cap": 0.90},
    {"day": "TUE 22 DEC", "event": "UK Q3 GDP & US Conf. Board", "impact": "MED", "cap": 0.85},
    {"day": "WED 23 DEC", "event": "US Final Q3 GDP & Core PCE", "impact": "HIGH", "cap": 0.70},
    {"day": "THU 24 DEC", "event": "Christmas Eve Early Close", "impact": "MED-HIGH", "cap": 0.75},
    {"day": "FRI 25 DEC", "event": "Global Holiday Closure", "impact": "HIGH", "cap": 0.60},
]

DEFAULT_SETTINGS = {
    "mt5_offset": 0.0,
    "mt5_bridge_url": "",
    "reload_sec": 15,
    "news_weight": 20,
    "news_bias": 0.0,
    "tick_sens": 1.0,
}

st.set_page_config(page_title=APP_VERSION, page_icon="⚡", layout="centered", initial_sidebar_state="collapsed")

_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "Mozilla/5.0"})


def round_px(val: float, digits: int = 2) -> float:
    return round(float(val), digits)


def fmt_px(val: float, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}"


def _fmt_rem(delta: timedelta) -> str:
    total = max(0, int(delta.total_seconds() // 60))
    d, rem = divmod(total, 1440)
    h, m = divmod(rem, 60)
    return f"{d}D {h:02d}H" if d > 0 else f"{h:02d}H {m:02d}M"


def get_session(mode: str, now_myt: datetime):
    if mode == "crypto_24_7":
        return CP_GREEN, "NET OPEN 24/7", "LIVE"
    wd = now_myt.weekday()
    day0 = now_myt.replace(hour=0, minute=0, second=0, microsecond=0)
    open_t, close_t = day0 + timedelta(hours=7), day0 + timedelta(hours=6)
    if wd == 5 and now_myt >= close_t:
        nxt = day0 + timedelta(days=2, hours=7)
        return CP_YELLOW, f"OFFLINE · MON {nxt.strftime('%H:%M')}", _fmt_rem(nxt - now_myt)
    if wd == 6:
        nxt = day0 + timedelta(days=1, hours=7)
        return CP_YELLOW, f"OFFLINE · MON {nxt.strftime('%H:%M')}", _fmt_rem(nxt - now_myt)
    if (wd == 0 and now_myt < open_t) or (1 <= wd <= 4 and close_t <= now_myt < open_t):
        return CP_YELLOW, f"OFFLINE · {open_t.strftime('%H:%M')}", _fmt_rem(open_t - now_myt)
    nxt = close_t if now_myt < close_t else (day0 + timedelta(days=1, hours=6))
    return CP_GREEN, f"ONLINE · {nxt.strftime('%H:%M')}", _fmt_rem(nxt - now_myt)


def load_memory() -> dict:
    mem = st.session_state.get("nr_ai_mem")
    if isinstance(mem, dict):
        return mem
    base = {
        "settings": dict(DEFAULT_SETTINGS),
        "epochs": {},
        "strategy_scores": {},
        "indicator_weights": {},
        "cycles": 0,
    }
    try:
        if MEMORY_FILE.exists():
            raw = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k in base:
                    if k in raw:
                        base[k] = raw[k]
    except Exception:
        pass
    if not isinstance(base.get("settings"), dict):
        base["settings"] = dict(DEFAULT_SETTINGS)
    else:
        for k, v in DEFAULT_SETTINGS.items():
            base["settings"].setdefault(k, v)
    st.session_state["nr_ai_mem"] = base
    return base


def save_memory(mem: dict) -> None:
    st.session_state["nr_ai_mem"] = mem
    try:
        MEMORY_FILE.write_text(json.dumps(mem), encoding="utf-8")
    except Exception:
        pass


def sync_browser_memory(payload: dict) -> None:
    encoded = json.dumps(payload)
    components.html(
        f"""
        <script>
          (function() {{
            try {{
              const K = "netrunner_ai_mem_v75";
              const prev = JSON.parse(localStorage.getItem(K) || "{{}}");
              const next = Object.assign({{}}, prev, {encoded}, {{ updated_at: Date.now() }});
              localStorage.setItem(K, JSON.stringify(next));
            }} catch (e) {{}}
          }})();
        </script>
        """,
        height=0,
    )


# --- Persistent Sidebar Config ---
mem = load_memory()
saved_cfg = mem["settings"]

st.sidebar.header("CYBERDECK CONFIG")
mt5_offset = st.sidebar.number_input("MT5 Price Offset (+/-)", value=float(saved_cfg["mt5_offset"]), step=0.05, format="%.2f")
mt5_bridge_url = st.sidebar.text_input("MT5 Bridge JSON URL (optional)", value=str(saved_cfg["mt5_bridge_url"]), placeholder="http://127.0.0.1:8765/tick")
reload_sec = st.sidebar.selectbox("Auto-Sync (sec)", [15, 30, 60], index=[15, 30, 60].index(int(saved_cfg["reload_sec"])) if int(saved_cfg["reload_sec"]) in (15, 30, 60) else 0)
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, int(saved_cfg["news_weight"]), 5)
news_bias = st.sidebar.selectbox("Macro Bias", [-0.35, 0.0, 0.35], index=[-0.35, 0.0, 0.35].index(float(saved_cfg["news_bias"])) if float(saved_cfg["news_bias"]) in (-0.35, 0.0, 0.35) else 1)
tick_sens = st.sidebar.slider("Tick Signal Sensitivity", 0.5, 2.0, float(saved_cfg["tick_sens"]), 0.1)

new_settings = {
    "mt5_offset": float(mt5_offset),
    "mt5_bridge_url": str(mt5_bridge_url).strip(),
    "reload_sec": int(reload_sec),
    "news_weight": int(news_weight),
    "news_bias": float(news_bias),
    "tick_sens": float(tick_sens),
}
if new_settings != saved_cfg:
    mem["settings"] = new_settings
    save_memory(mem)
    sync_browser_memory({"settings": new_settings})

if st.sidebar.button("Save Config Now"):
    mem["settings"] = new_settings
    save_memory(mem)
    sync_browser_memory({"settings": new_settings})
    st.sidebar.success("Saved")

# --- Cyberpunk 2077 Framed Theme ---
st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@600;700&family=Share+Tech+Mono&display=swap" rel="stylesheet">
    <style>
      .stApp, [data-testid="stAppViewContainer"] {{
        background:
          radial-gradient(circle at 12% 6%, rgba(0,240,255,0.08), transparent 36%),
          radial-gradient(circle at 88% 10%, rgba(252,238,10,0.07), transparent 32%),
          linear-gradient(180deg, #06070c 0%, #090c16 100%) !important;
        color: {CP_TEXT};
        font-family: 'Share Tech Mono', monospace;
        font-variant-numeric: tabular-nums;
      }}
      .stApp::before {{
        content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 9999;
        background: repeating-linear-gradient(0deg, rgba(0,240,255,0.014) 0px, rgba(0,240,255,0.014) 1px, transparent 1px, transparent 3px);
      }}
      .block-container {{ max-width: 740px; padding: 0.6rem 0.7rem 3.4rem 0.7rem !important; }}
      [data-testid="stElementContainer"] {{ margin-bottom: 0.35rem !important; }}

      .cp-frame {{
        background: {CP_PANEL};
        border: 1px solid {CP_BORDER};
        clip-path: polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 12px 100%, 0 calc(100% - 12px));
        padding: 9px 12px;
        margin-bottom: 0.5rem;
      }}
      .cp-frame-head {{
        display:flex; justify-content:space-between; align-items:center;
        font-family:'Rajdhani', sans-serif; font-weight:700; font-size:0.82rem;
        letter-spacing:0.14em; text-transform:uppercase; color:{CP_CYAN};
        border-bottom:1px solid rgba(0,240,255,0.22); padding-bottom:3px; margin-bottom:7px;
      }}
      .cp-frame-head span {{ font-family:'Share Tech Mono', monospace; font-size:10px; color:{CP_MUTED}; }}

      .cp-top {{
        display:flex; justify-content:space-between; align-items:center; gap:8px;
        background:{CP_PANEL}; border:1px solid {CP_CYAN}; border-left:4px solid {CP_YELLOW};
        clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 14px 100%, 0 calc(100% - 14px));
        padding:8px 13px; margin:2.3rem 0 0.5rem 0;
      }}
      .cp-brand {{ font-family:'Rajdhani',sans-serif; font-weight:700; font-size:1.1rem; letter-spacing:0.12em; color:{CP_YELLOW}; }}
      .cp-sess {{ font-size:11px; display:flex; align-items:center; gap:7px; }}
      .cp-dot {{ width:8px; height:8px; border-radius:999px; }}

      .cp-grid-4 {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:5px; }}
      @media (max-width:560px) {{ .cp-grid-4 {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
      .cp-cell {{ background:{CP_PANEL_2}; border:1px solid {CP_BORDER}; padding:6px 8px; }}
      .cp-cell .k {{ font-size:9px; color:{CP_MUTED}; letter-spacing:0.08em; }}
      .cp-cell .v {{ font-size:12px; font-weight:700; margin-top:2px; }}

      .cp-tbl {{ width:100%; border-collapse:collapse; font-size:10.5px; }}
      .cp-tbl th {{ text-align:left; padding:5px 7px; background:#080c14; color:{CP_YELLOW}; border-bottom:1px solid rgba(252,238,10,0.3); }}
      .cp-tbl td {{ padding:4px 7px; border-bottom:1px solid rgba(31,43,66,0.65); color:#d1d9e6; }}

      div[data-testid="stSegmentedControl"] > div {{ gap:4px !important; }}
      div[data-testid="stSegmentedControl"] button {{
        background:{CP_PANEL} !important; border:1px solid {CP_BORDER} !important;
        color:{CP_TEXT} !important; border-radius:2px !important;
        font-family:'Share Tech Mono',monospace !important; font-size:11.5px !important;
      }}
      div[data-testid="stSegmentedControl"] button[aria-checked="true"],
      div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
      div[data-testid="stSegmentedControl"] button[data-selected="true"] {{
        background:{CP_YELLOW} !important; border-color:{CP_YELLOW} !important;
        color:#06070c !important; font-weight:700 !important;
      }}
      div[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
      div[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
      div[data-testid="stSegmentedControl"] button[data-selected="true"] * {{ color:#06070c !important; }}

      .st-key-cp_refresh {{ position:fixed; bottom:12px; left:12px; z-index:999; width:auto !important; }}
      .st-key-cp_refresh button {{
        background:{CP_PANEL} !important; color:{CP_CYAN} !important;
        border:1px solid {CP_CYAN} !important; border-radius:2px !important;
        font-family:'Share Tech Mono',monospace !important; font-size:11.5px !important;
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
    ts = res.get("timestamp") or []
    q = res["indicators"]["quote"][0]
    vols = q.get("volume") or [1.0] * len(q["close"])
    return [
        {"Time": int(t or 0), "Open": float(o), "High": float(h), "Low": float(l), "Close": float(c), "Vol": float(v or 1.0)}
        for t, o, h, l, c, v in zip(ts, q["open"], q["high"], q["low"], q["close"], vols)
        if None not in (o, h, l, c)
    ]


@st.cache_data(ttl=12, show_spinner=False)
def fetch_candles(asset_key: str, tf: str) -> tuple[pd.DataFrame, str]:
    cfg = ASSETS[asset_key]
    interval, rng, bar_secs = TF_CFG[tf]
    rows = []
    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d"}[tf]
            r = _HTTP.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 240}, timeout=4)
            r.raise_for_status()
            rows = [
                {"Time": int(int(x[0]) // 1000), "Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]), "Close": float(x[4]), "Vol": float(x[5])}
                for x in r.json()
            ]
        else:
            rows = _fetch_yahoo_bars(cfg["ticker"], interval, rng)
            if len(rows) < 50 and cfg.get("alt_ticker"):
                rows = _fetch_yahoo_bars(cfg["alt_ticker"], interval, rng)
    except Exception:
        rows = []

    if len(rows) < 50:
        now_s = int(time.time())
        base, cur = cfg["base"], cfg["base"]
        rows = []
        for i in range(240):
            step = math.sin(i / 8.0) * base * 0.0017 + ((i % 7) - 3) * base * 0.0003
            o, c = cur, max(base * 0.7, cur + step)
            rows.append({"Time": now_s - (240 - i) * bar_secs, "Open": o, "High": max(o, c) + base * 0.0009, "Low": min(o, c) - base * 0.0009, "Close": c, "Vol": 100.0 + (i % 14) * 15.0})
            cur = c

    df = pd.DataFrame(rows[-240:])
    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col].astype(float).round(cfg["mt5_digits"])
    return df, cfg["ws_label"]


@st.cache_data(ttl=1, show_spinner=False)
def fetch_live_quote(asset_key: str, offset: float = 0.0, bridge_url: str = "") -> tuple[float, float, float, str]:
    cfg = ASSETS[asset_key]
    digits = cfg["mt5_digits"]
    d_spr = cfg["mt5_spread_pts"] * cfg["mt5_point"]

    # 1) Exact MT5 Bridge endpoint if configured
    if bridge_url:
        try:
            sep = "&" if "?" in bridge_url else "?"
            r = _HTTP.get(f"{bridge_url}{sep}symbol={quote(cfg['mt5_symbol'])}", timeout=1.2)
            r.raise_for_status()
            m = r.json()
            bid = float(m.get("bid") or 0.0) + offset
            ask = float(m.get("ask") or 0.0) + offset
            if bid > 0:
                ask = ask if ask > bid else bid + d_spr
                return round_px(bid, digits), round_px(ask, digits), max(0.0, ask - bid), "MT5-SRV"
        except Exception:
            pass

    # 2) Same-source crypto bookTicker
    if cfg.get("ws_symbol"):
        try:
            r = _HTTP.get("https://api.binance.com/api/v3/ticker/bookTicker", params={"symbol": cfg["ws_symbol"]}, timeout=1.6)
            r.raise_for_status()
            m = r.json()
            bid, ask = float(m["bidPrice"]) + offset, float(m["askPrice"]) + offset
            if bid > 0:
                ask = ask if ask > bid else bid + d_spr
                return round_px(bid, digits), round_px(ask, digits), max(0.0, ask - bid), cfg["ws_label"]
        except Exception:
            pass

    # 3) Same-source spot feed
    for tk in (cfg["ticker"], cfg.get("alt_ticker", "")):
        if not tk:
            continue
        try:
            r = _HTTP.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(tk)}", params={"interval": "1m", "range": "1d"}, timeout=2.0)
            r.raise_for_status()
            meta = r.json()["chart"]["result"][0]["meta"]
            bid = float(meta.get("bid") or meta.get("regularMarketPrice") or 0.0) + offset
            raw_ask = float(meta.get("ask") or 0.0)
            if bid > 0:
                ask = (raw_ask + offset) if (raw_ask > 0 and (raw_ask + offset) > bid) else (bid + d_spr)
                return round_px(bid, digits), round_px(ask, digits), max(0.0, ask - bid), cfg["ws_label"]
        except Exception:
            pass

    bid = round_px(cfg["base"] + offset, digits)
    ask = round_px(bid + d_spr, digits)
    return bid, ask, d_spr, cfg["ws_label"]


def align_df_to_bid(df: pd.DataFrame, live_bid: float, offset: float, digits: int) -> pd.DataFrame:
    d = df.copy()
    last_c = float(d["Close"].iloc[-1])
    shift = (live_bid - last_c) if (live_bid > 0 and abs((last_c + offset) - live_bid) / max(live_bid, 1.0) < 0.015) else offset
    for col in ("Open", "High", "Low", "Close"):
        d[col] = (d[col].astype(float) + shift).round(digits)
    if live_bid > 0:
        d.iat[-1, d.columns.get_loc("Close")] = round_px(live_bid, digits)
        d.iat[-1, d.columns.get_loc("High")] = round_px(max(float(d["High"].iloc[-1]), live_bid), digits)
        d.iat[-1, d.columns.get_loc("Low")] = round_px(min(float(d["Low"].iloc[-1]), live_bid), digits)
    return d


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, o, h, l = d["Close"], d["Open"], d["High"], d["Low"]
    v = d["Vol"].replace(0, 1.0) if "Vol" in d.columns else pd.Series(1.0, index=d.index)
    sc = c.rolling(3).median().bfill()

    d["EMA_9"] = sc.ewm(span=9, adjust=False).mean()
    d["EMA_21"] = sc.ewm(span=21, adjust=False).mean()
    d["EMA_50"] = sc.ewm(span=50, adjust=False).mean()
    d["EMA_200"] = sc.ewm(span=min(200, max(30, len(d))), adjust=False).mean()
    d["EMA_Spread"] = ((d["EMA_9"] - d["EMA_21"]) / c.replace(0, np.nan)).fillna(0.0)
    d["EMA_200_Dist"] = ((c - d["EMA_200"]) / c.replace(0, np.nan)).fillna(0.0)

    delta = sc.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    d["RSI"] = (100 - (100 / (1 + gain / loss))).fillna(50.0)

    macd = sc.ewm(span=12, adjust=False).mean() - sc.ewm(span=26, adjust=False).mean()
    d["MACD_Hist"] = (macd - macd.ewm(span=9, adjust=False).mean()).fillna(0.0)

    bb_m = sc.rolling(20).mean().bfill()
    bb_s = sc.rolling(20).std().bfill().replace(0, np.nan)
    d["BB_PctB"] = ((sc - (bb_m - 2 * bb_s)) / (4 * bb_s)).clip(0.0, 1.0).fillna(0.5)
    d["BB_Width"] = ((4 * bb_s) / bb_m.replace(0, np.nan)).fillna(0.0)

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.rolling(14).mean().bfill().replace(0, 1e-6)
    d["ATR_Ratio"] = (d["ATR"] / d["ATR"].rolling(40).median().bfill().replace(0, 1e-6)).clip(0.5, 3.0)

    up_m, dn_m = h.diff(), -l.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=d.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=d.index)
    p_di = 100 * p_dm.rolling(14).mean() / d["ATR"]
    m_di = 100 * m_dm.rolling(14).mean() / d["ATR"]
    d["ADX"] = ((100 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)).fillna(0)).rolling(14).mean().fillna(20.0)

    lo14, hi14 = l.rolling(14).min().bfill(), h.rolling(14).max().bfill()
    rng14 = (hi14 - lo14).replace(0, np.nan)
    d["Stoch_K"] = (100 * (c - lo14) / rng14).clip(0, 100).fillna(50.0)
    d["Will_R"] = (-100 * (hi14 - c) / rng14).clip(-100, 0).fillna(-50.0)
    d["ROC"] = (c.pct_change(8) * 100).fillna(0.0)

    tp = (h + l + c) / 3.0
    tp_s = tp.rolling(20).mean().bfill()
    tp_m = (tp - tp_s).abs().rolling(20).mean().bfill().replace(0, np.nan)
    d["CCI"] = ((tp - tp_s) / (0.015 * tp_m)).clip(-250, 250).fillna(0.0)

    vwap = (tp * v).rolling(30).sum() / v.rolling(30).sum().replace(0, np.nan)
    d["VWAP"] = vwap.bfill()
    d["VWAP_Dist"] = ((c - d["VWAP"]) / d["ATR"]).clip(-4, 4).fillna(0.0)

    d["OBV_Slope"] = (np.sign(c.diff().fillna(0)) * v).cumsum().diff(5).fillna(0.0)
    d["Donch_High"] = h.rolling(20).max().bfill()
    d["Donch_Low"] = l.rolling(20).min().bfill()
    d["Swing_High"] = h.rolling(10).max().bfill()
    d["Swing_Low"] = l.rolling(10).min().bfill()

    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    d["Body_Bias"] = ((c - o) / d["ATR"]).clip(-3, 3).fillna(0.0)
    bull_pin = ((c > o) & ((o - l) >= 2 * body) & (body / rng <= 0.35)).astype(float)
    bear_pin = ((c < o) & ((h - o) >= 2 * body) & (body / rng <= 0.35)).astype(float)
    bull_eng = ((c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))).astype(float)
    bear_eng = ((c < o) & (c.shift(1) > o.shift(1)) & (c <= o.shift(1)) & (o >= c.shift(1))).astype(float)
    d["Pattern_Score"] = (bull_pin + bull_eng - bear_pin - bear_eng).fillna(0.0)
    return d


def strategy_votes(df: pd.DataFrame, strat: str) -> np.ndarray:
    c, o, h, l = df["Close"].to_numpy(float), df["Open"].to_numpy(float), df["High"].to_numpy(float), df["Low"].to_numpy(float)
    e9, e21, e50 = df["EMA_9"].to_numpy(float), df["EMA_21"].to_numpy(float), df["EMA_50"].to_numpy(float)
    rsi, macd, adx = df["RSI"].to_numpy(float), df["MACD_Hist"].to_numpy(float), df["ADX"].to_numpy(float)
    sk, cci, wr = df["Stoch_K"].to_numpy(float), df["CCI"].to_numpy(float), df["Will_R"].to_numpy(float)
    bb_p, bb_w = df["BB_PctB"].to_numpy(float), df["BB_Width"].to_numpy(float)
    obv_s, pat, vwap_d = df["OBV_Slope"].to_numpy(float), df["Pattern_Score"].to_numpy(float), df["VWAP_Dist"].to_numpy(float)
    atr = np.maximum(df["ATR"].to_numpy(float), 1e-9)
    bb_med = pd.Series(bb_w).rolling(40).median().bfill().to_numpy(float)
    dh, dl = df["Donch_High"].shift(1).bfill().to_numpy(float), df["Donch_Low"].shift(1).bfill().to_numpy(float)
    sh, sl = df["Swing_High"].shift(1).bfill().to_numpy(float), df["Swing_Low"].shift(1).bfill().to_numpy(float)

    if strat == "EMA Stack + Pullback":
        return np.where((c > e9) & (e9 > e21) & (e21 > e50) & (bb_p <= 0.78), 1, np.where((c < e9) & (e9 < e21) & (e21 < e50) & (bb_p >= 0.22), -1, 0))
    if strat == "BB Squeeze Breakout":
        sq = bb_w < (bb_med * 0.85)
        return np.where(sq & (bb_p >= 0.55) & (obv_s >= 0), 1, np.where(sq & (bb_p <= 0.45) & (obv_s <= 0), -1, 0))
    if strat == "RSI Mean Reversion":
        return np.where((rsi <= 34) & (pat >= 0), 1, np.where((rsi >= 66) & (pat <= 0), -1, 0))
    if strat == "ADX + MACD Trend":
        return np.where((adx >= 20) & (macd > 0) & (e9 >= e21), 1, np.where((adx >= 20) & (macd < 0) & (e9 <= e21), -1, 0))
    if strat == "Stoch/CCI Reversal":
        return np.where((sk <= 26) & (cci <= -80), 1, np.where((sk >= 74) & (cci >= 80), -1, 0))
    if strat == "Donchian Breakout":
        return np.where((c >= dh) & (obv_s >= 0), 1, np.where((c <= dl) & (obv_s <= 0), -1, 0))
    if strat == "Liquidity Sweep + Reclaim":
        return np.where((l < sl) & (c > sl) & (c > o), 1, np.where((h > sh) & (c < sh) & (c < o), -1, 0))
    if strat == "ATR Compression + Impulse":
        body = c - o
        imp = np.abs(body) > 0.85 * atr
        return np.where(imp & (body > 0), 1, np.where(imp & (body < 0), -1, 0))
    if strat == "VWAP Snapback":
        return np.where((vwap_d <= -1.2) & (rsi <= 42), 1, np.where((vwap_d >= 1.2) & (rsi >= 58), -1, 0))
    if strat == "Williams %R Reversal":
        return np.where((wr <= -80) & (c > o), 1, np.where((wr >= -20) & (c < o), -1, 0))
    if strat == "EMA Ribbon + Wick Rejection":
        lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
        return np.where((c > e21) & (lw > atr * 0.4), 1, np.where((c < e21) & (uw > atr * 0.4), -1, 0))
    return np.where((pat > 0) & (sk <= 40), 1, np.where((pat < 0) & (sk >= 60), -1, 0))


def recall_historical_patterns(df: pd.DataFrame, horizon: int = 2, k: int = 9) -> dict:
    win = 6
    feat = np.column_stack([
        df["Body_Bias"].to_numpy(float),
        ((df["EMA_9"] - df["EMA_21"]) / df["ATR"]).clip(-3, 3).to_numpy(float),
        ((df["RSI"] - 50.0) / 25.0).to_numpy(float),
    ])
    closes = df["Close"].to_numpy(float)
    atrs = np.maximum(df["ATR"].to_numpy(float), 1e-6)
    n = len(df)
    if n < win + horizon + 25:
        return {"prob_up": 0.5, "avg_atr_move": 0.0, "matches": 0}
    cur_vec = feat[-win:].ravel()
    dists, moves = [], []
    for i in range(win, n - horizon - 2):
        dists.append(float(np.linalg.norm(cur_vec - feat[i - win:i].ravel())))
        moves.append(float((closes[i + horizon] - closes[i]) / atrs[i]))
    idx = np.argsort(dists)[:k]
    top_moves = np.array([moves[j] for j in idx], dtype=float)
    return {"prob_up": float(np.mean(top_moves > 0.0)), "avg_atr_move": float(np.mean(top_moves)), "matches": int(len(idx))}


def run_self_learning_ai(df: pd.DataFrame, risk_key: str, news_weight: int, news_bias: float, epoch_10m: int) -> dict:
    mem = load_memory()
    h = RISK_PRESETS[risk_key]["horizon"]
    fwd = (df["Close"].shift(-h) - df["Close"]) / df["ATR"].replace(0, np.nan)

    ind_weights = mem.setdefault("indicator_weights", {})
    weighted_votes = []
    for col in INDICATOR_COLS:
        s = df[col].astype(float)
        med = float(s.median())
        mad = float((s - med).abs().median())
        z = np.tanh(((s - med) / (mad * 1.4826 + 1e-9)).clip(-3, 3).to_numpy(float))
        f_arr = fwd.fillna(0.0).to_numpy(float)
        corr = float(np.corrcoef(z[:-h], f_arr[:-h])[0, 1]) if len(df) > 30 else 0.0
        corr = corr if np.isfinite(corr) else 0.0
        prev_w = float(ind_weights.get(col, 0.25))
        new_w = round(float(np.clip(0.80 * prev_w + 0.20 * (abs(corr) + 0.15), 0.10, 1.0)), 4)
        ind_weights[col] = new_w
        weighted_votes.append(new_w * np.sign(corr if abs(corr) > 0.03 else 1.0) * z[-1])
    ind_score = float(np.tanh(sum(weighted_votes) / max(1.0, sum(ind_weights.values()))))

    s_scores = mem.setdefault("strategy_scores", {})
    arena_rows = []
    best_strat, best_sc, best_hr = STRATEGIES[epoch_10m % len(STRATEGIES)], -999.0, 50.0
    all_votes = []
    for st_name in STRATEGIES:
        votes = strategy_votes(df, st_name)
        all_votes.append(int(votes[-1]))
        r_k = votes[:-h] * fwd.iloc[:-h].to_numpy(float)
        r_k = r_k[np.isfinite(r_k)]
        prior = float(s_scores.get(st_name, 0.0))
        if len(r_k) > 0:
            avg_r = float(np.mean(r_k))
            hr = float(np.mean(r_k > 0.15)) * 100.0
            updated = round(0.82 * prior + 0.18 * avg_r, 4)
            s_scores[st_name] = updated
            sc = avg_r + 0.20 * updated
        else:
            hr, sc, updated = 50.0, prior, prior
        if sc > best_sc:
            best_strat, best_sc, best_hr = st_name, sc, hr
        arena_rows.append({
            "strategy": st_name,
            "vote": "BUY" if votes[-1] > 0 else ("SELL" if votes[-1] < 0 else "WAIT"),
            "hit": f"{hr:.0f}%",
            "weight": f"{updated:+.2f}",
        })

    recall = recall_historical_patterns(df, horizon=h, k=9)
    consensus = float(np.mean(all_votes))
    nw = news_weight / 100.0
    prob_up = float(np.clip(
        (1.0 - nw) * (0.50 + 0.26 * ind_score + 0.22 * (recall["prob_up"] - 0.50) * 2.0 + 0.14 * consensus)
        + nw * (0.50 + news_bias),
        0.05, 0.95,
    ))
    mem["cycles"] = int(mem.get("cycles", 0)) + 1
    save_memory(mem)
    return {
        "prob_up": prob_up, "ind_score": ind_score, "consensus": consensus,
        "best_strat": best_strat, "best_hr": best_hr, "recall": recall,
        "arena_rows": arena_rows, "cycles": mem["cycles"],
    }


def render_tick_signal_hud(
    ai: dict, cfg: dict, tf: str, risk_key: str, live_bid: float, spread_px: float,
    qsrc: str, offset_val: float, tick_sens: float, bar_secs: int, df: pd.DataFrame, cap_mult: float,
):
    d = cfg["mt5_digits"]
    p = RISK_PRESETS[risk_key]
    last = df.iloc[-1]
    atr = max(float(last["ATR"]), cfg["mt5_point"] * 10)
    vwap = float(last["VWAP"])
    gate = p["conf"] / 100.0
    prob_up = ai["prob_up"]
    init_sig = "BUY" if prob_up >= gate else ("SELL" if prob_up <= (1.0 - gate) else "WAIT")
    init_conf = prob_up * 100.0 if init_sig == "BUY" else ((1.0 - prob_up) * 100.0 if init_sig == "SELL" else max(prob_up, 1.0 - prob_up) * 100.0)
    accent = CP_GREEN if init_sig == "BUY" else (CP_RED if init_sig == "SELL" else CP_YELLOW)

    pull_d = atr * p["pullback"]
    sl_d = max(cfg["mt5_point"] * 18, atr * p["atr_mult"] * (1.10 if cap_mult < 0.85 else 0.96))

    html = f"""
    <!DOCTYPE html><html><head>
      <link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@700&family=Share+Tech+Mono&display=swap" rel="stylesheet">
      <style>
        body{{margin:0;background:transparent;font-family:'Share Tech Mono',monospace;color:{CP_TEXT};font-variant-numeric:tabular-nums;}}
        .hud{{
          background:{CP_PANEL};border:1px solid {accent};border-left:5px solid {accent};
          clip-path:polygon(0 0,calc(100% - 16px) 0,100% 16px,100% 100%,16px 100%,0 calc(100% - 16px));
          padding:12px 14px;transition:border-color 0.08s;
        }}
        .top{{display:flex;justify-content:space-between;font-size:11px;color:{CP_MUTED};margin-bottom:4px;}}
        .row{{display:flex;justify-content:space-between;align-items:baseline;gap:10px;}}
        .sig{{font-family:'Rajdhani',sans-serif;font-weight:700;font-size:2.35rem;line-height:0.95;color:{accent};letter-spacing:0.06em;}}
        .bid-box{{text-align:right;}}
        .bid-tag{{font-size:9.5px;color:{CP_YELLOW};letter-spacing:0.12em;}}
        .bid{{font-size:1.95rem;font-weight:700;color:{CP_CYAN};line-height:1.0;}}
        .sub{{display:flex;justify-content:space-between;font-size:11.5px;color:#cbd5e1;margin-top:6px;}}
        .lvls{{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:5px;margin-top:10px;}}
        @media (max-width:540px){{.lvls{{grid-template-columns:repeat(3,minmax(0,1fr));}}}}
        .lv{{background:{CP_PANEL_2};border:1px solid {CP_BORDER};padding:6px 4px;text-align:center;}}
        .lv .k{{font-size:9px;color:{CP_MUTED};}}
        .lv .v{{font-size:12px;font-weight:700;margin-top:2px;}}
        .bar-row{{display:flex;align-items:center;gap:8px;margin-top:10px;font-size:10.5px;color:{CP_MUTED};}}
        .track{{flex:1;height:4px;background:#06070c;border:1px solid {CP_BORDER};overflow:hidden;}}
        .fill{{height:100%;width:0%;background:linear-gradient(90deg,{CP_CYAN},{CP_YELLOW});transition:width 0.25s linear;}}
        .foot{{display:flex;justify-content:space-between;border-top:1px solid {CP_BORDER};margin-top:8px;padding-top:6px;font-size:10.5px;color:{CP_MUTED};}}
        .foot b{{color:{CP_YELLOW};}}
      </style>
    </head><body>
      <div id="hud" class="hud">
        <div class="top">
          <span>{cfg['mt5_symbol']} // {tf.upper()} // {risk_key.upper()}</span>
          <span id="qsrc">{qsrc}</span>
        </div>
        <div class="row">
          <div id="sig" class="sig">{init_sig}</div>
          <div class="bid-box">
            <div class="bid-tag">MT5 BID · TICK SIGNAL</div>
            <div id="bid" class="bid">{fmt_px(live_bid, d)}</div>
          </div>
        </div>
        <div class="sub">
          <span id="conf">CONF {init_conf:.1f}% · {ai['best_strat']}</span>
          <span id="spr">SPR {fmt_px(spread_px, d)}</span>
        </div>
        <div class="lvls">
          <div class="lv"><div class="k">GOLDEN</div><div id="gld" class="v" style="color:{CP_YELLOW};">--</div></div>
          <div class="lv"><div class="k">ENTRY</div><div id="ent" class="v" style="color:{CP_GREEN};">--</div></div>
          <div class="lv"><div class="k">SL</div><div id="sl" class="v" style="color:{CP_RED};">--</div></div>
          <div class="lv"><div class="k">TP1</div><div id="tp1" class="v" style="color:{CP_CYAN};">--</div></div>
          <div class="lv"><div class="k">TP2</div><div id="tp2" class="v" style="color:{CP_CYAN};">--</div></div>
          <div class="lv"><div class="k">TP3</div><div id="tp3" class="v" style="color:{CP_CYAN};">--</div></div>
        </div>
        <div class="bar-row">
          <span id="cd">00:00</span>
          <div class="track"><div id="bar" class="fill"></div></div>
          <span id="ticks">TICKS 0</span>
        </div>
        <div class="foot">
          <span>AI CYCLES: {ai['cycles']} · CONS: {ai['consensus']:+.2f}</span>
          <b id="clk">--:--:--</b>
        </div>
      </div>
      <script>
        const digits={d}, barSec={bar_secs}, offset={float(offset_val)}, sens={float(tick_sens)};
        const baseProb={float(ai['prob_up'])}, gate={float(gate)}, atr={float(atr)}, vwap={float(vwap)};
        const pullD={float(pull_d)}, slD={float(sl_d)}, rr={float(p['rr'])};
        const wsStream="{cfg['ws_stream']}", wsSymbol="{cfg['ws_symbol']}", bridgeUrl="{quote(str(mem['settings'].get('mt5_bridge_url','')), safe=':/?&=')}";
        const hudEl=document.getElementById('hud'), sigEl=document.getElementById('sig'), bidEl=document.getElementById('bid');
        const confEl=document.getElementById('conf'), sprEl=document.getElementById('spr'), srcEl=document.getElementById('qsrc'), ticksEl=document.getElementById('ticks');
        let lastBid=parseFloat(bidEl.textContent)||0, tickCount=0;

        function computeTickPlan(bid, ask, tag){{
          if(!Number.isFinite(bid)||bid<=0) return;
          tickCount++;
          const delta=(bid-lastBid)/Math.max(atr,1e-6);
          const vwapBias=(vwap-bid)/Math.max(atr,1e-6);
          const tickShift=Math.tanh((delta*1.8 + vwapBias*0.18)*sens)*0.18;
          const pUp=Math.max(0.05,Math.min(0.95,baseProb+tickShift));
          let sig='WAIT', conf=Math.max(pUp,1-pUp)*100, col='{CP_YELLOW}';
          if(pUp>=gate){{ sig='BUY'; conf=pUp*100; col='{CP_GREEN}'; }}
          else if(pUp<=1-gate){{ sig='SELL'; conf=(1-pUp)*100; col='{CP_RED}'; }}

          bidEl.textContent=bid.toFixed(digits);
          bidEl.style.color=bid>lastBid?'{CP_GREEN}':(bid<lastBid?'{CP_RED}':'{CP_CYAN}');
          lastBid=bid;

          sigEl.textContent=sig; sigEl.style.color=col;
          hudEl.style.borderColor=col; hudEl.style.borderLeftColor=col;
          confEl.textContent='CONF '+conf.toFixed(1)+'% · {ai['best_strat']}';
          if(Number.isFinite(ask)&&ask>=bid) sprEl.textContent='SPR '+(ask-bid).toFixed(digits);
          if(tag) srcEl.textContent=tag;
          ticksEl.textContent='TICKS '+tickCount;

          if(sig==='WAIT'){{
            ['gld','ent','sl','tp1','tp2','tp3'].forEach(id=>document.getElementById(id).textContent='--');
            return;
          }}
          const dir=sig==='BUY'?1:-1;
          const gld=bid - dir*pullD;
          const sl=gld - dir*slD;
          const tpD=slD*rr;
          document.getElementById('gld').textContent=gld.toFixed(digits);
          document.getElementById('ent').textContent=bid.toFixed(digits);
          document.getElementById('sl').textContent=sl.toFixed(digits);
          document.getElementById('tp1').textContent=(gld+dir*0.45*tpD).toFixed(digits);
          document.getElementById('tp2').textContent=(gld+dir*0.85*tpD).toFixed(digits);
          document.getElementById('tp3').textContent=(gld+dir*1.25*tpD).toFixed(digits);
        }}

        computeTickPlan(lastBid, lastBid+{float(spread_px)}, '{qsrc}');
        tickCount=0;

        function clockTick(){{
          const s=Math.floor(Date.now()/1000), el=s%barSec, rem=barSec-el;
          document.getElementById('bar').style.width=Math.min(100,(el/barSec)*100).toFixed(1)+'%';
          const f=(x)=>String(Math.floor(x/60)).padStart(2,'0')+':'+String(x%60).padStart(2,'0');
          document.getElementById('cd').textContent='BAR '+f(rem);
          document.getElementById('clk').textContent=new Date().toLocaleTimeString('en-GB',{{timeZone:'Asia/Kuala_Lumpur',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false}});
        }}
        clockTick(); setInterval(clockTick,1000);

        if(bridgeUrl){{
          setInterval(async()=>{{
            try{{
              const sep=bridgeUrl.includes('?')?'&':'?';
              const r=await fetch(bridgeUrl+sep+'symbol={cfg['mt5_symbol']}',{{cache:'no-store'}});
              const m=await r.json();
              const b=parseFloat(m.bid)+offset, a=parseFloat(m.ask||m.bid)+offset;
              if(b>0) computeTickPlan(b,a,'MT5-SRV');
            }}catch(e){{}}
          }},500);
        }} else if(wsStream){{
          let ok=false;
          const go=()=>{{
            const ws=new WebSocket("wss://stream.binance.com:9443/ws/"+wsStream);
            ws.onopen=()=>{{ok=true;}};
            ws.onmessage=(ev)=>{{ try{{ const m=JSON.parse(ev.data), b=parseFloat(m.b)+offset, a=parseFloat(m.a)+offset; if(b>0) computeTickPlan(b,a,'WS-LIVE'); }}catch(e){{}} }};
            ws.onclose=()=>{{ok=false; setTimeout(go,500);}};
          }};
          go();
          setInterval(async()=>{{
            if(ok||!wsSymbol) return;
            try{{ const r=await fetch("https://api.binance.com/api/v3/ticker/bookTicker?symbol="+wsSymbol,{{cache:'no-store'}}); const m=await r.json(); computeTickPlan(parseFloat(m.bidPrice)+offset,parseFloat(m.askPrice)+offset,'REST-LIVE'); }}catch(e){{}}
          }},1200);
        }}
      </script>
    </body></html>
    """
    components.html(html, height=232)


def render_chart(df: pd.DataFrame, cfg: dict, bar_secs: int, offset_val: float):
    tail = df.tail(90).reset_index(drop=True)
    seen = set()
    bars = []
    for idx, (_, r) in enumerate(tail.iterrows()):
        t = int(r["Time"]) if int(r["Time"]) > 0 else (idx + 1) * bar_secs
        while t in seen:
            t += 1
        seen.add(t)
        bars.append({"time": t, "open": float(r["Open"]), "high": float(r["High"]), "low": float(r["Low"]), "close": float(r["Close"])})
    ema9 = [{"time": b["time"], "value": float(r["EMA_9"])} for b, (_, r) in zip(bars, tail.iterrows())]
    vwap = [{"time": b["time"], "value": float(r["VWAP"])} for b, (_, r) in zip(bars, tail.iterrows())]

    html = f"""
    <!DOCTYPE html><html><head>
      <script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
      <style>body{{margin:0;background:transparent;}} #c{{width:100%;height:220px;background:{CP_PANEL_2};border:1px solid {CP_BORDER};}}</style>
    </head><body><div id="c"></div>
      <script>
        const bars={json.dumps(bars)}, ema9={json.dumps(ema9)}, vwap={json.dumps(vwap)};
        const digits={cfg['mt5_digits']}, wsStream="{cfg['ws_stream']}", barSec={bar_secs}, offset={float(offset_val)};
        const el=document.getElementById('c');
        if(window.LightweightCharts){{
          const chart=LightweightCharts.createChart(el,{{
            width:el.clientWidth,height:220,
            layout:{{background:{{type:'solid',color:'{CP_PANEL_2}'}},textColor:'{CP_MUTED}',fontFamily:'Share Tech Mono,monospace',fontSize:10}},
            grid:{{vertLines:{{color:'rgba(0,240,255,0.05)'}},horzLines:{{color:'rgba(0,240,255,0.07)'}}}},
            rightPriceScale:{{borderColor:'{CP_BORDER}'}},timeScale:{{borderColor:'{CP_BORDER}',timeVisible:true,secondsVisible:false}},
          }});
          const cs=chart.addCandlestickSeries({{upColor:'{CP_GREEN}',downColor:'{CP_RED}',borderVisible:false,wickUpColor:'{CP_GREEN}',wickDownColor:'{CP_RED}',priceFormat:{{type:'price',precision:digits,minMove:Math.pow(10,-digits)}}}});
          cs.setData(bars);
          chart.addLineSeries({{color:'{CP_CYAN}',lineWidth:1.4,priceLineVisible:false}}).setData(ema9);
          chart.addLineSeries({{color:'{CP_YELLOW}',lineWidth:1.1,lineStyle:2,priceLineVisible:false}}).setData(vwap);
          window.addEventListener('resize',()=>chart.applyOptions({{width:el.clientWidth}}));
          if(wsStream){{
            let last={{...bars[bars.length-1]}};
            const go=()=>{{
              const ws=new WebSocket("wss://stream.binance.com:9443/ws/"+wsStream);
              ws.onmessage=(ev)=>{{
                try{{
                  const m=JSON.parse(ev.data), raw=parseFloat(m.b);
                  if(!raw) return;
                  const px=raw+offset, bk=Math.floor(Date.now()/1000/barSec)*barSec;
                  if(bk>last.time) last={{time:bk,open:px,high:px,low:px,close:px}};
                  else {{ last.close=px; if(px>last.high) last.high=px; if(px<last.low) last.low=px; }}
                  cs.update(last);
                }}catch(e){{}}
              }};
              ws.onclose=()=>setTimeout(go,500);
            }};
            go();
          }}
        }}
      </script>
    </body></html>
    """
    components.html(html, height=224)


# --- Header Banner (24h, no AM/PM) ---
now_myt = datetime.now(MYT)
now_epoch = int(time.time())
ev = ECON_EVENTS[min(max(0, now_myt.weekday()), len(ECON_EVENTS) - 1)]

active_m = st.session_state.get("nr_market", "GOLD") or "GOLD"
s_col, s_lbl, s_rem = get_session(ASSETS[active_m]["session_mode"], now_myt)
st.markdown(
    f"<div class='cp-top'>"
    f"<div class='cp-brand'>⚡ {APP_VERSION}</div>"
    f"<div class='cp-sess'><span class='cp-dot' style='background:{s_col};'></span><b style='color:{s_col};'>{s_lbl}</b><span style='color:{CP_TEXT};'>{s_rem}</span></div>"
    f"</div>",
    unsafe_allow_html=True,
)

# --- Framed Controls Box ---
st.markdown("<div class='cp-frame'><div class='cp-frame-head'>DECK CONTROLS <span>ASSET · RISK · TF</span></div>", unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    asset_key = st.segmented_control("Market", list(ASSETS.keys()), default="GOLD", key="nr_market", format_func=lambda k: ASSETS[k]["mt5_symbol"], width="stretch", label_visibility="collapsed") or "GOLD"
with c2:
    risk_profile = st.segmented_control("Risk", list(RISK_PRESETS.keys()), default="Mid", key="nr_risk", width="stretch", label_visibility="collapsed") or "Mid"
timeframe = st.segmented_control("TF", TIMEFRAMES, default="1m", key="nr_tf", width="stretch", label_visibility="collapsed") or "1m"
st.markdown("</div>", unsafe_allow_html=True)

cfg = ASSETS[asset_key]
_, _, bar_secs = TF_CFG[timeframe]
epoch_10m = now_epoch // RELEARN_TTL

live_bid, live_ask, spread_px, qsrc = fetch_live_quote(asset_key, mt5_offset, mt5_bridge_url)
raw_df, _ = fetch_candles(asset_key, timeframe)
df = compute_indicators(align_df_to_bid(raw_df, live_bid, mt5_offset, cfg["mt5_digits"]))
ai = run_self_learning_ai(df, risk_profile, news_weight, news_bias, epoch_10m)

# --- Framed Signal HUD Box ---
st.markdown(f"<div class='cp-frame'><div class='cp-frame-head'>SIGNAL HUD <span>{cfg['mt5_symbol']} · {qsrc}</span></div>", unsafe_allow_html=True)
render_tick_signal_hud(ai, cfg, timeframe, risk_profile, live_bid, spread_px, qsrc, mt5_offset, tick_sens, bar_secs, df, ev["cap"])
st.markdown("</div>", unsafe_allow_html=True)

# --- Framed Chart Box ---
st.markdown(f"<div class='cp-frame'><div class='cp-frame-head'>CANDLE FEED <span>EMA9 · VWAP</span></div>", unsafe_allow_html=True)
render_chart(df, cfg, bar_secs, mt5_offset)
st.markdown("</div>", unsafe_allow_html=True)

# --- Framed AI Telemetry Box ---
r_col = CP_GREEN if ai["recall"]["prob_up"] >= 0.55 else (CP_RED if ai["recall"]["prob_up"] <= 0.45 else CP_YELLOW)
st.markdown(
    f"<div class='cp-frame'>"
    f"<div class='cp-frame-head'>NEURAL TELEMETRY <span>{ev['day']} · {ev['event']}</span></div>"
    f"<div class='cp-grid-4'>"
    f"<div class='cp-cell'><div class='k'>PROB UP</div><div class='v' style='color:{CP_CYAN};'>{ai['prob_up']*100:.1f}%</div></div>"
    f"<div class='cp-cell'><div class='k'>LEAD STRAT</div><div class='v' style='color:{CP_YELLOW};'>{ai['best_strat'].split()[0]}</div></div>"
    f"<div class='cp-cell'><div class='k'>RECALL</div><div class='v' style='color:{r_col};'>{ai['recall']['avg_atr_move']:+.2f} ATR</div></div>"
    f"<div class='cp-cell'><div class='k'>CAP</div><div class='v' style='color:{CP_RED if ev['impact']=='HIGH' else CP_GREEN};'>{ev['cap']*100:.0f}%</div></div>"
    f"</div></div>",
    unsafe_allow_html=True,
)

# --- Framed Strategy Arena Box ---
rows_html = "".join(
    f"<tr><td>{r['strategy']}</td>"
    f"<td style='color:{CP_GREEN if r['vote']=='BUY' else (CP_RED if r['vote']=='SELL' else CP_YELLOW)};font-weight:700;'>{r['vote']}</td>"
    f"<td>{r['hit']}</td><td>{r['weight']}</td></tr>"
    for r in ai["arena_rows"]
)
st.markdown(
    f"<div class='cp-frame'><div class='cp-frame-head'>STRATEGY ARENA <span>12 MODELS</span></div>"
    f"<table class='cp-tbl'><thead><tr><th>STRATEGY</th><th>VOTE</th><th>HIT</th><th>WT</th></tr></thead><tbody>{rows_html}</tbody></table></div>",
    unsafe_allow_html=True,
)

components.html(f"<script>setTimeout(()=>window.parent.location.reload(), {int(reload_sec) * 1000});</script>", height=0)

if st.button("↻ SYNC", key="cp_refresh"):
    fetch_candles.clear()
    fetch_live_quote.clear()
    st.rerun()
