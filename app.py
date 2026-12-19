from datetime import datetime, timedelta, timezone
import math
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="J.A.T Ai Signal [Beta] · v1.3",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

MYT = timezone(timedelta(hours=8))
FALLBACK_FX = 4.1834

ASSETS = {
    "GOLD": {"label": "Gold", "icon": "🥇", "ticker": "GC=F", "tv": "OANDA:XAUUSD", "pip": 0.1, "base": 2680.0, "crypto": False},
    "BITCOIN": {"label": "Bitcoin", "icon": "₿", "ticker": "BTC-USD", "tv": "BINANCE:BTCUSDT", "pip": 1.0, "base": 94500.0, "crypto": True},
    "OIL": {"label": "Oil", "icon": "🛢️", "ticker": "CL=F", "tv": "TVC:USOIL", "pip": 0.01, "base": 71.4, "crypto": False},
}

TF_CFG = {
    "1m": ("1m", "1d", "1", 60),
    "5m": ("5m", "5d", "5", 300),
    "15m": ("15m", "5d", "15", 900),
    "1h": ("60m", "1mo", "60", 3600),
    "1d": ("1d", "1y", "D", 86400),
}

RISK_CFG = {
    "Low": {"atr_mult": 1.8, "rr": 2.5, "gate": 0.58},
    "Mid": {"atr_mult": 1.5, "rr": 2.0, "gate": 0.54},
    "High": {"atr_mult": 1.0, "rr": 1.5, "gate": 0.51},
}

st.markdown(
    """
    <style>
      .block-container { max-width: 720px; padding-top: 1rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 8px 10px;
      }
      .sig-box {
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 14px;
        padding: 14px 16px;
        text-align: center;
        background: rgba(15, 23, 42, 0.65);
        margin: 8px 0 10px;
      }
      .sig-word { font-size: 2rem; font-weight: 900; letter-spacing: 0.06em; line-height: 1.1; }
      .muted-mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; opacity: 0.8; }
      .order-row {
        display: flex; justify-content: space-between; align-items: center;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px; padding: 8px 12px; margin-bottom: 6px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def session_badge(asset_key: str, now_myt: datetime) -> str:
    if ASSETS[asset_key]["crypto"]:
        return "🟢 24/7 OPEN"
    wd = now_myt.weekday()
    if wd == 6 and now_myt.hour < 7:
        return "🔴 WEEKEND CLOSED"
    if wd == 5 and now_myt.hour >= 6:
        return "🔴 CME WEEKEND"
    if now_myt.hour == 6:
        return "🟡 MAINT. BREAK"
    return "🟢 CME OPEN"


@st.cache_data(ttl=60, show_spinner=False)
def fetch_candles(asset_key: str, tf: str) -> pd.DataFrame:
    cfg = ASSETS[asset_key]
    interval, rng, _, _ = TF_CFG[tf]
    rows = []

    try:
        if cfg["crypto"]:
            b_tf = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", "1d": "1d"}[tf]
            r = requests.get(
                "https://api.binance.com/api/v3/klines",
                params={"symbol": "BTCUSDT", "interval": b_tf, "limit": 140},
                timeout=6,
            )
            r.raise_for_status()
            rows = [{"Open": float(x[1]), "High": float(x[2]), "Low": float(x[3]), "Close": float(x[4])} for x in r.json()]
        else:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(cfg['ticker'])}"
            r = requests.get(
                url,
                params={"interval": interval, "range": rng},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=6,
            )
            r.raise_for_status()
            q = r.json()["chart"]["result"][0]["indicators"]["quote"][0]
            for o, h, l, c in zip(q["open"], q["high"], q["low"], q["close"]):
                if None not in (o, h, l, c):
                    rows.append({"Open": float(o), "High": float(h), "Low": float(l), "Close": float(c)})
    except Exception:
        rows = []

    if len(rows) < 60:
        base = cfg["base"]
        p = base
        rows = []
        for i in range(140):
            step = math.sin(i / 9.0) * base * 0.0018 + ((i % 7) - 3) * base * 0.00035
            o, c = p, max(base * 0.7, p + step)
            rows.append({"Open": o, "High": max(o, c) + base * 0.001, "Low": min(o, c) - base * 0.001, "Close": c})
            p = c

    return pd.DataFrame(rows[-140:])


@st.cache_data(ttl=300, show_spinner=False)
def fetch_fx() -> float:
    try:
        r = requests.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/MYR=X",
            params={"interval": "1h", "range": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        r.raise_for_status()
        closes = [c for c in r.json()["chart"]["result"][0]["indicators"]["quote"][0]["close"] if c is not None]
        if closes:
            return float(closes[-1])
    except Exception:
        pass
    return FALLBACK_FX


def compute_signal(df: pd.DataFrame, risk_key: str, news_bias: float, news_wt: int) -> dict:
    close = df["Close"]
    high, low = df["High"], df["Low"]

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rsi = (100 - (100 / (1 + gain / loss))).fillna(50.0)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_hist = macd - macd.ewm(span=9, adjust=False).mean()

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().bfill()

    # Compact ensemble score (falls back cleanly if sklearn isn't installed)
    feat = pd.DataFrame({
        "ret1": close.pct_change(1),
        "ema_d": (ema9 - ema21) / close,
        "ema50_d": (close - ema50) / close,
        "rsi": (rsi - 50.0) / 50.0,
        "macd": macd_hist / close.replace(0, np.nan),
    }).fillna(0.0)
    target = (close.shift(-1) > close).astype(int)

    ml_up = float(np.clip(0.5 + feat["ema_d"].iloc[-1] * 160 + feat["rsi"].iloc[-1] * 0.15, 0.1, 0.9))
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

        X_tr, y_tr = feat.iloc[:-2], target.iloc[:-2]
        if len(X_tr) >= 50 and y_tr.nunique() == 2:
            rf = RandomForestClassifier(n_estimators=60, max_depth=5, random_state=42, n_jobs=1).fit(X_tr, y_tr)
            hgb = HistGradientBoostingClassifier(max_iter=50, max_depth=3, random_state=42).fit(X_tr, y_tr)
            ml_up = 0.5 * float(rf.predict_proba(feat.iloc[[-1]])[0][1]) + 0.5 * float(hgb.predict_proba(feat.iloc[[-1]])[0][1])
    except Exception:
        pass

    w = news_wt / 100.0
    news_up = (news_bias + 1.0) / 2.0
    prob = (1.0 - w) * ml_up + w * news_up
    gate = RISK_CFG[risk_key]["gate"]

    if prob >= gate:
        sig, conf = "BUY", prob * 100.0
    elif prob <= (1.0 - gate):
        sig, conf = "SELL", (1.0 - prob) * 100.0
    else:
        sig, conf = "WAIT", max(prob, 1.0 - prob) * 100.0

    win = df.tail(25)
    return {
        "entry": float(close.iloc[-1]),
        "prev": float(close.iloc[-2]),
        "atr": float(atr.iloc[-1]),
        "rsi": float(rsi.iloc[-1]),
        "ema9": float(ema9.iloc[-1]),
        "ema21": float(ema21.iloc[-1]),
        "ema50": float(ema50.iloc[-1]),
        "macd_hist": float(macd_hist.iloc[-1]),
        "sup": float(win["Low"].min()),
        "res": float(win["High"].max()),
        "ml_up": ml_up * 100.0,
        "signal": sig,
        "conf": conf,
    }


def build_orders(df: pd.DataFrame, asset_key: str, tf: str, risk_key: str) -> pd.DataFrame:
    pip = ASSETS[asset_key]["pip"]
    atr = df["High"].sub(df["Low"]).rolling(14).mean().bfill()
    macd = df["Close"].ewm(12).mean() - df["Close"].ewm(26).mean()
    hist = macd - macd.ewm(9).mean()
    cfg = RISK_CFG[risk_key]
    last_close = float(df["Close"].iloc[-1])

    out = []
    for idx in range(max(25, len(df) - 30), len(df), 5):
        entry = float(df["Close"].iloc[idx])
        sl_d = max(pip * 5, float(atr.iloc[idx]) * cfg["atr_mult"])
        tp_d = sl_d * cfg["rr"]
        side = "BUY" if float(hist.iloc[idx]) >= 0 else "SELL"
        sl = entry - sl_d if side == "BUY" else entry + sl_d
        tp = entry + tp_d if side == "BUY" else entry - tp_d

        status, r_val, exit_p = "OPEN", None, last_close
        for j in range(idx + 1, len(df)):
            hi, lo = float(df["High"].iloc[j]), float(df["Low"].iloc[j])
            if side == "BUY":
                if lo <= sl:
                    status, r_val, exit_p = "SL", -1.0, sl
                    break
                if hi >= tp:
                    status, r_val, exit_p = "TP", cfg["rr"], tp
                    break
            else:
                if hi >= sl:
                    status, r_val, exit_p = "SL", -1.0, sl
                    break
                if lo <= tp:
                    status, r_val, exit_p = "TP", cfg["rr"], tp
                    break

        move = (exit_p - entry) if side == "BUY" else (entry - exit_p)
        if r_val is None:
            r_val = move / sl_d
        out.append({
            "Side": side,
            "Entry": round(entry, 2),
            "SL": round(sl, 2),
            "TP": round(tp, 2),
            "Status": status,
            "Pips": round(move / pip, 1),
            "R": round(r_val, 2),
        })
    return pd.DataFrame(out[::-1])


# --- Header ---
now_myt = datetime.now(MYT)
h_left, h_right = st.columns([3, 1])
with h_left:
    st.markdown("### ⚡ J.A.T Ai Signal `[Beta]` · **v1.3**")
with h_right:
    st.markdown(f"<div class='muted-mono' style='text-align:right;padding-top:10px;'>{now_myt.strftime('%H:%M MYT')}</div>", unsafe_allow_html=True)

# --- Compact Controls ---
c1, c2 = st.columns([2, 1])
with c1:
    asset_key = st.pills("Market", list(ASSETS.keys()), format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['label']}", default="GOLD")
with c2:
    acct = st.pills("Account", ["USD", "USC"], default="USD")

c3, c4 = st.columns([3, 2])
with c3:
    tf = st.pills("Timeframe", list(TF_CFG.keys()), default="1h")
with c4:
    risk_key = st.pills("Risk", list(RISK_CFG.keys()), default="Mid")

with st.expander("Settings", expanded=False):
    s1, s2, s3 = st.columns(3)
    news_wt = s1.slider("News Wt %", 0, 40, 20, 5)
    news_bias = s2.selectbox("Sentiment", [-0.35, 0.0, 0.35], index=1, format_func=lambda v: "Bearish" if v < 0 else ("Bullish" if v > 0 else "Neutral"))
    tv_theme = s3.selectbox("Chart Theme", ["dark", "light"], index=0)

df = fetch_candles(asset_key, tf)
fx = fetch_fx()
info = compute_signal(df, risk_key, news_bias, news_wt)
orders_df = build_orders(df, asset_key, tf, risk_key)

# --- Bar Countdown ---
bar_sec = TF_CFG[tf][3]
rem_sec = bar_sec - (int(datetime.now(timezone.utc).timestamp()) % bar_sec)
rem_str = f"{rem_sec // 3600:02d}:{(rem_sec % 3600) // 60:02d}:{rem_sec % 60:02d}" if rem_sec >= 3600 else f"{rem_sec // 60:02d}:{rem_sec % 60:02d}"

# --- Tabs ---
tab_sig, tab_chart, tab_perf, tab_orders = st.tabs(["Signal", "Chart", "Perf", "Orders"])

with tab_sig:
    diff = info["entry"] - info["prev"]
    pct = (diff / info["prev"] * 100) if info["prev"] else 0.0
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{ASSETS[asset_key]['label']} ({acct})", f"${info['entry']:,.2f}", f"{pct:+.2f}%")
    m2.metric("USD / MYR", f"RM {fx:.4f}", f"≈ RM {info['entry'] * fx:,.0f}")
    m3.metric(session_badge(asset_key, now_myt), f"{tf.upper()} Close", rem_str)

    color = "#10b981" if info["signal"] == "BUY" else ("#f43f5e" if info["signal"] == "SELL" else "#94a3b8")
    st.markdown(
        f"""
        <div class="sig-box" style="border-color:{color};">
          <div class="muted-mono">{ASSETS[asset_key]['label'].upper()} · {tf.upper()} · {risk_key.upper()}</div>
          <div class="sig-word" style="color:{color};">{info['signal']}</div>
          <div class="muted-mono">Conf {info['conf']:.1f}% · ML Up {info['ml_up']:.1f}% · Gate {RISK_CFG[risk_key]['gate']*100:.0f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sl_d = max(ASSETS[asset_key]["pip"] * 5, info["atr"] * RISK_CFG[risk_key]["atr_mult"])
    tp_d = sl_d * RISK_CFG[risk_key]["rr"]
    if info["signal"] == "BUY":
        sl, tp1, tp2 = info["entry"] - sl_d, info["entry"] + 0.5 * tp_d, info["entry"] + tp_d
    elif info["signal"] == "SELL":
        sl, tp1, tp2 = info["entry"] + sl_d, info["entry"] - 0.5 * tp_d, info["entry"] - tp_d
    else:
        sl = tp1 = tp2 = None

    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Entry", f"${info['entry']:,.2f}")
    l2.metric("Smart SL", f"${sl:,.2f}" if sl else "—")
    l3.metric("TP1", f"${tp1:,.2f}" if tp1 else "—")
    l4.metric("TP2", f"${tp2:,.2f}" if tp2 else "—")

    if st.button("↻ Refresh", use_container_width=True):
        fetch_candles.clear()
        fetch_fx.clear()
        st.rerun()

with tab_chart:
    tv_int = TF_CFG[tf][2]
    tv_html = f"""
    <div id="tv" style="height:360px;"></div>
    <script src="https://s3.tradingview.com/tv.js"></script>
    <script>
      new TradingView.widget({{
        autosize: true,
        symbol: "{ASSETS[asset_key]['tv']}",
        interval: "{tv_int}",
        timezone: "Asia/Kuala_Lumpur",
        theme: "{tv_theme}",
        style: "1",
        hide_side_toolbar: true,
        studies: ["STD;EMA", "STD;RSI"],
        container_id: "tv"
      }});
    </script>
    """
    components.html(tv_html, height=370)

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("RSI (14)", f"{info['rsi']:.1f}")
    t2.metric("ATR", f"${info['atr']:.2f}")
    t3.metric("Support", f"${info['sup']:,.2f}")
    t4.metric("Resistance", f"${info['res']:,.2f}")
    st.caption(f"EMA9 ${info['ema9']:,.2f} · EMA21 ${info['ema21']:,.2f} · EMA50 ${info['ema50']:,.2f}")

with tab_perf:
    closed = orders_df[orders_df["Status"].isin(["TP", "SL"])]
    tp_cnt = int((orders_df["Status"] == "TP").sum())
    sl_cnt = int((orders_df["Status"] == "SL").sum())
    win_pct = (tp_cnt / len(closed) * 100) if len(closed) else 0.0
    net_r = float(orders_df["R"].sum()) if not orders_df.empty else 0.0
    net_pips = float(orders_df["Pips"].sum()) if not orders_df.empty else 0.0

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Win Rate", f"{win_pct:.1f}%", f"{tp_cnt} TP")
    p2.metric("Losses", f"{sl_cnt} SL")
    p3.metric("Net R", f"{net_r:+.2f}R")
    p4.metric("Net Pips", f"{net_pips:+.1f}")

    st.dataframe(orders_df.groupby("Status", as_index=False)[["Pips", "R"]].agg({"Pips": "sum", "R": "sum"}), use_container_width=True, hide_index=True)

with tab_orders:
    for _, r in orders_df.head(12).iterrows():
        badge = "🟢 TP" if r["Status"] == "TP" else ("🔴 SL" if r["Status"] == "SL" else "🔵 OPEN")
        st.markdown(
            f"<div class='order-row'><span><b>{r['Side']}</b> E {r['Entry']:,.2f} · SL {r['SL']:,.2f} · TP {r['TP']:,.2f}</span><span>{badge} · {r['R']:+.2f}R ({r['Pips']:+.1f}p)</span></div>",
            unsafe_allow_html=True,
        )
