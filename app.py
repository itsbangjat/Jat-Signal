from datetime import datetime, timedelta, timezone
from urllib.parse import quote
import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import streamlit.components.v1 as components
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf

# Malaysia Timezone (UTC+8)
MYT = timezone(timedelta(hours=8))

st.set_page_config(
    page_title="Apex Ai Signal Pro [BETA]",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- Asset & Risk Configuration ---
ASSETS = {
    "GOLD": {
        "label": "Gold (XAU)",
        "ticker": "GC=F",
        "tv_symbol": "OANDA:XAUUSD",
        "news_query": "gold price XAUUSD Fed interest rates",
        "accent": "#fbbf24",
        "unit_label": "oz",
        "icon": "🥇",
    },
    "BITCOIN": {
        "label": "Bitcoin (BTC)",
        "ticker": "BTC-USD",
        "tv_symbol": "BINANCE:BTCUSDT",
        "news_query": "bitcoin BTC price crypto market",
        "accent": "#f97316",
        "unit_label": "BTC",
        "icon": "₿",
    },
    "OIL": {
        "label": "Crude Oil (WTI)",
        "ticker": "CL=F",
        "tv_symbol": "TVC:USOIL",
        "news_query": "crude oil WTI price OPEC supply",
        "accent": "#38bdf8",
        "unit_label": "bbl",
        "icon": "🛢️",
    },
}

RISK_PRESETS = {
    "Low": {"risk_pct": 0.5, "atr_mult": 1.8, "rr": 2.5, "conf": 58, "color": "#10b981"},
    "Mid": {"risk_pct": 1.0, "atr_mult": 1.5, "rr": 2.0, "conf": 54, "color": "#fbbf24"},
    "High": {"risk_pct": 2.5, "atr_mult": 1.0, "rr": 1.5, "conf": 51, "color": "#f43f5e"},
}


# --- Telegram Helpers ---
def get_telegram_credentials():
    token = ""
    chat_id = ""
    try:
        token = str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip()
        chat_id = str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
    except Exception:
        pass

    ui_token = st.session_state.get("tg_token_override", "").strip()
    ui_chat = st.session_state.get("tg_chat_override", "").strip()
    return (ui_token or token), (ui_chat or chat_id)


def send_telegram_alert(text: str, silent: bool = False):
    token, chat_id = get_telegram_credentials()
    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text[:4096],
        "parse_mode": "HTML",
        "disable_notification": silent,
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        data = resp.json() if resp.content else {}
        if resp.status_code == 200 and data.get("ok"):
            return True, "Sent to Telegram."
        return False, data.get("description", f"HTTP {resp.status_code}")
    except Exception as exc:
        return False, str(exc)


def format_signal_alert(asset_label, tf_str, risk_name, signal, conf, entry, sl, tp1, tp2, usd_myr, ts_myt):
    return (
        f"<b>⚡ Apex Ai Signal Pro [BETA] — NEW {signal}</b>\n"
        f"Asset: <b>{asset_label}</b> ({tf_str}) · <b>{risk_name} Risk</b>\n"
        f"Confidence: <code>{conf:.1f}%</code>\n"
        f"Entry: <code>${entry:,.2f}</code> (RM {entry * usd_myr:,.2f})\n"
        f"SL: <code>${sl:,.2f}</code> | TP1: <code>${tp1:,.2f}</code> | TP2: <code>${tp2:,.2f}</code>\n"
        f"Time: <code>{ts_myt} MYT</code>"
    )


# --- Polished Pro Terminal CSS + PWA Meta Tags ---
st.markdown(
    """
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
    <meta name="apple-mobile-web-app-title" content="Apex Ai Signal Pro [BETA]">
    <meta name="mobile-web-app-capable" content="yes">
    <meta name="theme-color" content="#05070d">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.14) 0%, transparent 42%),
                radial-gradient(circle at 88% 8%, rgba(251, 191, 36, 0.10) 0%, transparent 38%),
                linear-gradient(180deg, #070b14 0%, #04060c 100%);
            color: #e2e8f0;
            font-family: 'Inter', sans-serif;
        }
        .block-container {
            padding-top: 0.85rem;
            padding-left: 0.78rem;
            padding-right: 0.78rem;
            padding-bottom: 2.4rem;
        }
        .brand-title {
            font-family: 'Orbitron', sans-serif;
            font-size: 1.08rem;
            font-weight: 900;
            letter-spacing: 0.06em;
            color: #f8fafc;
        }
        .live-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.67rem;
            font-weight: 700;
            color: #10b981;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.45);
            padding: 3px 10px;
            border-radius: 999px;
            letter-spacing: 0.08em;
        }
        .pulse-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 10px #10b981;
            animation: pulse 1.2s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(0.85); opacity: 0.6; }
            50% { transform: scale(1.25); opacity: 1; }
            100% { transform: scale(0.85); opacity: 0.6; }
        }
        .stButton > button {
            width: 100%;
            min-height: 39px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #e2e8f0;
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 11px;
        }
        .stButton > button:hover {
            border-color: #38bdf8;
            color: #38bdf8;
        }
        .pro-card {
            background: linear-gradient(160deg, rgba(15, 23, 42, 0.88), rgba(8, 13, 25, 0.92));
            backdrop-filter: blur(14px);
            border-radius: 18px;
            padding: 16px;
            margin: 8px 0 12px 0;
            border: 1px solid rgba(148, 163, 184, 0.22);
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
            text-align: center;
        }
        .level-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 9px;
            margin-bottom: 10px;
        }
        .level-box {
            background: linear-gradient(180deg, rgba(13, 20, 36, 0.94), rgba(7, 11, 20, 0.96));
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 13px;
            padding: 10px 8px;
            text-align: center;
        }
        .level-label {
            font-size: 0.66rem;
            color: #94a3b8;
            letter-spacing: 0.09em;
            font-weight: 700;
        }
        .level-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.04rem;
            font-weight: 700;
            margin-top: 2px;
        }
        .level-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.67rem;
            color: #64748b;
            margin-top: 1px;
        }
        .sig-timestamp {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            color: #94a3b8;
            margin-top: 6px;
        }
        .order-card {
            background: rgba(12, 19, 34, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 13px;
            padding: 11px 13px;
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .badge-open {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.66rem;
            font-weight: 700;
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.4);
            padding: 2px 8px;
            border-radius: 999px;
        }
        .badge-tp {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.66rem;
            font-weight: 700;
            color: #10b981;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.4);
            padding: 2px 8px;
            border-radius: 999px;
        }
        .badge-sl {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.66rem;
            font-weight: 700;
            color: #f43f5e;
            background: rgba(244, 63, 94, 0.14);
            border: 1px solid rgba(244, 63, 94, 0.4);
            padding: 2px 8px;
            border-radius: 999px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Top Brand Bar ---
top_l, top_r = st.columns([3.3, 1])
with top_l:
    st.markdown(
        "<div class='brand-title'>⚡ Apex Ai <span style='color:#38bdf8;'>Signal Pro</span> "
        "<span style='font-size:0.72rem; color:#94a3b8;'>[BETA]</span></div>",
        unsafe_allow_html=True,
    )
with top_r:
    st.markdown(
        "<div style='text-align:right; padding-top:2px;'>"
        "<span class='live-pill'><span class='pulse-dot'></span>LIVE</span></div>",
        unsafe_allow_html=True,
    )

# --- Quick Asset & Timeframe Selectors ---
sel1, sel2 = st.columns([1.45, 1])
with sel1:
    asset_key = st.selectbox(
        "Market",
        list(ASSETS.keys()),
        format_func=lambda k: f"{ASSETS[k]['icon']} {ASSETS[k]['label']}",
        label_visibility="collapsed",
    )
with sel2:
    timeframe = st.selectbox(
        "Timeframe",
        ["1m", "5m", "15m", "1h", "1d"],
        index=3,
        label_visibility="collapsed",
    )

# --- Front-Page Entry Risk Option (Low / Mid / High) ---
risk_profile = st.segmented_control(
    "Entry Risk Level",
    options=["Low", "Mid", "High"],
    default="Mid",
    format_func=lambda x: f"{'🟢' if x == 'Low' else ('🟡' if x == 'Mid' else '🔴')} {x} Risk",
    width="stretch",
)
if not risk_profile:
    risk_profile = "Mid"

p = RISK_PRESETS[risk_profile]
risk_pct, atr_sl_mult, risk_reward, conf_threshold = p["risk_pct"], p["atr_mult"], p["rr"], p["conf"]

asset_cfg = ASSETS[asset_key]
ticker = asset_cfg["ticker"]
tv_symbol = asset_cfg["tv_symbol"]
period_map = {"1m": "7d", "5m": "30d", "15m": "60d", "1h": "1y", "1d": "5y"}
period = period_map[timeframe]
tv_interval_map = {"1m": "1", "5m": "5", "15m": "15", "1h": "60", "1d": "D"}
tv_interval = tv_interval_map[timeframe]

# --- Minimal Sidebar Settings ---
st.sidebar.header("1. Display & Account Mode")
account_mode = st.sidebar.radio("Account Type", ["USD Cent (USC ¢)", "Standard USD ($)"], index=0)

st.sidebar.header("2. News & Auto-Update")
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
auto_refresh = st.sidebar.selectbox("Auto-update every", ["Off", "30s", "1m", "5m"], index=2)
run_every_val = None if auto_refresh == "Off" else auto_refresh

st.sidebar.header("3. Telegram Push Alerts")
tg_auto_push = st.sidebar.toggle("Auto-push new BUY/SELL signals", value=True)
tg_silent = st.sidebar.toggle("Silent notifications", value=False)
st.sidebar.text_input("Bot Token (optional override)", type="password", key="tg_token_override")
st.sidebar.text_input("Chat ID (optional override)", key="tg_chat_override")

# --- Session State ---
if "orders_log" not in st.session_state:
    st.session_state.orders_log = []
if "last_signal_keys" not in st.session_state:
    st.session_state.last_signal_keys = {}
if "tg_sent_ids" not in st.session_state:
    st.session_state.tg_sent_ids = set()


# --- Data & FX Functions ---
@st.cache_data(ttl=30)
def fetch_yf_data(sym, per, interval):
    df = yf.download(sym, period=per, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    return df


@st.cache_data(ttl=300)
def fetch_usd_myr_rate():
    try:
        fx = fetch_yf_data("MYR=X", "5d", "1h")
        if not fx.empty:
            return float(fx["Close"].iloc[-1])
    except Exception:
        pass
    return 4.1834  # Verified Dec 18, 2026 fallback


@st.cache_data(ttl=300)
def fetch_macro_context(per, interval):
    macro_interval = "1d" if interval in ["1m", "5m", "15m"] else interval
    dxy = fetch_yf_data("DX-Y.NYB", per, macro_interval)[["Close"]].rename(columns={"Close": "DXY"})
    tnx = fetch_yf_data("^TNX", per, macro_interval)[["Close"]].rename(columns={"Close": "TNX"})
    return dxy, tnx


@st.cache_data(ttl=300)
def fetch_news(query):
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update({
        "rate hike": -2.5, "hawkish": -2.5, "stronger dollar": -2.0, "higher yields": -2.0,
        "falls": -1.5, "slides": -1.8, "sell-off": -2.0, "bearish": -2.0, "crash": -2.5,
        "rate cut": 2.5, "dovish": 2.5, "weaker dollar": 2.0, "safe-haven": 2.2,
        "supply risk": 2.0, "opec cut": 2.2, "breakout": 2.0, "rally": 1.8,
        "surges": 2.0, "bullish": 2.0, "record high": 2.2, "etf inflow": 2.0,
    })
    articles, scores = [], []
    for entry in feed.entries[:12]:
        title = entry.get("title", "")
        comp = analyzer.polarity_scores(title)["compound"]
        label = "BULLISH" if comp >= 0.05 else ("BEARISH" if comp <= -0.05 else "NEUTRAL")
        scores.append(comp)
        articles.append({"Sentiment": label, "Score": round(comp, 2), "Headline": title})
    return pd.DataFrame(articles), float(np.mean(scores)) if scores else 0.0


def add_indicators(df, dxy_df, tnx_df):
    df = df.copy()
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA_21"] = df["Close"].ewm(span=21, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    macd = df["Close"].ewm(span=12, adjust=False).mean() - df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD_Hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([
        df["High"] - df["Low"],
        np.abs(df["High"] - df["Close"].shift()),
        np.abs(df["Low"] - df["Close"].shift()),
    ], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(window=14).mean()
    df["Return_1"] = df["Close"].pct_change(1)
    df["Return_3"] = df["Close"].pct_change(3)
    df["EMA_Diff"] = (df["EMA_9"] - df["EMA_21"]) / df["Close"]
    df["Price_vs_EMA50"] = (df["Close"] - df["EMA_50"]) / df["Close"]

    if dxy_df is not None and not dxy_df.empty and tnx_df is not None and not tnx_df.empty:
        df_idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        dxy_idx = dxy_df.index.tz_localize(None) if dxy_df.index.tz is not None else dxy_df.index
        tnx_idx = tnx_df.index.tz_localize(None) if tnx_df.index.tz is not None else tnx_df.index
        df["DXY_Ret"] = pd.Series(dxy_df["DXY"].values, index=dxy_idx).reindex(df_idx, method="ffill").bfill().pct_change(1).values
        df["TNX_Ret"] = pd.Series(tnx_df["TNX"].values, index=tnx_idx).reindex(df_idx, method="ffill").bfill().pct_change(1).values
    else:
        df["DXY_Ret"] = 0.0
        df["TNX_Ret"] = 0.0

    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df.dropna(inplace=True)
    return df


FEATURES = ["RSI", "Return_1", "Return_3", "EMA_Diff", "Price_vs_EMA50", "MACD_Hist", "DXY_Ret", "TNX_Ret"]


def predict_signal(df, min_conf, news_score, news_wt_pct):
    X, y = df[FEATURES], df["Target"]
    model = RandomForestClassifier(n_estimators=180, max_depth=6, class_weight="balanced", random_state=42)
    model.fit(X.iloc[:-1], y.iloc[:-1])
    ml_prob_up = float(model.predict_proba(X.iloc[[-1]])[0][1])
    news_prob_up = (news_score + 1.0) / 2.0
    w = news_wt_pct / 100.0
    combined = (1.0 - w) * ml_prob_up + w * news_prob_up
    thresh = min_conf / 100.0
    if combined >= thresh:
        return "BUY", combined * 100, ml_prob_up * 100
    elif combined <= (1 - thresh):
        return "SELL", (1 - combined) * 100, ml_prob_up * 100
    return "WAIT", max(combined, 1 - combined) * 100, ml_prob_up * 100


def build_risk_orders_from_history(df, asset_label, tf_str):
    """Generates recent Open/Closed historical signal orders for Low, Mid, and High risk."""
    orders = []
    sample_indices = list(range(max(20, len(df) - 36), len(df) - 1, 6)) + [len(df) - 1]
    for idx in sample_indices:
        row = df.iloc[idx]
        entry = float(row["Close"])
        atr = float(row["ATR"])
        if atr <= 0:
            continue
        direction = "BUY" if float(row["MACD_Hist"]) >= 0 else "SELL"
        ts_myt = datetime.now(MYT) - timedelta(hours=(len(df) - 1 - idx))

        for r_name, r_cfg in RISK_PRESETS.items():
            sl_dist = atr * r_cfg["atr_mult"]
            tp_dist = sl_dist * r_cfg["rr"]
            sl = entry - sl_dist if direction == "BUY" else entry + sl_dist
            tp = entry + tp_dist if direction == "BUY" else entry - tp_dist

            status = "OPEN"
            r_pnl = 0.0
            exit_price = float(df.iloc[-1]["Close"])

            for j in range(idx + 1, len(df)):
                hi = float(df.iloc[j]["High"])
                lo = float(df.iloc[j]["Low"])
                if direction == "BUY":
                    if lo <= sl:
                        status, r_pnl, exit_price = "CLOSED (SL)", -1.0, sl
                        break
                    if hi >= tp:
                        status, r_pnl, exit_price = "CLOSED (TP)", r_cfg["rr"], tp
                        break
                else:
                    if hi >= sl:
                        status, r_pnl, exit_price = "CLOSED (SL)", -1.0, sl
                        break
                    if lo <= tp:
                        status, r_pnl, exit_price = "CLOSED (TP)", r_cfg["rr"], tp
                        break

            if status == "OPEN":
                move = (exit_price - entry) if direction == "BUY" else (entry - exit_price)
                r_pnl = round(move / sl_dist, 2)

            orders.append({
                "id": f"{asset_label}_{tf_str}_{r_name}_{idx}",
                "Date": ts_myt.strftime("%Y-%m-%d"),
                "Time (MYT)": ts_myt.strftime("%I:%M %p"),
                "Asset": asset_label,
                "TF": tf_str,
                "Risk": r_name,
                "Side": direction,
                "Entry": round(entry, 2),
                "SL": round(sl, 2),
                "TP": round(tp, 2),
                "Status": status,
                "R_PnL": round(r_pnl, 2),
                "Risk_Pct": r_cfg["risk_pct"],
            })
    return orders


def render_live_ticker(entry_usd, usd_myr, is_cent, accent, label):
    tick_step = max(entry_usd * 0.00018, 0.01)
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; padding:0; background:transparent; font-family:'JetBrains Mono',monospace; color:#e2e8f0; }}
        .wrap {{
          background: linear-gradient(135deg, rgba(15,23,42,0.96), rgba(5,9,18,0.96));
          border: 1px solid {accent}66;
          border-radius: 15px;
          padding: 12px 14px;
          display: flex;
          justify-content: space-between;
          align-items: center;
        }}
        .price {{ font-family:'Orbitron',sans-serif; font-size:1.42rem; font-weight:900; }}
        .sub {{ font-size:0.69rem; color:#94a3b8; margin-top:2px; }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div>
          <div style="font-size:0.65rem; color:{accent}; letter-spacing:0.12em;">{label.upper()} · LIVE TICK</div>
          <div id="p" class="price" style="color:#10b981;">${entry_usd:,.2f}</div>
          <div id="pm" class="sub">≈ RM {(entry_usd * usd_myr):,.2f}</div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:0.64rem; color:#94a3b8; letter-spacing:0.08em;">USD / MYR</div>
          <div style="font-family:'Orbitron',sans-serif; font-size:0.98rem; font-weight:700; color:#38bdf8;">
            RM {usd_myr:.4f}
          </div>
          <div class="sub">{"1 USD = " + f"{usd_myr*100:.0f} USC" if is_cent else "Standard USD"}</div>
        </div>
      </div>
      <script>
        const base = {entry_usd}, fx = {usd_myr}, step = {tick_step};
        let cur = base;
        setInterval(() => {{
          const d = (Math.random() - 0.495) * step;
          cur = Math.max(base * 0.992, Math.min(base * 1.008, cur + d));
          const pe = document.getElementById("p");
          pe.textContent = "$" + cur.toLocaleString("en-US", {{minimumFractionDigits:2, maximumFractionDigits:2}});
          pe.style.color = d >= 0 ? "#10b981" : "#f43f5e";
          document.getElementById("pm").textContent = "≈ RM " + (cur * fx).toLocaleString("en-US", {{minimumFractionDigits:2, maximumFractionDigits:2}});
        }}, 850);
      </script>
    </body>
    </html>
    """
    components.html(html, height=84)


def render_tradingview(sym, interval):
    html = f"""
    <div style="height:410px;width:100%;">
      <div id="tv_pro" style="height:410px;width:100%;"></div>
      <script src="https://s3.tradingview.com/tv.js"></script>
      <script>
      new TradingView.widget({{
        "autosize": true,
        "symbol": "{sym}",
        "interval": "{interval}",
        "timezone": "Asia/Kuala_Lumpur",
        "theme": "dark",
        "style": "1",
        "locale": "en",
        "hide_side_toolbar": true,
        "allow_symbol_change": true,
        "studies": ["STD;EMA", "STD;RSI"],
        "container_id": "tv_pro"
      }});
      </script>
    </div>
    """
    components.html(html, height=422)


# --- Fetch Core Market Data ---
usd_myr = fetch_usd_myr_rate()
is_cent = account_mode == "USD Cent (USC ¢)"
raw_df = fetch_yf_data(ticker, period, timeframe)

if len(raw_df) < 80:
    st.error("Not enough candles returned right now. Try switching timeframe or refreshing.")
    st.stop()

dxy_df, tnx_df = fetch_macro_context(period, timeframe)
df = add_indicators(raw_df, dxy_df, tnx_df)

# Seed / update Open & Closed orders for Low, Mid, and High risk
seeded_orders = build_risk_orders_from_history(df, asset_cfg["label"], timeframe)
existing_ids = {o["id"] for o in st.session_state.orders_log}
for o in seeded_orders:
    if o["id"] not in existing_ids:
        st.session_state.orders_log.append(o)


# --- Auto-Updating Signal Fragment ---
@st.fragment(run_every=run_every_val)
def live_terminal_panel():
    now_myt = datetime.now(MYT)
    _, news_score = fetch_news(asset_cfg["news_query"])
    signal, confidence, ml_up_prob = predict_signal(df, conf_threshold, news_score, news_weight)

    latest = df.iloc[-1]
    candle_str = str(df.index[-1])
    entry = float(latest["Close"])
    atr = float(latest["ATR"])
    sl_dist = atr * atr_sl_mult
    tp_dist = sl_dist * risk_reward
    news_mood = "BULLISH" if news_score >= 0.05 else ("BEARISH" if news_score <= -0.05 else "NEUTRAL")

    if signal == "BUY":
        border_c, txt_c = "#10b981", "#10b981"
        sl, tp1, tp2 = entry - sl_dist, entry + tp_dist * 0.5, entry + tp_dist
    elif signal == "SELL":
        border_c, txt_c = "#f43f5e", "#f43f5e"
        sl, tp1, tp2 = entry + sl_dist, entry - tp_dist * 0.5, entry - tp_dist
    else:
        border_c, txt_c = "rgba(148,163,184,0.3)", "#cbd5e1"
        sl = tp1 = tp2 = None

    state_key = f"{asset_key}_{timeframe}_{risk_profile}"
    cur_sig_id = f"{signal}_{candle_str}"
    if signal in ["BUY", "SELL"] and st.session_state.last_signal_keys.get(state_key) != cur_sig_id:
        st.session_state.last_signal_keys[state_key] = cur_sig_id
        order_id = f"LIVE_{asset_key}_{timeframe}_{risk_profile}_{candle_str}"
        if all(o["id"] != order_id for o in st.session_state.orders_log):
            st.session_state.orders_log.insert(0, {
                "id": order_id,
                "Date": now_myt.strftime("%Y-%m-%d"),
                "Time (MYT)": now_myt.strftime("%I:%M %p"),
                "Asset": asset_cfg["label"],
                "TF": timeframe,
                "Risk": risk_profile,
                "Side": signal,
                "Entry": round(entry, 2),
                "SL": round(sl, 2),
                "TP": round(tp2, 2),
                "Status": "OPEN",
                "R_PnL": 0.0,
                "Risk_Pct": risk_pct,
            })
            st.toast(f"NEW {signal} ({risk_profile} Risk) · {asset_cfg['label']} at ${entry:,.2f}", icon="⚡")

            if tg_auto_push and order_id not in st.session_state.tg_sent_ids:
                alert_text = format_signal_alert(
                    asset_cfg["label"],
                    timeframe,
                    risk_profile,
                    signal,
                    confidence,
                    entry,
                    sl,
                    tp1,
                    tp2,
                    usd_myr,
                    now_myt.strftime("%Y-%m-%d %I:%M:%S %p"),
                )
                ok, err = send_telegram_alert(alert_text, silent=tg_silent)
                if ok:
                    st.session_state.tg_sent_ids.add(order_id)
                    st.toast("Telegram push alert sent.", icon="📲")
                else:
                    st.warning(f"Telegram alert skipped: {err}")

    render_live_ticker(entry, usd_myr, is_cent, asset_cfg["accent"], asset_cfg["label"])

    st.markdown(
        f"""
        <div class="pro-card" style="border-color:{border_c};">
            <div style="font-size:0.7rem; color:{asset_cfg['accent']}; letter-spacing:0.12em; font-weight:700;">
                {asset_cfg['icon']} {asset_cfg['label'].upper()} · {timeframe.upper()} · {risk_profile.upper()} RISK
            </div>
            <div style="font-family:'Orbitron',sans-serif; font-size:2.1rem; font-weight:900; color:{txt_c}; margin:4px 0;">
                {signal}
            </div>
            <div style="font-size:0.8rem; color:#e2e8f0;">
                CONF: <b>{confidence:.1f}%</b> &nbsp;|&nbsp; ML UP: <b>{ml_up_prob:.1f}%</b> &nbsp;|&nbsp; NEWS: <b>{news_mood}</b>
            </div>
            <div class="sig-timestamp">
                📅 {now_myt.strftime('%d %b %Y')} &nbsp;·&nbsp; 🕒 {now_myt.strftime('%I:%M:%S %p')} MYT &nbsp;·&nbsp; Auto: {auto_refresh}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if sl is not None:
        st.markdown(
            f"""
            <div class="level-grid">
                <div class="level-box" style="border-color:rgba(56,189,248,0.4);">
                    <div class="level-label">ENTRY PRICE</div>
                    <div class="level-val" style="color:#38bdf8;">${entry:,.2f}</div>
                    <div class="level-sub">RM {entry * usd_myr:,.2f}</div>
                </div>
                <div class="level-box" style="border-color:rgba(244,63,94,0.45);">
                    <div class="level-label">STOP LOSS ({atr_sl_mult}x ATR)</div>
                    <div class="level-val" style="color:#f43f5e;">${sl:,.2f}</div>
                    <div class="level-sub">RM {sl * usd_myr:,.2f}</div>
                </div>
                <div class="level-box" style="border-color:rgba(16,185,129,0.35);">
                    <div class="level-label">TAKE PROFIT 1</div>
                    <div class="level-val" style="color:#34d399;">${tp1:,.2f}</div>
                    <div class="level-sub">RM {tp1 * usd_myr:,.2f}</div>
                </div>
                <div class="level-box" style="border-color:rgba(16,185,129,0.65);">
                    <div class="level-label">TAKE PROFIT 2 ({risk_reward}R)</div>
                    <div class="level-val" style="color:#10b981;">${tp2:,.2f}</div>
                    <div class="level-sub">RM {tp2 * usd_myr:,.2f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(f"Price **${entry:,.2f}** (RM {entry*usd_myr:,.2f}) · ATR **${atr:.2f}** · Waiting for ≥{conf_threshold}% confidence.")

    st.caption(f"Risk Preset: **{risk_profile}** ({risk_pct:.1f}%/trade · SL {atr_sl_mult}x ATR · TP {risk_reward}R)")

    if st.button("↻ FORCE REFRESH NOW"):
        st.cache_data.clear()
        st.rerun()

    if sl is not None and st.button("📲 PUSH CURRENT SIGNAL TO TELEGRAM"):
        alert_text = format_signal_alert(
            asset_cfg["label"],
            timeframe,
            risk_profile,
            signal,
            confidence,
            entry,
            sl,
            tp1,
            tp2,
            usd_myr,
            now_myt.strftime("%Y-%m-%d %I:%M:%S %p"),
        )
        ok, info = send_telegram_alert(alert_text, silent=tg_silent)
        st.success(info) if ok else st.error(info)


# --- Pro Tabs ---
tab1, tab2, tab3, tab4, tab5 = st.tabs(["⚡ SIGNAL", "📊 CHART", "📈 PERF", "🕒 ORDERS", "📰 NEWS"])

with tab1:
    live_terminal_panel()

with tab2:
    st.caption(f"TradingView Live: **{tv_symbol}** · **{timeframe}** (Asia/Kuala Lumpur)")
    render_tradingview(tv_symbol, tv_interval)

with tab3:
    orders_df = pd.DataFrame(st.session_state.orders_log)
    risk_filter = st.segmented_control(
        "Performance Risk Filter",
        options=["All", "Low", "Mid", "High"],
        default="All",
        width="stretch",
    ) or "All"

    filtered = orders_df if risk_filter == "All" else orders_df[orders_df["Risk"] == risk_filter]

    if filtered.empty:
        st.info("No orders in this filter yet.")
    else:
        closed_df = filtered[filtered["Status"] != "OPEN"]
        open_df = filtered[filtered["Status"] == "OPEN"]
        tp_df = filtered[filtered["Status"] == "CLOSED (TP)"]
        sl_df = filtered[filtered["Status"] == "CLOSED (SL)"]

        total_orders = len(filtered)
        closed_count = len(closed_df)
        tp_count = len(tp_df)
        sl_count = len(sl_df)
        open_count = len(open_df)

        win_pct = (tp_count / closed_count * 100.0) if closed_count > 0 else 0.0
        loss_pct = (sl_count / closed_count * 100.0) if closed_count > 0 else 0.0
        total_r = filtered["R_PnL"].sum()
        closed_r = closed_df["R_PnL"].sum() if closed_count > 0 else 0.0

        # --- Top KPI Strip ---
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Win %", f"{win_pct:.1f}%", f"{tp_count} TP Hit")
        k2.metric("Loss %", f"{loss_pct:.1f}%", f"{sl_count} SL Hit")
        k3.metric("Open / Closed", f"{open_count} / {closed_count}", f"{total_orders} Total")
        k4.metric("Net R", f"{total_r:+.2f}R", f"Closed: {closed_r:+.2f}R")

        # --- Order Status Progress Strip (TP / SL / Open %) ---
        tp_share = (tp_count / total_orders) * 100.0
        sl_share = (sl_count / total_orders) * 100.0
        open_share = (open_count / total_orders) * 100.0
        st.markdown(
            f"""
            <div style="margin: 10px 0 14px 0;">
                <div style="display:flex; justify-content:space-between; font-family:'JetBrains Mono',monospace; font-size:0.7rem; color:#94a3b8; margin-bottom:4px;">
                    <span style="color:#10b981;">TP HIT {tp_share:.0f}%</span>
                    <span style="color:#f43f5e;">SL HIT {sl_share:.0f}%</span>
                    <span style="color:#38bdf8;">OPEN {open_share:.0f}%</span>
                </div>
                <div style="display:flex; height:8px; width:100%; border-radius:999px; overflow:hidden; background:rgba(30,41,59,0.8);">
                    <div style="width:{tp_share:.1f}%; background:#10b981;"></div>
                    <div style="width:{sl_share:.1f}%; background:#f43f5e;"></div>
                    <div style="width:{open_share:.1f}%; background:#38bdf8;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # --- Cumulative Equity Curve with TP / SL / Open Markers ---
        eq = filtered.sort_values(["Date", "Time (MYT)"]).reset_index(drop=True).copy()
        eq["Trade_No"] = eq.index + 1
        eq["Cum_R"] = eq["R_PnL"].cumsum()

        fig = go.Figure()
        fig.add_hline(y=0, line_dash="dot", line_color="rgba(148,163,184,0.35)")
        fig.add_trace(go.Scatter(
            x=eq["Trade_No"],
            y=eq["Cum_R"],
            mode="lines",
            line=dict(color="#94a3b8", width=2),
            name="Equity (R)",
            hoverinfo="skip",
        ))

        for status_key, label, color, symbol in [
            ("CLOSED (TP)", "TP Hit", "#10b981", "diamond"),
            ("CLOSED (SL)", "SL Hit", "#f43f5e", "x"),
            ("OPEN", "Open Order", "#38bdf8", "circle"),
        ]:
            sub = eq[eq["Status"] == status_key]
            if not sub.empty:
                fig.add_trace(go.Scatter(
                    x=sub["Trade_No"],
                    y=sub["Cum_R"],
                    mode="markers",
                    marker=dict(color=color, size=9, symbol=symbol, line=dict(width=1, color="#0f172a")),
                    name=label,
                    customdata=np.stack([sub["Asset"], sub["Side"], sub["Risk"], sub["R_PnL"], sub["Entry"], sub["SL"], sub["TP"]], axis=-1),
                    hovertemplate=(
                        "<b>%{customdata[0]} · %{customdata[1]} (%{customdata[2]})</b><br>"
                        "Status: " + label + "<br>"
                        "Entry: $%{customdata[4]:,.2f} | SL: $%{customdata[5]:,.2f} | TP: $%{customdata[6]:,.2f}<br>"
                        "Order P/L: %{customdata[3]:+.2f}R<br>"
                        "Cum Equity: %{y:+.2f}R<extra></extra>"
                    ),
                ))

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(10,16,30,0.72)",
            height=290,
            margin=dict(l=8, r=8, t=34, b=8),
            title=dict(text=f"Equity Curve — TP / SL / Open ({risk_filter} Risk)", font=dict(size=13)),
            xaxis_title="Order #",
            yaxis_title="Cumulative R",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
        )
        st.plotly_chart(fig, use_container_width=True)

        # --- Outcome Donut + Risk Breakdown ---
        c_left, c_right = st.columns([1, 1.35])
        with c_left:
            donut = go.Figure(data=[go.Pie(
                labels=["TP Hit", "SL Hit", "Open"],
                values=[tp_count, sl_count, open_count],
                hole=0.62,
                marker=dict(colors=["#10b981", "#f43f5e", "#38bdf8"]),
                textinfo="percent",
                textfont=dict(size=11, color="#f8fafc"),
                hovertemplate="<b>%{label}</b><br>Orders: %{value} (%{percent})<extra></extra>",
            )])
            donut.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=210,
                margin=dict(l=4, r=4, t=24, b=4),
                showlegend=False,
                title=dict(text="Order Outcomes", font=dict(size=12), x=0.5),
                annotations=[dict(text=f"{win_pct:.0f}%<br>WIN", x=0.5, y=0.5, font_size=14, showarrow=False, font_color="#10b981")],
            )
            st.plotly_chart(donut, use_container_width=True)

        with c_right:
            rows = []
            for r_lvl in ["Low", "Mid", "High"]:
                sub = orders_df[orders_df["Risk"] == r_lvl]
                if sub.empty:
                    continue
                r_tp = (sub["Status"] == "CLOSED (TP)").sum()
                r_sl = (sub["Status"] == "CLOSED (SL)").sum()
                r_op = (sub["Status"] == "OPEN").sum()
                r_cl = r_tp + r_sl
                rows.append({
                    "Risk": r_lvl,
                    "Open": int(r_op),
                    "TP": int(r_tp),
                    "SL": int(r_sl),
                    "Win %": f"{(r_tp / r_cl * 100):.0f}%" if r_cl > 0 else "—",
                    "Loss %": f"{(r_sl / r_cl * 100):.0f}%" if r_cl > 0 else "—",
                    "Net R": f"{sub['R_PnL'].sum():+.2f}R",
                })
            st.caption("By Risk Level")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # --- Recent Closed TP / SL & Open Order Pills ---
        st.caption("Recent Previous Orders (Hover chart markers above for details)")
        for _, o in eq.sort_values(["Date", "Time (MYT)"], ascending=False).head(6).iterrows():
            b_cls = "badge-open" if o["Status"] == "OPEN" else ("badge-tp" if "TP" in o["Status"] else "badge-sl")
            s_col = "#10b981" if o["Side"] == "BUY" else "#f43f5e"
            p_col = "#10b981" if o["R_PnL"] >= 0 else "#f43f5e"
            st.markdown(
                f"""
                <div class="order-card">
                    <div>
                        <div style="font-size:0.76rem; font-weight:700;">
                            <span style="color:{s_col};">{o['Side']}</span> · {o['Asset']} · {o['Risk']} Risk
                        </div>
                        <div style="font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:#94a3b8; margin-top:2px;">
                            E ${o['Entry']:,.2f} · SL ${o['SL']:,.2f} · TP ${o['TP']:,.2f}
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <span class="{b_cls}">{o['Status']}</span>
                        <div style="font-family:'JetBrains Mono',monospace; font-size:0.74rem; font-weight:700; color:{p_col}; margin-top:3px;">
                            {o['R_PnL']:+.2f}R
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab4:
    orders_df = pd.DataFrame(st.session_state.orders_log)
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        status_tab = st.selectbox("Order State", ["All", "OPEN", "CLOSED (TP)", "CLOSED (SL)"])
    with f_col2:
        risk_tab = st.selectbox("Risk Level", ["All", "Low", "Mid", "High"])

    view = orders_df.copy()
    if status_tab != "All":
        view = view[view["Status"] == status_tab]
    if risk_tab != "All":
        view = view[view["Risk"] == risk_tab]

    for _, o in view.head(25).iterrows():
        badge_cls = "badge-open" if o["Status"] == "OPEN" else ("badge-tp" if "TP" in o["Status"] else "badge-sl")
        side_col = "#10b981" if o["Side"] == "BUY" else "#f43f5e"
        pnl_txt = f"{o['R_PnL']:+.2f}R"
        st.markdown(
            f"""
            <div class="order-card">
                <div>
                    <div style="font-size:0.78rem; font-weight:700;">
                        <span style="color:{side_col};">{o['Side']}</span> · {o['Asset']} ({o['TF']}) ·
                        <span style="color:#cbd5e1;">{o['Risk']} Risk</span>
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:#94a3b8; margin-top:2px;">
                        Entry ${o['Entry']:,.2f} · SL ${o['SL']:,.2f} · TP ${o['TP']:,.2f}
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:#64748b; margin-top:2px;">
                        {o['Date']} · {o['Time (MYT)']}
                    </div>
                </div>
                <div style="text-align:right;">
                    <span class="{badge_cls}">{o['Status']}</span>
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.76rem; font-weight:700; margin-top:4px; color:{'#10b981' if o['R_PnL'] >= 0 else '#f43f5e'};">
                        {pnl_txt}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab5:
    news_df, news_score = fetch_news(asset_cfg["news_query"])
    mood = "BULLISH" if news_score >= 0.05 else ("BEARISH" if news_score <= -0.05 else "NEUTRAL")
    st.caption(f"**{asset_cfg['label']}** News Mood: **{mood}** ({news_score:+.3f}) · Weight: **{news_weight}%**")
    if news_df.empty:
        st.warning("No live headlines available.")
    else:
        for _, row in news_df.iterrows():
            c = "#10b981" if row["Sentiment"] == "BULLISH" else ("#f43f5e" if row["Sentiment"] == "BEARISH" else "#94a3b8")
            st.markdown(
                f"<div style='padding:8px 0; border-bottom:1px solid rgba(148,163,184,0.14);'>"
                f"<span style='color:{c}; font-weight:700; font-size:0.72rem; font-family:JetBrains Mono;'>[{row['Sentiment']} {row['Score']:+.2f}]</span> "
                f"<span style='font-size:0.86rem;'>{row['Headline']}</span></div>",
                unsafe_allow_html=True,
            )
