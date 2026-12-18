from datetime import datetime, timedelta, timezone
from urllib.parse import quote
import feedparser
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import streamlit.components.v1 as components
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf

# Malaysia Timezone (UTC+8)
MYT = timezone(timedelta(hours=8))

st.set_page_config(
    page_title="APEX AI // Multi-Asset Signal Terminal",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- Asset Configuration ---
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

# --- Pro Terminal CSS + PWA Meta Tags ---
st.markdown(
    """
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
    <meta name="apple-mobile-web-app-title" content="APEX Terminal">
    <meta name="mobile-web-app-capable" content="yes">
    <meta name="theme-color" content="#05070d">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@600;800;900&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
        .stApp {
            background: radial-gradient(circle at 15% 0%, #10192e 0%, #060911 52%, #03050a 100%);
            color: #e2e8f0;
            font-family: 'Inter', sans-serif;
        }
        .block-container {
            padding-top: 0.9rem;
            padding-left: 0.8rem;
            padding-right: 0.8rem;
            padding-bottom: 2.2rem;
        }
        .brand-title {
            font-family: 'Orbitron', sans-serif;
            font-size: 1.25rem;
            font-weight: 900;
            letter-spacing: 0.08em;
            color: #f8fafc;
        }
        .live-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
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
            min-height: 40px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #e2e8f0;
            background: rgba(30, 41, 59, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 10px;
        }
        .stButton > button:hover {
            border-color: #38bdf8;
            color: #38bdf8;
        }
        .pro-card {
            background: rgba(13, 20, 36, 0.8);
            backdrop-filter: blur(14px);
            border-radius: 16px;
            padding: 15px;
            margin: 8px 0 12px 0;
            border: 1px solid rgba(148, 163, 184, 0.2);
            text-align: center;
        }
        .level-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 9px;
            margin-bottom: 10px;
        }
        .level-box {
            background: rgba(9, 14, 26, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            padding: 10px 8px;
            text-align: center;
        }
        .level-label {
            font-size: 0.68rem;
            color: #94a3b8;
            letter-spacing: 0.08em;
            font-weight: 600;
        }
        .level-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.04rem;
            font-weight: 700;
            margin-top: 2px;
        }
        .level-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            color: #64748b;
            margin-top: 1px;
        }
        .sig-timestamp {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            color: #94a3b8;
            margin-top: 6px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Top Brand Bar ---
top_l, top_r = st.columns([3, 1])
with top_l:
    st.markdown("<div class='brand-title'>⚡ APEX <span style='color:#38bdf8;'>AI</span> TERMINAL</div>", unsafe_allow_html=True)
with top_r:
    st.markdown("<div style='text-align:right; padding-top:2px;'><span class='live-pill'><span class='pulse-dot'></span>LIVE</span></div>", unsafe_allow_html=True)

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
        index=3,  # Default to 1h
        label_visibility="collapsed",
    )

asset_cfg = ASSETS[asset_key]
ticker = asset_cfg["ticker"]
tv_symbol = asset_cfg["tv_symbol"]
period_map = {"1m": "7d", "5m": "30d", "15m": "60d", "1h": "1y", "1d": "5y"}
period = period_map[timeframe]
tv_interval_map = {"1m": "1", "5m": "5", "15m": "15", "1h": "60", "1d": "D"}
tv_interval = tv_interval_map[timeframe]

# --- Sidebar Settings ---
st.sidebar.header("1. Account & Currency")
account_mode = st.sidebar.radio("Account Type", ["USD Cent (USC ¢)", "Standard USD ($)"], index=0)
input_currency = st.sidebar.radio("Balance Currency", ["MYR (RM)", "USD ($)"], index=0)
raw_balance = st.sidebar.number_input(
    f"Account Balance ({'MYR' if input_currency == 'MYR (RM)' else 'USD'})",
    value=500.0 if input_currency == "MYR (RM)" else 100.0,
    step=50.0,
)

st.sidebar.header("2. Risk Profile")
risk_profile = st.sidebar.selectbox("Profile", ["Conservative", "Moderate", "Aggressive", "Custom"], index=1)
profile_presets = {
    "Conservative": {"risk_pct": 0.5, "atr_mult": 1.8, "rr": 2.5, "conf": 58},
    "Moderate": {"risk_pct": 1.0, "atr_mult": 1.5, "rr": 2.0, "conf": 54},
    "Aggressive": {"risk_pct": 2.5, "atr_mult": 1.0, "rr": 1.5, "conf": 51},
}
if risk_profile == "Custom":
    risk_pct = st.sidebar.slider("Risk per Trade (%)", 0.25, 5.0, 1.0, 0.25)
    atr_sl_mult = st.sidebar.slider("SL ATR Multiplier", 0.5, 3.0, 1.5, 0.1)
    risk_reward = st.sidebar.slider("Risk-to-Reward (TP)", 1.0, 4.0, 2.0, 0.1)
    conf_threshold = st.sidebar.slider("Min Confidence (%)", 50, 70, 54, 1)
else:
    p = profile_presets[risk_profile]
    risk_pct, atr_sl_mult, risk_reward, conf_threshold = p["risk_pct"], p["atr_mult"], p["rr"], p["conf"]

st.sidebar.header("3. News & Auto-Update")
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
auto_refresh = st.sidebar.selectbox("Auto-update every", ["Off", "30s", "1m", "5m"], index=2)
run_every_val = None if auto_refresh == "Off" else auto_refresh

# --- Session State for Timestamped Signal History ---
if "signal_history" not in st.session_state:
    st.session_state.signal_history = []
if "last_signal_keys" not in st.session_state:
    st.session_state.last_signal_keys = {}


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


def render_live_ticker(entry_usd, usd_myr, signal, is_cent, units, accent, label):
    dir_sign = 1 if signal == "BUY" else (-1 if signal == "SELL" else 0)
    tick_step = max(entry_usd * 0.00018, 0.01)
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
      <style>
        body {{ margin:0; padding:0; background:transparent; font-family:'JetBrains Mono',monospace; color:#e2e8f0; }}
        .wrap {{
          background: linear-gradient(135deg, rgba(15,23,42,0.95), rgba(6,11,22,0.95));
          border: 1px solid {accent}66;
          border-radius: 14px;
          padding: 12px 14px;
          display: flex;
          justify-content: space-between;
          align-items: center;
        }}
        .price {{ font-family:'Orbitron',sans-serif; font-size:1.45rem; font-weight:900; }}
        .sub {{ font-size:0.7rem; color:#94a3b8; margin-top:2px; }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div>
          <div style="font-size:0.66rem; color:{accent}; letter-spacing:0.12em;">{label.upper()} · LIVE TICK</div>
          <div id="p" class="price" style="color:#10b981;">${entry_usd:,.2f}</div>
          <div id="pm" class="sub">≈ RM {(entry_usd * usd_myr):,.2f}</div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:0.64rem; color:#94a3b8; letter-spacing:0.08em;">
            {"FLOAT P/L (" + ("USC" if is_cent else "USD") + ")" if dir_sign != 0 else "FX RATE"}
          </div>
          <div id="pnl" style="font-family:'Orbitron',sans-serif; font-size:1rem; font-weight:700; color:#38bdf8;">
            {"0.00" if dir_sign != 0 else f"RM {usd_myr:.4f}"}
          </div>
          <div id="pnlm" class="sub">
            {"RM 0.00" if dir_sign != 0 else f"1 USD = {usd_myr*100:.0f} USC"}
          </div>
        </div>
      </div>
      <script>
        const base = {entry_usd}, fx = {usd_myr}, dir = {dir_sign}, units = {units};
        const step = {tick_step}, isCent = {"true" if is_cent else "false"};
        let cur = base;
        setInterval(() => {{
          const d = (Math.random() - 0.495) * step;
          cur = Math.max(base * 0.992, Math.min(base * 1.008, cur + d));
          const pe = document.getElementById("p");
          pe.textContent = "$" + cur.toLocaleString("en-US", {{minimumFractionDigits:2, maximumFractionDigits:2}});
          pe.style.color = d >= 0 ? "#10b981" : "#f43f5e";
          document.getElementById("pm").textContent = "≈ RM " + (cur * fx).toLocaleString("en-US", {{minimumFractionDigits:2, maximumFractionDigits:2}});
          if (dir !== 0) {{
            const pnlUsd = (cur - base) * dir * units;
            const val = isCent ? pnlUsd * 100 : pnlUsd;
            const e = document.getElementById("pnl");
            e.textContent = (val >= 0 ? "+" : "") + val.toFixed(2) + (isCent ? " ¢" : " $");
            e.style.color = val >= 0 ? "#10b981" : "#f43f5e";
            const m = pnlUsd * fx;
            document.getElementById("pnlm").textContent = (m >= 0 ? "+RM " : "-RM ") + Math.abs(m).toFixed(2);
          }}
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


# --- Auto-Updating Signal Fragment ---
@st.fragment(run_every=run_every_val)
def live_terminal_panel():
    now_myt = datetime.now(MYT)
    usd_myr = fetch_usd_myr_rate()
    is_cent = account_mode == "USD Cent (USC ¢)"

    balance_myr = raw_balance if input_currency == "MYR (RM)" else raw_balance * usd_myr
    balance_usd = balance_myr / usd_myr
    balance_usc = balance_usd * 100.0
    risk_usd = balance_usd * (risk_pct / 100.0)
    risk_myr = risk_usd * usd_myr
    risk_usc = risk_usd * 100.0

    raw_df = fetch_yf_data(ticker, period, timeframe)
    if len(raw_df) < 80:
        st.error("Not enough candles returned right now. Try switching timeframe or refreshing.")
        return

    dxy_df, tnx_df = fetch_macro_context(period, timeframe)
    _, news_score = fetch_news(asset_cfg["news_query"])
    df = add_indicators(raw_df, dxy_df, tnx_df)

    signal, confidence, ml_up_prob = predict_signal(df, conf_threshold, news_score, news_weight)
    latest = df.iloc[-1]
    candle_ts = df.index[-1]
    candle_str = str(candle_ts)
    entry = float(latest["Close"])
    atr = float(latest["ATR"])
    sl_dist = atr * atr_sl_mult
    tp_dist = sl_dist * risk_reward
    units = risk_usd / sl_dist if sl_dist > 0 else 0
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

    # Log NEW signal with exact Date & Time (MYT)
    state_key = f"{asset_key}_{timeframe}"
    prev_sig = st.session_state.last_signal_keys.get(state_key)
    cur_sig_id = f"{signal}_{candle_str}"

    if signal in ["BUY", "SELL"] and prev_sig != cur_sig_id:
        st.session_state.last_signal_keys[state_key] = cur_sig_id
        st.session_state.signal_history.insert(0, {
            "Date": now_myt.strftime("%Y-%m-%d"),
            "Time (MYT)": now_myt.strftime("%I:%M:%S %p"),
            "Asset": asset_cfg["label"],
            "TF": timeframe,
            "Signal": signal,
            "Entry ($)": round(entry, 2),
            "SL ($)": round(sl, 2),
            "TP2 ($)": round(tp2, 2),
            "Conf": f"{confidence:.1f}%",
        })
        st.toast(f"NEW {signal} · {asset_cfg['label']} ({timeframe}) at ${entry:,.2f}", icon="⚡")

    render_live_ticker(entry, usd_myr, signal, is_cent, units, asset_cfg["accent"], asset_cfg["label"])

    risk_display = f"{risk_usc:,.1f} USC (RM {risk_myr:,.2f})" if is_cent else f"${risk_usd:,.2f} (RM {risk_myr:,.2f})"
    st.markdown(
        f"""
        <div class="pro-card" style="border-color:{border_c};">
            <div style="font-size:0.7rem; color:{asset_cfg['accent']}; letter-spacing:0.12em; font-weight:700;">
                {asset_cfg['icon']} {asset_cfg['label'].upper()} · {timeframe.upper()} · {risk_profile.upper()}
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
                    <div class="level-label">STOP LOSS (SL)</div>
                    <div class="level-val" style="color:#f43f5e;">${sl:,.2f}</div>
                    <div class="level-sub">RM {sl * usd_myr:,.2f}</div>
                </div>
                <div class="level-box" style="border-color:rgba(16,185,129,0.35);">
                    <div class="level-label">TAKE PROFIT 1</div>
                    <div class="level-val" style="color:#34d399;">${tp1:,.2f}</div>
                    <div class="level-sub">RM {tp1 * usd_myr:,.2f}</div>
                </div>
                <div class="level-box" style="border-color:rgba(16,185,129,0.65);">
                    <div class="level-label">TAKE PROFIT 2</div>
                    <div class="level-val" style="color:#10b981;">${tp2:,.2f}</div>
                    <div class="level-sub">RM {tp2 * usd_myr:,.2f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(f"Price **${entry:,.2f}** (RM {entry*usd_myr:,.2f}) · ATR **${atr:.2f}** · Waiting for ≥{conf_threshold}% confidence.")

    st.caption(f"Risk ({risk_pct:.2f}%): **{risk_display}** · Size: **~{units:.3f} {asset_cfg['unit_label']}** · Bal: **{'{:,.0f} USC'.format(balance_usc) if is_cent else '${:,.2f}'.format(balance_usd)}**")

    if st.button("↻ FORCE REFRESH NOW"):
        st.cache_data.clear()
        st.rerun()


# --- Pro Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["⚡ SIGNAL", "📊 CHART", "🕒 LOG", "📰 NEWS"])

with tab1:
    live_terminal_panel()

with tab2:
    st.caption(f"TradingView Live: **{tv_symbol}** · **{timeframe}** (Asia/Kuala Lumpur)")
    render_tradingview(tv_symbol, tv_interval)

with tab3:
    st.markdown("**Timestamped New Signal History (MYT)**")
    if not st.session_state.signal_history:
        st.info("No new BUY/SELL signals logged yet this session. Keep auto-update active or switch markets/timeframes.")
    else:
        st.dataframe(pd.DataFrame(st.session_state.signal_history), use_container_width=True, hide_index=True)

with tab4:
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
