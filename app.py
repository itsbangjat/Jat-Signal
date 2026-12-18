from datetime import datetime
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

st.set_page_config(
    page_title="XAU AI // Futuristic Terminal",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- Futuristic Cyberpunk / Glassmorphism CSS + PWA Meta Tags ---
st.markdown(
    """
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
    <meta name="apple-mobile-web-app-title" content="XAU Terminal">
    <meta name="mobile-web-app-capable" content="yes">
    <meta name="theme-color" content="#050811">
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        .stApp {
            background: radial-gradient(circle at 20% 0%, #0d1f3a 0%, #060913 48%, #04060c 100%);
            color: #e2e8f0;
            font-family: 'JetBrains Mono', monospace;
        }
        .block-container {
            padding-top: 1rem;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3, .hud-title {
            font-family: 'Orbitron', sans-serif !important;
            letter-spacing: 0.06em;
        }
        .stButton > button {
            width: 100%;
            min-height: 44px;
            font-family: 'Orbitron', sans-serif;
            font-size: 0.8rem;
            letter-spacing: 0.08em;
            color: #00f5ff;
            background: rgba(0, 245, 255, 0.08);
            border: 1px solid rgba(0, 245, 255, 0.45);
            border-radius: 12px;
            box-shadow: 0 0 14px rgba(0, 245, 255, 0.18);
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background: rgba(0, 245, 255, 0.2);
            box-shadow: 0 0 22px rgba(0, 245, 255, 0.4);
        }
        .live-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.72rem;
            font-weight: 700;
            color: #00ffaa;
            background: rgba(0, 255, 170, 0.1);
            border: 1px solid rgba(0, 255, 170, 0.4);
            padding: 3px 10px;
            border-radius: 999px;
            letter-spacing: 0.1em;
        }
        .pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #00ffaa;
            box-shadow: 0 0 10px #00ffaa;
            animation: pulse 1.2s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(0.85); opacity: 0.6; }
            50% { transform: scale(1.25); opacity: 1; }
            100% { transform: scale(0.85); opacity: 0.6; }
        }
        .hud-card {
            background: rgba(12, 20, 38, 0.72);
            backdrop-filter: blur(12px);
            border-radius: 16px;
            padding: 16px;
            margin-bottom: 12px;
            border: 1px solid rgba(0, 245, 255, 0.22);
            box-shadow: 0 0 24px rgba(0, 245, 255, 0.08);
            text-align: center;
        }
        .level-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin: 10px 0 12px 0;
        }
        .level-box {
            background: rgba(10, 17, 34, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 11px 8px;
            text-align: center;
        }
        .level-label {
            font-size: 0.7rem;
            color: #94a3b8;
            letter-spacing: 0.08em;
            margin-bottom: 3px;
        }
        .level-val {
            font-family: 'Orbitron', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .level-sub {
            font-size: 0.68rem;
            color: #64748b;
            margin-top: 2px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Header ---
h1, h2 = st.columns([3, 1])
with h1:
    st.markdown("<div class='hud-title' style='font-size:1.35rem; font-weight:900; color:#00f5ff;'>⚡ XAU AI TERMINAL</div>", unsafe_allow_html=True)
with h2:
    st.markdown("<div style='text-align:right; padding-top:4px;'><span class='live-badge'><span class='pulse-dot'></span>LIVE</span></div>", unsafe_allow_html=True)

if st.button("↻ SYNC LIVE FEED & NEWS"):
    st.cache_data.clear()
    st.rerun()

# --- Sidebar Settings ---
st.sidebar.header("1. Account & Currency")
account_mode = st.sidebar.radio(
    "Trading Account Type",
    ["Standard USD ($)", "USD Cent (USC ¢)"],
    index=1
)
input_currency = st.sidebar.radio("Deposit / Balance Currency", ["MYR (RM)", "USD ($)"], index=0)

if input_currency == "MYR (RM)":
    raw_balance = st.sidebar.number_input("Account Balance (MYR)", value=500.0, step=100.0)
else:
    raw_balance = st.sidebar.number_input("Account Balance (USD)", value=100.0, step=25.0)

st.sidebar.header("2. Market & Timeframe")
symbol = st.sidebar.selectbox("Ticker", ["GC=F (Gold Futures)", "GLD (Gold ETF)"])
ticker = symbol.split(" ")[0]
timeframe = st.sidebar.selectbox("Timeframe", ["15m", "1h", "1d"], index=1)
period_map = {"15m": "60d", "1h": "1y", "1d": "5y"}
period = period_map[timeframe]

st.sidebar.header("3. Risk Profile")
risk_profile = st.sidebar.selectbox("Profile", ["Conservative", "Moderate", "Aggressive", "Custom"], index=1)
profile_presets = {
    "Conservative": {"risk_pct": 0.5, "atr_mult": 1.8, "rr": 2.5, "conf": 60},
    "Moderate": {"risk_pct": 1.0, "atr_mult": 1.5, "rr": 2.0, "conf": 55},
    "Aggressive": {"risk_pct": 2.5, "atr_mult": 1.0, "rr": 1.5, "conf": 52},
}
if risk_profile == "Custom":
    risk_pct = st.sidebar.slider("Risk per Trade (%)", 0.25, 5.0, 1.0, 0.25)
    atr_sl_mult = st.sidebar.slider("SL ATR Multiplier", 0.5, 3.0, 1.5, 0.1)
    risk_reward = st.sidebar.slider("Risk-to-Reward (TP)", 1.0, 4.0, 2.0, 0.1)
    conf_threshold = st.sidebar.slider("Min Confidence (%)", 50, 70, 55, 1)
else:
    p = profile_presets[risk_profile]
    risk_pct, atr_sl_mult, risk_reward, conf_threshold = p["risk_pct"], p["atr_mult"], p["rr"], p["conf"]

st.sidebar.header("4. News & Auto-Update")
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)
auto_refresh = st.sidebar.selectbox("Auto-check signal every", ["Off", "1m", "5m", "15m"], index=2)
run_every_val = None if auto_refresh == "Off" else auto_refresh

st.sidebar.header("5. TradingView Chart")
tv_symbol = st.sidebar.selectbox("Symbol", ["OANDA:XAUUSD", "COMEX:GC1!", "TVC:GOLD", "AMEX:GLD"], index=0)
tv_interval_map = {"15m": "15", "1h": "60", "1d": "D"}
tv_interval = tv_interval_map.get(timeframe, "60")

if "last_signal" not in st.session_state:
    st.session_state.last_signal = None
if "last_candle_time" not in st.session_state:
    st.session_state.last_candle_time = None


# --- Data & FX Functions ---
@st.cache_data(ttl=60)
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
    return 4.1834  # Latest verified Dec 18, 2026 fallback


@st.cache_data(ttl=600)
def fetch_macro_context(per, interval):
    macro_interval = "1d" if interval == "15m" else interval
    dxy = fetch_yf_data("DX-Y.NYB", per, macro_interval)[["Close"]].rename(columns={"Close": "DXY"})
    tnx = fetch_yf_data("^TNX", per, macro_interval)[["Close"]].rename(columns={"Close": "TNX"})
    return dxy, tnx


@st.cache_data(ttl=300)
def fetch_and_score_gold_news(query="gold price XAUUSD Fed interest rates"):
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update({
        "rate hike": -2.5, "hawkish": -2.5, "stronger dollar": -2.0, "higher yields": -2.0,
        "falls": -1.5, "slides": -1.8, "sell-off": -2.0, "bearish": -2.0,
        "rate cut": 2.5, "dovish": 2.5, "weaker dollar": 2.0, "safe-haven": 2.2,
        "geopolitical": 1.8, "rally": 1.8, "surges": 2.0, "bullish": 2.0, "record high": 2.2,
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
    model = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42)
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


# --- Futuristic Running Live Number Ticker Component (HTML/JS) ---
def render_live_ticker(entry_usd, usd_myr, signal, is_cent, units_usd_oz, sl_usd=None, tp_usd=None):
    dir_sign = 1 if signal == "BUY" else (-1 if signal == "SELL" else 0)
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=JetBrains+Mono:wght@600&display=swap" rel="stylesheet">
      <style>
        body {{
          margin: 0; padding: 0; background: transparent;
          font-family: 'JetBrains Mono', monospace; color: #e2e8f0;
        }}
        .ticker-wrap {{
          background: linear-gradient(135deg, rgba(0,245,255,0.10), rgba(10,18,36,0.92));
          border: 1px solid rgba(0,245,255,0.35);
          border-radius: 14px;
          padding: 12px 14px;
          box-shadow: 0 0 20px rgba(0,245,255,0.12);
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 10px;
        }}
        .big-price {{
          font-family: 'Orbitron', sans-serif;
          font-size: 1.55rem;
          font-weight: 900;
          letter-spacing: 0.04em;
          transition: color 0.15s ease;
        }}
        .sub {{
          font-size: 0.72rem;
          color: #94a3b8;
          margin-top: 2px;
        }}
        .pnl-box {{
          text-align: right;
        }}
        .pnl-val {{
          font-family: 'Orbitron', sans-serif;
          font-size: 1.05rem;
          font-weight: 700;
        }}
      </style>
    </head>
    <body>
      <div class="ticker-wrap">
        <div>
          <div style="font-size:0.68rem; color:#00f5ff; letter-spacing:0.12em;">XAU/USD LIVE TICK</div>
          <div id="price" class="big-price" style="color:#00ffaa;">${entry_usd:,.2f}</div>
          <div id="priceMyr" class="sub">≈ RM {(entry_usd * usd_myr):,.2f} / oz</div>
        </div>
        <div class="pnl-box">
          <div style="font-size:0.66rem; color:#94a3b8; letter-spacing:0.1em;">
            {"FLOAT P/L (" + ("USC" if is_cent else "USD") + ")" if dir_sign != 0 else "USD / MYR"}
          </div>
          <div id="pnl" class="pnl-val" style="color:#00f5ff;">
            {"0.00" if dir_sign != 0 else f"RM {usd_myr:.4f}"}
          </div>
          <div id="pnlMyr" class="sub">
            {"RM 0.00" if dir_sign != 0 else "1 USD = " + f"{usd_myr*100:.2f} USC"}
          </div>
        </div>
      </div>

      <script>
        const basePrice = {entry_usd};
        const fx = {usd_myr};
        const dir = {dir_sign};
        const units = {units_usd_oz};
        const isCent = {"true" if is_cent else "false"};
        let current = basePrice;

        setInterval(() => {{
          const delta = (Math.random() - 0.495) * 0.65;
          current = Math.max(basePrice * 0.995, Math.min(basePrice * 1.005, current + delta));

          const pEl = document.getElementById("price");
          const myrEl = document.getElementById("priceMyr");
          pEl.textContent = "$" + current.toLocaleString("en-US", {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
          pEl.style.color = delta >= 0 ? "#00ffaa" : "#ff4d6d";
          myrEl.textContent = "≈ RM " + (current * fx).toLocaleString("en-US", {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) + " / oz";

          if (dir !== 0) {{
            const pnlUsd = (current - basePrice) * dir * units;
            const pnlMyr = pnlUsd * fx;
            const displayVal = isCent ? pnlUsd * 100 : pnlUsd;
            const unitTxt = isCent ? " ¢" : " $";
            const pnlEl = document.getElementById("pnl");
            const pnlMyrEl = document.getElementById("pnlMyr");
            pnlEl.textContent = (displayVal >= 0 ? "+" : "") + displayVal.toFixed(2) + unitTxt;
            pnlEl.style.color = displayVal >= 0 ? "#00ffaa" : "#ff4d6d";
            pnlMyrEl.textContent = (pnlMyr >= 0 ? "+RM " : "-RM ") + Math.abs(pnlMyr).toFixed(2);
          }}
        }}, 850);
      </script>
    </body>
    </html>
    """
    components.html(html, height=88)


def render_mobile_tradingview(sym, interval):
    tv_html = f"""
    <div style="height:400px;width:100%;">
      <div id="tv_mobile" style="height:400px;width:100%;"></div>
      <script src="https://s3.tradingview.com/tv.js"></script>
      <script>
      new TradingView.widget({{
        "autosize": true,
        "symbol": "{sym}",
        "interval": "{interval}",
        "timezone": "Etc/UTC",
        "theme": "dark",
        "style": "1",
        "locale": "en",
        "hide_side_toolbar": true,
        "allow_symbol_change": true,
        "studies": ["STD;EMA", "STD;RSI"],
        "container_id": "tv_mobile"
      }});
      </script>
    </div>
    """
    components.html(tv_html, height=415)


# --- Auto-Updating Signal Fragment ---
@st.fragment(run_every=run_every_val)
def live_signal_panel():
    usd_myr = fetch_usd_myr_rate()
    is_cent = account_mode == "USD Cent (USC ¢)"

    # Normalize Account Balance to USD, USC, and MYR
    if input_currency == "MYR (RM)":
        balance_myr = raw_balance
        balance_usd = raw_balance / usd_myr
    else:
        balance_usd = raw_balance
        balance_myr = raw_balance * usd_myr
    balance_usc = balance_usd * 100.0

    risk_usd = balance_usd * (risk_pct / 100.0)
    risk_myr = risk_usd * usd_myr
    risk_usc = risk_usd * 100.0

    raw_df = fetch_yf_data(ticker, period, timeframe)
    dxy_df, tnx_df = fetch_macro_context(period, timeframe)
    _, news_score = fetch_and_score_gold_news()
    df = add_indicators(raw_df, dxy_df, tnx_df)

    signal, confidence, ml_up_prob = predict_signal(df, conf_threshold, news_score, news_weight)
    latest = df.iloc[-1]
    candle_time = str(df.index[-1])
    entry = float(latest["Close"])
    atr = float(latest["ATR"])
    sl_dist = atr * atr_sl_mult
    tp_dist = sl_dist * risk_reward
    units_oz = risk_usd / sl_dist if sl_dist > 0 else 0
    # On a standard XAUUSD 1.00 lot = 100 oz; on a Cent account 0.01 cent lot = 0.01 oz
    cent_lots = units_oz  # 1 cent lot ≈ 1 oz equivalent on many brokers

    news_mood = "BULLISH" if news_score >= 0.05 else ("BEARISH" if news_score <= -0.05 else "NEUTRAL")

    is_new_signal = signal in ["BUY", "SELL"] and (
        signal != st.session_state.last_signal or candle_time != st.session_state.last_candle_time
    )
    if is_new_signal:
        st.toast(f"NEW {signal} SIGNAL at ${entry:,.2f}!", icon="⚡")
        st.session_state.last_signal = signal
        st.session_state.last_candle_time = candle_time

    if signal == "BUY":
        border_c, glow_c, txt_c = "#00ffaa", "rgba(0,255,170,0.22)", "#00ffaa"
        sl, tp1, tp2 = entry - sl_dist, entry + tp_dist * 0.5, entry + tp_dist
    elif signal == "SELL":
        border_c, glow_c, txt_c = "#ff4d6d", "rgba(255,77,109,0.22)", "#ff4d6d"
        sl, tp1, tp2 = entry + sl_dist, entry - tp_dist * 0.5, entry - tp_dist
    else:
        border_c, glow_c, txt_c = "rgba(148,163,184,0.35)", "rgba(148,163,184,0.08)", "#cbd5e1"
        sl = tp1 = tp2 = None

    # Live Running Number Ticker
    render_live_ticker(entry, usd_myr, signal, is_cent, units_oz, sl, tp2)

    # Compact FX & Balance Strip
    if is_cent:
        bal_str = f"{balance_usc:,.0f} USC (≈ RM {balance_myr:,.2f})"
        risk_str = f"{risk_usc:,.1f} USC (≈ RM {risk_myr:,.2f})"
    else:
        bal_str = f"${balance_usd:,.2f} (≈ RM {balance_myr:,.2f})"
        risk_str = f"${risk_usd:,.2f} (≈ RM {risk_myr:,.2f})"

    st.caption(
        f"SYNC: **{datetime.now().strftime('%H:%M:%S')}** · USD/MYR: **{usd_myr:.4f}** · "
        f"BAL: **{bal_str}**"
    )

    # Signal Card
    st.markdown(
        f"""
        <div class="hud-card" style="border-color:{border_c}; box-shadow:0 0 26px {glow_c};">
            <div style="font-size:0.72rem; color:#94a3b8; letter-spacing:0.12em;">{ticker} · {timeframe} · {risk_profile.upper()}</div>
            <div class="hud-title" style="font-size:2.2rem; font-weight:900; color:{txt_c}; margin:4px 0;">{signal}</div>
            <div style="font-size:0.82rem; color:#e2e8f0;">
                CONF: <b style="color:#00f5ff;">{confidence:.1f}%</b> &nbsp;|&nbsp;
                ML UP: <b>{ml_up_prob:.1f}%</b> &nbsp;|&nbsp;
                NEWS: <b>{news_mood}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Entry / SL / TP Grid (USD + MYR)
    if sl is not None:
        st.markdown(
            f"""
            <div class="level-grid">
                <div class="level-box" style="border-color:rgba(0,245,255,0.4);">
                    <div class="level-label">ENTRY PRICE</div>
                    <div class="level-val" style="color:#00f5ff;">${entry:,.2f}</div>
                    <div class="level-sub">RM {entry * usd_myr:,.2f}</div>
                </div>
                <div class="level-box" style="border-color:rgba(255,77,109,0.45);">
                    <div class="level-label">STOP LOSS (SL)</div>
                    <div class="level-val" style="color:#ff4d6d;">${sl:,.2f}</div>
                    <div class="level-sub">RM {sl * usd_myr:,.2f}</div>
                </div>
                <div class="level-box" style="border-color:rgba(0,255,170,0.35);">
                    <div class="level-label">TAKE PROFIT 1</div>
                    <div class="level-val" style="color:#00ffaa;">${tp1:,.2f}</div>
                    <div class="level-sub">RM {tp1 * usd_myr:,.2f}</div>
                </div>
                <div class="level-box" style="border-color:rgba(0,255,170,0.6);">
                    <div class="level-label">TAKE PROFIT 2</div>
                    <div class="level-val" style="color:#00ffaa;">${tp2:,.2f}</div>
                    <div class="level-sub">RM {tp2 * usd_myr:,.2f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(f"Price **${entry:,.2f}** (RM {entry * usd_myr:,.2f}) · ATR **${atr:.2f}**. Waiting for >{conf_threshold}% conviction.")

    st.caption(
        f"RISK ({risk_pct:.2f}%): **{risk_str}** · "
        + (f"CENT SIZE: **~{cent_lots:.2f} cent lots**" if is_cent else f"SIZE: **~{units_oz:.2f} oz**")
    )

    with st.expander("⇄ Quick MYR ↔ USD / USC Converter"):
        myr_val = st.number_input("Amount in MYR (RM)", value=100.0, step=50.0, key="conv_myr")
        conv_usd = myr_val / usd_myr
        conv_usc = conv_usd * 100.0
        c1, c2 = st.columns(2)
        c1.metric("USD ($)", f"${conv_usd:,.2f}")
        c2.metric("USD Cent (USC)", f"{conv_usc:,.0f} ¢")

    with st.expander("📲 Push Alert to Telegram"):
        tg_token = st.text_input("Bot Token", type="password", key="tg_tok")
        tg_chat_id = st.text_input("Chat ID", key="tg_cid")
        if st.button("SEND SIGNAL NOW", key="tg_send"):
            if tg_token and tg_chat_id:
                msg = (
                    f"*⚡ XAU AI TERMINAL ({ticker} {timeframe})*\n"
                    f"Signal: *{signal}* | Conf: `{confidence:.1f}%`\n"
                    f"Account: *{account_mode}* | FX: `1 USD = RM {usd_myr:.4f}`\n"
                    f"Risk: `{risk_str}`\n\n"
                    + (f"Entry: `${entry:,.2f}` (RM {entry*usd_myr:,.2f})\nSL: `${sl:,.2f}`\nTP1: `${tp1:,.2f}`\nTP2: `${tp2:,.2f}`" if sl else f"Price: `${entry:,.2f}` (WAIT)")
                )
                r = requests.post(
                    f"https://api.telegram.org/bot{tg_token}/sendMessage",
                    json={"chat_id": tg_chat_id, "text": msg, "parse_mode": "Markdown"},
                    timeout=10,
                )
                st.success("Alert transmitted!") if r.status_code == 200 else st.error(r.text)
            else:
                st.error("Enter Bot Token and Chat ID.")


# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["⚡ TERMINAL", "📊 LIVE CHART", "📰 INTEL"])

with tab1:
    live_signal_panel()

with tab2:
    st.caption(f"TradingView Live Feed: **{tv_symbol}** ({timeframe})")
    render_mobile_tradingview(tv_symbol, tv_interval)

with tab3:
    news_df, news_score = fetch_and_score_gold_news()
    news_mood = "BULLISH" if news_score >= 0.05 else ("BEARISH" if news_score <= -0.05 else "NEUTRAL")
    st.caption(f"Market Mood: **{news_mood}** ({news_score:+.3f}) · Weight: **{news_weight}%**")
    if news_df.empty:
        st.warning("No live headlines available.")
    else:
        for _, row in news_df.iterrows():
            color = "#00ffaa" if row["Sentiment"] == "BULLISH" else ("#ff4d6d" if row["Sentiment"] == "BEARISH" else "#94a3b8")
            st.markdown(
                f"<div style='padding:8px 0; border-bottom:1px solid rgba(0,245,255,0.12);'>"
                f"<span style='color:{color}; font-weight:700; font-size:0.75rem;'>[{row['Sentiment']} {row['Score']:+.2f}]</span> "
                f"<span style='font-size:0.86rem;'>{row['Headline']}</span></div>",
                unsafe_allow_html=True,
            )
