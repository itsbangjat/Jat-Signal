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

# --- Page Config (Mobile-Friendly) ---
st.set_page_config(
    page_title="Gold Signal AI",
    page_icon="🏆",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- PWA / Mobile Bookmark Meta Tags & Touch-Friendly CSS ---
st.markdown(
    """
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
    <meta name="apple-mobile-web-app-title" content="Gold Signal">
    <meta name="mobile-web-app-capable" content="yes">
    <meta name="theme-color" content="#0e1117">
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
            padding-bottom: 2rem;
        }
        .stButton > button {
            width: 100%;
            min-height: 46px;
            font-weight: 600;
            border-radius: 10px;
        }
        .signal-card {
            border-radius: 14px;
            padding: 16px;
            text-align: center;
            margin-bottom: 12px;
            border: 1px solid rgba(255,255,255,0.1);
        }
        .level-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-top: 8px;
            margin-bottom: 12px;
        }
        .level-box {
            background: rgba(255,255,255,0.05);
            border-radius: 10px;
            padding: 10px;
            text-align: center;
        }
        .level-label {
            font-size: 0.78rem;
            color: #9ca3af;
            margin-bottom: 2px;
        }
        .level-value {
            font-size: 1.12rem;
            font-weight: 700;
            color: #ffffff;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("### 🏆 Gold (XAU) Signal AI")

# --- Compact Top Manual Refresh Button ---
if st.button("🔄 Refresh Live Signal & News"):
  st.cache_data.clear()
  st.rerun()

# --- Sidebar Settings (Tap '>' top-left on mobile) ---
st.sidebar.header("1. Market & Timeframe")
symbol = st.sidebar.selectbox("Ticker", ["GC=F (Gold Futures)", "GLD (Gold ETF)"])
ticker = symbol.split(" ")[0]
timeframe = st.sidebar.selectbox("Timeframe", ["15m", "1h", "1d"], index=1)
period_map = {"15m": "60d", "1h": "1y", "1d": "5y"}
period = period_map[timeframe]

st.sidebar.header("2. Risk Profile")
risk_profile = st.sidebar.selectbox(
    "Profile", ["Conservative", "Moderate", "Aggressive", "Custom"], index=1
)
profile_presets = {
    "Conservative": {"risk_pct": 0.5, "atr_mult": 1.8, "rr": 2.5, "conf": 60},
    "Moderate": {"risk_pct": 1.0, "atr_mult": 1.5, "rr": 2.0, "conf": 55},
    "Aggressive": {"risk_pct": 2.5, "atr_mult": 1.0, "rr": 1.5, "conf": 52},
}
account_balance = st.sidebar.number_input("Account Balance ($)", value=10000, step=1000)

if risk_profile == "Custom":
  risk_pct = st.sidebar.slider("Risk per Trade (%)", 0.25, 5.0, 1.0, 0.25)
  atr_sl_mult = st.sidebar.slider("SL ATR Multiplier", 0.5, 3.0, 1.5, 0.1)
  risk_reward = st.sidebar.slider("Risk-to-Reward (TP)", 1.0, 4.0, 2.0, 0.1)
  conf_threshold = st.sidebar.slider("Min Confidence (%)", 50, 70, 55, 1)
else:
  preset = profile_presets[risk_profile]
  risk_pct = preset["risk_pct"]
  atr_sl_mult = preset["atr_mult"]
  risk_reward = preset["rr"]
  conf_threshold = preset["conf"]

risk_amount = account_balance * (risk_pct / 100.0)

st.sidebar.header("3. News Influence")
news_weight = st.sidebar.slider("News Weight (%)", 0, 40, 20, 5)

st.sidebar.header("4. TradingView Chart")
tv_symbol = st.sidebar.selectbox(
    "Symbol", ["OANDA:XAUUSD", "COMEX:GC1!", "TVC:GOLD", "AMEX:GLD"], index=0
)
tv_interval_map = {"15m": "15", "1h": "60", "1d": "D"}
tv_interval = tv_interval_map.get(timeframe, "60")

st.sidebar.header("5. Auto-Update")
auto_refresh = st.sidebar.selectbox(
    "Check for new signal every", ["Off", "1m", "5m", "15m"], index=2
)
run_every_val = None if auto_refresh == "Off" else auto_refresh

# --- Track Previous Signal State ---
if "last_signal" not in st.session_state:
  st.session_state.last_signal = None
if "last_candle_time" not in st.session_state:
  st.session_state.last_candle_time = None


# --- Data & ML Functions ---
@st.cache_data(ttl=60)
def fetch_yf_data(sym, per, interval):
  df = yf.download(sym, period=per, interval=interval, progress=False)
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  df.dropna(inplace=True)
  return df


@st.cache_data(ttl=600)
def fetch_macro_context(per, interval):
  macro_interval = "1d" if interval == "15m" else interval
  dxy = fetch_yf_data("DX-Y.NYB", per, macro_interval)[["Close"]].rename(
      columns={"Close": "DXY"}
  )
  tnx = fetch_yf_data("^TNX", per, macro_interval)[["Close"]].rename(
      columns={"Close": "TNX"}
  )
  return dxy, tnx


@st.cache_data(ttl=300)
def fetch_and_score_gold_news(query="gold price XAUUSD Fed interest rates"):
  url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
  feed = feedparser.parse(url)
  analyzer = SentimentIntensityAnalyzer()
  analyzer.lexicon.update({
      "rate hike": -2.5,
      "rate hikes": -2.5,
      "hawkish": -2.5,
      "stronger dollar": -2.0,
      "yields rise": -2.0,
      "higher yields": -2.0,
      "falls": -1.5,
      "slides": -1.8,
      "sell-off": -2.0,
      "bearish": -2.0,
      "rate cut": 2.5,
      "rate cuts": 2.5,
      "dovish": 2.5,
      "weaker dollar": 2.0,
      "safe-haven": 2.2,
      "safe haven": 2.2,
      "geopolitical": 1.8,
      "rally": 1.8,
      "surges": 2.0,
      "bullish": 2.0,
      "record high": 2.2,
  })
  articles, scores = [], []
  for entry in feed.entries[:12]:
    title = entry.get("title", "")
    comp = analyzer.polarity_scores(title)["compound"]
    label = (
        "BULLISH" if comp >= 0.05 else ("BEARISH" if comp <= -0.05 else "NEUTRAL")
    )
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
  ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
  ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
  df["MACD"] = ema_12 - ema_26
  df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
  df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
  tr = pd.concat(
      [
          df["High"] - df["Low"],
          np.abs(df["High"] - df["Close"].shift()),
          np.abs(df["Low"] - df["Close"].shift()),
      ],
      axis=1,
  ).max(axis=1)
  df["ATR"] = tr.rolling(window=14).mean()
  df["Return_1"] = df["Close"].pct_change(1)
  df["Return_3"] = df["Close"].pct_change(3)
  df["EMA_Diff"] = (df["EMA_9"] - df["EMA_21"]) / df["Close"]
  df["Price_vs_EMA50"] = (df["Close"] - df["EMA_50"]) / df["Close"]

  if dxy_df is not None and not dxy_df.empty and tnx_df is not None and not tnx_df.empty:
    df_idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
    dxy_idx = dxy_df.index.tz_localize(None) if dxy_df.index.tz is not None else dxy_df.index
    tnx_idx = tnx_df.index.tz_localize(None) if tnx_df.index.tz is not None else tnx_df.index
    df["DXY_Ret"] = (
        pd.Series(dxy_df["DXY"].values, index=dxy_idx)
        .reindex(df_idx, method="ffill")
        .bfill()
        .pct_change(1)
        .values
    )
    df["TNX_Ret"] = (
        pd.Series(tnx_df["TNX"].values, index=tnx_idx)
        .reindex(df_idx, method="ffill")
        .bfill()
        .pct_change(1)
        .values
    )
  else:
    df["DXY_Ret"] = 0.0
    df["TNX_Ret"] = 0.0

  df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
  df.dropna(inplace=True)
  return df


FEATURES = [
    "RSI",
    "Return_1",
    "Return_3",
    "EMA_Diff",
    "Price_vs_EMA50",
    "MACD_Hist",
    "DXY_Ret",
    "TNX_Ret",
]


def predict_signal(df, min_conf, news_score, news_wt_pct):
  X, y = df[FEATURES], df["Target"]
  model = RandomForestClassifier(
      n_estimators=200, max_depth=6, class_weight="balanced", random_state=42
  )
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
  raw_df = fetch_yf_data(ticker, period, timeframe)
  dxy_df, tnx_df = fetch_macro_context(period, timeframe)
  _, news_score = fetch_and_score_gold_news()
  df = add_indicators(raw_df, dxy_df, tnx_df)

  signal, confidence, ml_up_prob = predict_signal(
      df, conf_threshold, news_score, news_weight
  )
  latest = df.iloc[-1]
  candle_time = str(df.index[-1])
  entry = float(latest["Close"])
  atr = float(latest["ATR"])
  sl_dist = atr * atr_sl_mult
  tp_dist = sl_dist * risk_reward
  units = risk_amount / sl_dist if sl_dist > 0 else 0
  news_mood = (
      "BULLISH"
      if news_score >= 0.05
      else ("BEARISH" if news_score <= -0.05 else "NEUTRAL")
  )

  # Detect NEW entry signal change
  is_new_signal = signal in ["BUY", "SELL"] and (
      signal != st.session_state.last_signal
      or candle_time != st.session_state.last_candle_time
  )
  if is_new_signal:
    st.toast(f"NEW {signal} SIGNAL at ${entry:,.2f}!", icon="🚨")
    st.session_state.last_signal = signal
    st.session_state.last_candle_time = candle_time

  if signal == "BUY":
    bg_color, txt_color = "rgba(16, 185, 129, 0.18)", "#34d399"
    sl, tp1, tp2 = entry - sl_dist, entry + tp_dist * 0.5, entry + tp_dist
  elif signal == "SELL":
    bg_color, txt_color = "rgba(239, 68, 68, 0.18)", "#f87171"
    sl, tp1, tp2 = entry + sl_dist, entry - tp_dist * 0.5, entry - tp_dist
  else:
    bg_color, txt_color = "rgba(156, 163, 175, 0.15)", "#d1d5db"
    sl = tp1 = tp2 = None

  st.caption(
      f"Last checked: **{datetime.now().strftime('%H:%M:%S')}** · Auto-update:"
      f" **{auto_refresh}**"
  )

  st.markdown(
      f"""
        <div class="signal-card" style="background:{bg_color};">
            <div style="font-size:0.85rem; color:#d1d5db;">{ticker} · {timeframe} · {risk_profile}</div>
            <div style="font-size:2.1rem; font-weight:800; color:{txt_color}; margin:4px 0;">{signal}</div>
            <div style="font-size:0.9rem; color:#e5e7eb;">
                Confidence: <b>{confidence:.1f}%</b> &nbsp;|&nbsp; News: <b>{news_mood}</b>
            </div>
        </div>
        """,
      unsafe_allow_html=True,
  )

  if sl is not None:
    st.markdown(
        f"""
            <div class="level-grid">
                <div class="level-box">
                    <div class="level-label">ENTRY PRICE</div>
                    <div class="level-value">${entry:,.2f}</div>
                </div>
                <div class="level-box">
                    <div class="level-label">STOP LOSS (SL)</div>
                    <div class="level-value" style="color:#f87171;">${sl:,.2f}</div>
                </div>
                <div class="level-box">
                    <div class="level-label">TAKE PROFIT 1</div>
                    <div class="level-value" style="color:#34d399;">${tp1:,.2f}</div>
                </div>
                <div class="level-box">
                    <div class="level-label">TAKE PROFIT 2</div>
                    <div class="level-value" style="color:#10b981;">${tp2:,.2f}</div>
                </div>
            </div>
            """,
        unsafe_allow_html=True,
    )
  else:
    st.info(
        f"Price: **${entry:,.2f}** (ATR: ${atr:.2f}). Confidence below"
        f" {conf_threshold}%—waiting for setup."
    )

  st.caption(
      f"Risk: **${risk_amount:,.2f}** ({risk_pct:.2f}%) · Size: **~{units:.2f}"
      f" oz/units** · ML Up Prob: **{ml_up_prob:.1f}%**"
  )

  with st.expander("📲 Send Alert to Telegram"):
    tg_token = st.text_input("Bot Token", type="password", key="tg_token_input")
    tg_chat_id = st.text_input("Chat ID", key="tg_chat_id_input")
    if st.button("Send Signal Now", key="send_tg_btn"):
      if tg_token and tg_chat_id:
        msg = (
            f"*GOLD ({ticker} {timeframe}) - {signal}*\n"
            f"Confidence: `{confidence:.1f}%` | News: {news_mood}\n"
            + (
                f"Entry: `${entry:,.2f}`\nSL: `${sl:,.2f}`\nTP1:"
                f" `${tp1:,.2f}`\nTP2: `${tp2:,.2f}`"
                if sl
                else f"Price: `${entry:,.2f}` (Wait)"
            )
        )
        r = requests.post(
            f"https://api.telegram.org/bot{tg_token}/sendMessage",
            json={"chat_id": tg_chat_id, "text": msg, "parse_mode": "Markdown"},
            timeout=10,
        )
        st.success("Sent!") if r.status_code == 200 else st.error(r.text)
      else:
        st.error("Enter Bot Token and Chat ID.")


# --- Mobile Tabs ---
tab1, tab2, tab3 = st.tabs(["📡 Signal", "📊 Chart", "📰 News"])

with tab1:
  live_signal_panel()

with tab2:
  st.caption(f"Live TradingView: **{tv_symbol}** ({timeframe})")
  render_mobile_tradingview(tv_symbol, tv_interval)

with tab3:
  news_df, news_score = fetch_and_score_gold_news()
  news_mood = (
      "BULLISH"
      if news_score >= 0.05
      else ("BEARISH" if news_score <= -0.05 else "NEUTRAL")
  )
  st.caption(
      f"Live Mood: **{news_mood}** ({news_score:+.3f}) · Weight:"
      f" **{news_weight}%**"
  )
  if news_df.empty:
    st.warning("No headlines available right now.")
  else:
    for _, row in news_df.iterrows():
      color = (
          "#34d399"
          if row["Sentiment"] == "BULLISH"
          else ("#f87171" if row["Sentiment"] == "BEARISH" else "#9ca3af")
      )
      st.markdown(
          f"<div style='padding:8px 0; border-bottom:1px solid"
          f" rgba(255,255,255,0.08);'><span style='color:{color};"
          f" font-weight:700; font-size:0.78rem;'>[{row['Sentiment']}"
          f" {row['Score']:+.2f}]</span> <span"
          f" style='font-size:0.9rem;'>{row['Headline']}</span></div>",
          unsafe_allow_html=True,
      )
