from datetime import datetime, timedelta, timezone
import os
from urllib.parse import quote
import feedparser
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf

MYT = timezone(timedelta(hours=8))

WATCHLIST = [
    ("Gold", "GC=F", "gold price XAUUSD Fed interest rates"),
    ("Bitcoin", "BTC-USD", "bitcoin BTC price crypto market"),
    ("Oil", "CL=F", "crude oil WTI price OPEC supply"),
]

FEATURES = [
    "RSI", "Return_1", "Return_3", "EMA_Diff",
    "Price_vs_EMA50", "MACD_Hist", "DXY_Ret", "TNX_Ret",
]


def fetch_yf(sym, period="60d", interval="1h"):
    df = yf.download(sym, period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def fetch_news_score(query):
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    analyzer = SentimentIntensityAnalyzer()
    scores = [analyzer.polarity_scores(e.get("title", ""))["compound"] for e in feed.entries[:10]]
    return float(np.mean(scores)) if scores else 0.0


def build_features(df, dxy, tnx):
    out = df.copy()
    out["EMA_9"] = out["Close"].ewm(span=9, adjust=False).mean()
    out["EMA_21"] = out["Close"].ewm(span=21, adjust=False).mean()
    out["EMA_50"] = out["Close"].ewm(span=50, adjust=False).mean()
    delta = out["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    out["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    macd = out["Close"].ewm(span=12, adjust=False).mean() - out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD_Hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([
        out["High"] - out["Low"],
        (out["High"] - out["Close"].shift()).abs(),
        (out["Low"] - out["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    out["ATR"] = tr.rolling(14).mean()
    out["Return_1"] = out["Close"].pct_change(1)
    out["Return_3"] = out["Close"].pct_change(3)
    out["EMA_Diff"] = (out["EMA_9"] - out["EMA_21"]) / out["Close"]
    out["Price_vs_EMA50"] = (out["Close"] - out["EMA_50"]) / out["Close"]

    idx = out.index.tz_localize(None) if out.index.tz is not None else out.index
    dxy_idx = dxy.index.tz_localize(None) if dxy.index.tz is not None else dxy.index
    tnx_idx = tnx.index.tz_localize(None) if tnx.index.tz is not None else tnx.index
    out["DXY_Ret"] = pd.Series(dxy["Close"].values, index=dxy_idx).reindex(idx, method="ffill").bfill().pct_change(1).values
    out["TNX_Ret"] = pd.Series(tnx["Close"].values, index=tnx_idx).reindex(idx, method="ffill").bfill().pct_change(1).values
    out["Target"] = (out["Close"].shift(-1) > out["Close"]).astype(int)
    return out.dropna()


def send_tg(token, chat_id, text):
    requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        timeout=10,
    )


def main():
    token = os.getenv("TG_TOKEN", "").strip()
    chat_id = os.getenv("TG_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Missing TG_TOKEN or TG_CHAT_ID.")
        return

    dxy = fetch_yf("DX-Y.NYB", "60d", "1h")
    tnx = fetch_yf("^TNX", "60d", "1h")
    now_myt = datetime.now(MYT).strftime("%Y-%m-%d %I:%M %p MYT")

    for label, ticker, q in WATCHLIST:
        raw = fetch_yf(ticker, "60d", "1h")
        if len(raw) < 80:
            continue
        df = build_features(raw, dxy, tnx)
        model = RandomForestClassifier(n_estimators=180, max_depth=6, class_weight="balanced", random_state=42)
        model.fit(df[FEATURES].iloc[:-1], df["Target"].iloc[:-1])
        ml_up = float(model.predict_proba(df[FEATURES].iloc[[-1]])[0][1])
        news_score = fetch_news_score(q)
        combined = 0.8 * ml_up + 0.2 * ((news_score + 1.0) / 2.0)

        if combined >= 0.54 or combined <= 0.46:
            side = "BUY" if combined >= 0.54 else "SELL"
            conf = combined * 100 if side == "BUY" else (1 - combined) * 100
            entry = float(df["Close"].iloc[-1])
            atr = float(df["ATR"].iloc[-1])
            sl = entry - atr * 1.5 if side == "BUY" else entry + atr * 1.5
            tp = entry + atr * 3.0 if side == "BUY" else entry - atr * 3.0
            msg = (
                f"<b>⚡ Apex Ai Signal Pro [BETA] v4.1</b>\n"
                f"<b>{label}</b> (1h) · <b>{side}</b> (<code>{conf:.1f}%</code>)\n"
                f"Entry <code>${entry:,.2f}</code> · SL <code>${sl:,.2f}</code> · TP <code>${tp:,.2f}</code>\n"
                f"<code>{now_myt}</code>"
            )
            send_tg(token, chat_id, msg)


if __name__ == "__main__":
    main()
