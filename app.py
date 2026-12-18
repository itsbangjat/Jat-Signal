# --- Add to Sidebar ---
st.sidebar.header("5. Auto-Update")
auto_refresh = st.sidebar.selectbox(
    "Check for new signal every",
    ["Off", "1m", "5m", "15m"],
    index=2
)
run_every_val = None if auto_refresh == "Off" else auto_refresh

# --- Track Previous Signal State ---
if "last_signal" not in st.session_state:
    st.session_state.last_signal = None
if "last_candle_time" not in st.session_state:
    st.session_state.last_candle_time = None

# --- Auto-Updating Signal Fragment ---
@st.fragment(run_every=run_every_val)
def live_signal_panel():
    from datetime import datetime

    raw_df = fetch_yf_data(ticker, period, timeframe)
    dxy_df, tnx_df = fetch_macro_context(period, timeframe)
    news_df, news_score = fetch_and_score_gold_news()
    df = add_indicators(raw_df, dxy_df, tnx_df)

    signal, confidence, ml_up_prob = predict_signal(df, conf_threshold, news_score, news_weight)
    latest = df.iloc[-1]
    candle_time = str(df.index[-1])
    entry = float(latest['Close'])
    atr = float(latest['ATR'])
    sl_dist = atr * atr_sl_mult
    tp_dist = sl_dist * risk_reward
    units = risk_amount / sl_dist if sl_dist > 0 else 0
    news_mood = "BULLISH" if news_score >= 0.05 else ("BEARISH" if news_score <= -0.05 else "NEUTRAL")

    # Detect NEW entry signal change
    is_new_signal = (
        signal in ["BUY", "SELL"]
        and (signal != st.session_state.last_signal or candle_time != st.session_state.last_candle_time)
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

    st.caption(f"Last checked: **{datetime.now().strftime('%H:%M:%S')}** · Auto-update: **{auto_refresh}**")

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
        unsafe_allow_html=True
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
            unsafe_allow_html=True
        )
    else:
        st.info(f"Price: **${entry:,.2f}** (ATR: ${atr:.2f}). Confidence below {conf_threshold}%—waiting for setup.")

    st.caption(f"Risk: **${risk_amount:,.2f}** ({risk_pct:.2f}%) · Size: **~{units:.2f} oz/units** · ML Up Prob: **{ml_up_prob:.1f}%**")

with tab1:
    live_signal_panel()
