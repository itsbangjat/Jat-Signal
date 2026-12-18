def get_telegram_credentials():
    token = ""
    chat_id = ""
    try:
        token = str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip()
        chat_id = str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
    except Exception:
        pass

    # Allow runtime override from sidebar inputs if provided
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
        "text": text[:4096],  # Telegram Bot API text limit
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
        f"<b>⚡ APEX AI PRO — NEW {signal}</b>\n"
        f"Asset: <b>{asset_label}</b> ({tf_str}) · <b>{risk_name} Risk</b>\n"
        f"Confidence: <code>{conf:.1f}%</code>\n"
        f"Entry: <code>${entry:,.2f}</code> (RM {entry * usd_myr:,.2f})\n"
        f"SL: <code>${sl:,.2f}</code> | TP1: <code>${tp1:,.2f}</code> | TP2: <code>${tp2:,.2f}</code>\n"
        f"Time: <code>{ts_myt} MYT</code>"
    )
