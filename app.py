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
