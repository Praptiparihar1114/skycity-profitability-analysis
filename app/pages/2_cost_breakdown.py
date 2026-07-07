import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from data_loader import get_raw_data, apply_sidebar_filters
import analytics as ax

st.set_page_config(page_title="Cost Breakdown", page_icon="🧾", layout="wide")
st.title("🧾 Cost Component Decomposition")
st.caption("COGS · OPEX · Commission Drag · Delivery Logistics — where every revenue dollar actually goes")

df = get_raw_data()
df_f = apply_sidebar_filters(df, key_prefix="cost")

channel = st.selectbox("Choose a channel to decompose", ax.CHANNELS, format_func=lambda c: ax.CHANNEL_LABELS[c])

revenue = df_f[f"{channel}Revenue"].sum()
cogs = (df_f[f"{channel}Revenue"] * df_f["COGSRate"]).sum()
opex = (df_f[f"{channel}Revenue"] * df_f["OPEXRate"]).sum()

if channel in ("UberEats", "DoorDash"):
    commission = (df_f[f"{channel}Revenue"] * df_f["CommissionRate"]).sum()
    delivery_cost = 0
else:
    commission = 0
    delivery_cost = df_f["SD_DeliveryTotalCost"].sum() if channel == "SelfDelivery" else 0

net_profit = revenue - cogs - opex - commission - delivery_cost

# ---- Waterfall chart -----------------------------------------------------
labels = ["Gross Revenue", "− COGS", "− OPEX"]
values = [revenue, -cogs, -opex]
measures = ["absolute", "relative", "relative"]

if commission > 0:
    labels.append("− Commission")
    values.append(-commission)
    measures.append("relative")
if delivery_cost > 0:
    labels.append("− Delivery Logistics")
    values.append(-delivery_cost)
    measures.append("relative")

labels.append("= Net Profit")
values.append(net_profit)
measures.append("total")

fig = go.Figure(go.Waterfall(
    x=labels,
    y=values,
    measure=measures,
    text=[f"${v:,.0f}" for v in values],
    textposition="outside",
    connector={"line": {"color": "rgba(120,120,120,0.4)"}},
    decreasing={"marker": {"color": "#EF553B"}},
    increasing={"marker": {"color": "#00CC96"}},
    totals={"marker": {"color": "#636EFA"}},
))
fig.update_layout(title=f"{ax.CHANNEL_LABELS[channel]} — Revenue-to-Profit Waterfall", showlegend=False, height=500)
st.plotly_chart(fig, use_container_width=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Gross Revenue", f"${revenue:,.0f}")
c2.metric("COGS + OPEX", f"${cogs+opex:,.0f}", f"{(cogs+opex)/revenue*100:.1f}% of revenue")
c3.metric("Commission / Delivery Cost", f"${commission+delivery_cost:,.0f}",
          f"{(commission+delivery_cost)/revenue*100:.1f}% of revenue" if revenue else "n/a")
c4.metric("Net Profit", f"${net_profit:,.0f}", f"{net_profit/revenue*100:.1f}% margin" if revenue else "n/a")

st.markdown("---")
st.subheader("Cost Structure Comparison Across All 4 Channels")

rows = []
for ch in ax.CHANNELS:
    rev = df_f[f"{ch}Revenue"].sum()
    cogs_c = (df_f[f"{ch}Revenue"] * df_f["COGSRate"]).sum()
    opex_c = (df_f[f"{ch}Revenue"] * df_f["OPEXRate"]).sum()
    comm_c = (df_f[f"{ch}Revenue"] * df_f["CommissionRate"]).sum() if ch in ("UberEats", "DoorDash") else 0
    deliv_c = df_f["SD_DeliveryTotalCost"].sum() if ch == "SelfDelivery" else 0
    rows.append({
        "Channel": ax.CHANNEL_LABELS[ch],
        "COGS %": cogs_c / rev * 100,
        "OPEX %": opex_c / rev * 100,
        "Commission %": comm_c / rev * 100,
        "Delivery Logistics %": deliv_c / rev * 100,
        "Net Margin %": (rev - cogs_c - opex_c - comm_c - deliv_c) / rev * 100,
    })

comp_df = pd.DataFrame(rows)
melt = comp_df.melt(id_vars="Channel", value_vars=["COGS %", "OPEX %", "Commission %", "Delivery Logistics %"],
                     var_name="Cost Component", value_name="Percent of Revenue")

import plotly.express as px
fig2 = px.bar(
    melt, x="Channel", y="Percent of Revenue", color="Cost Component", barmode="stack",
    title="Cost Structure as % of Revenue, All Channels",
    color_discrete_sequence=px.colors.qualitative.Safe,
)
st.plotly_chart(fig2, use_container_width=True)

st.dataframe(comp_df.set_index("Channel").round(1), use_container_width=True)