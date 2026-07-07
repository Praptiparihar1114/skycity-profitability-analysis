import streamlit as st
import plotly.express as px
import pandas as pd

from data_loader import get_raw_data, get_long_data, get_restaurant_summary, apply_sidebar_filters
import analytics as ax

st.set_page_config(
    page_title="SkyCity Auckland | Channel Profitability",
    page_icon="🍽️",
    layout="wide",
)

# ---- light custom styling ----------------------------------------------
st.markdown("""
<style>
    .metric-card {
        background: #ffffff10;
        border-radius: 10px;
        padding: 1rem;
    }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    h1, h2, h3 { font-weight: 650; }
</style>
""", unsafe_allow_html=True)

st.title("🍽️ SkyCity Auckland Restaurants & Bars")
st.caption("Cost Structure & Channel-Wise Profitability Analysis · Multi-Channel Restaurant Intelligence")

df = get_raw_data()
long_df = get_long_data()
summary = get_restaurant_summary()

df_f = apply_sidebar_filters(df, key_prefix="home")
ids_f = df_f["RestaurantID"]
long_f = long_df[long_df["RestaurantID"].isin(ids_f)]

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(df_f)}** of {len(df)} restaurant branches")

# ---- headline KPIs -------------------------------------------------------
total_revenue = df_f[["InStoreRevenue", "UberEatsRevenue", "DoorDashRevenue", "SelfDeliveryRevenue"]].sum().sum()
total_profit = df_f[["InStoreNetProfit", "UberEatsNetProfit", "DoorDashNetProfit", "SelfDeliveryNetProfit"]].sum().sum()
total_orders = df_f["MonthlyOrders"].sum()
overall_margin = total_profit / total_revenue * 100 if total_revenue else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Branches in view", f"{len(df_f):,}")
c2.metric("Total Monthly Revenue", f"${total_revenue:,.0f}")
c3.metric("Total Net Profit", f"${total_profit:,.0f}")
c4.metric("Blended Margin", f"{overall_margin:.1f}%")

st.markdown("---")

# ---- channel comparison headline chart -----------------------------------
st.subheader("Channel-Wise Profitability at a Glance")

channel_agg = long_f.groupby("Channel").agg(
    TotalRevenue=("Revenue", "sum"),
    TotalProfit=("NetProfit", "sum"),
    TotalOrders=("Orders", "sum"),
).reset_index()
channel_agg["MarginPct"] = channel_agg["TotalProfit"] / channel_agg["TotalRevenue"] * 100
channel_agg["ProfitPerOrder"] = channel_agg["TotalProfit"] / channel_agg["TotalOrders"]
channel_agg["ChannelLabel"] = channel_agg["Channel"].map(ax.CHANNEL_LABELS)
channel_agg = channel_agg.sort_values("TotalProfit", ascending=False)

colA, colB = st.columns(2)

with colA:
    fig = px.bar(
        channel_agg, x="ChannelLabel", y="TotalProfit", color="ChannelLabel",
        title="Total Net Profit by Channel",
        text_auto=".2s",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(showlegend=False, yaxis_title="Net Profit ($)", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

with colB:
    fig2 = px.bar(
        channel_agg, x="ChannelLabel", y="ProfitPerOrder", color="ChannelLabel",
        title="Net Profit per Order by Channel (true efficiency)",
        text_auto=".2f",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig2.update_layout(showlegend=False, yaxis_title="Profit per Order ($)", xaxis_title="")
    st.plotly_chart(fig2, use_container_width=True)

st.info(
    "💡 **Why two charts?** Total profit rewards volume; profit-per-order reveals "
    "true efficiency. A channel can top the left chart purely by having the most "
    "orders while quietly being the weakest performer on the right — that gap "
    "*is* the commission-drag story this project is built to surface."
)

st.markdown("---")
st.subheader("Revenue vs. Profit — where does the money actually go?")

waterfall_data = []
for _, row in channel_agg.iterrows():
    waterfall_data.append({"Channel": row["ChannelLabel"], "Type": "Revenue", "Amount": row["TotalRevenue"]})
    waterfall_data.append({"Channel": row["ChannelLabel"], "Type": "Net Profit", "Amount": row["TotalProfit"]})
    waterfall_data.append({"Channel": row["ChannelLabel"], "Type": "Costs Absorbed", "Amount": row["TotalRevenue"] - row["TotalProfit"]})

wdf = pd.DataFrame(waterfall_data)
wdf = wdf[wdf["Type"] != "Revenue"]
fig3 = px.bar(
    wdf, x="Channel", y="Amount", color="Type", barmode="stack",
    title="Revenue Split: Net Profit vs. Costs Absorbed (COGS + OPEX + Commission/Delivery)",
    color_discrete_map={"Net Profit": "#2ca02c", "Costs Absorbed": "#d62728"},
)
st.plotly_chart(fig3, use_container_width=True)

st.markdown("""
---
**Navigate using the sidebar** for margin waterfalls, cost decomposition, cuisine/segment
heatmaps, profitability archetypes, anomaly flags, and the live what-if simulator.
""")