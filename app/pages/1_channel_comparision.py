import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from data_loader import get_raw_data, get_long_data, apply_sidebar_filters
import analytics as ax

st.set_page_config(page_title="Channel Comparison", page_icon="📊", layout="wide")
st.title("📊 Channel-Wise Profit Comparison")
st.caption("Net Profit per Order · Channel Margin (%) · Commission Drag Index · Self-Delivery ROI")

df = get_raw_data()
long_df = get_long_data()
df_f = apply_sidebar_filters(df, key_prefix="ch")
long_f = long_df[long_df["RestaurantID"].isin(df_f["RestaurantID"])]

# ---- KPI definitions, shown once so the numbers are never a mystery -----
with st.expander("ℹ️ How each KPI on this page is calculated", expanded=False):
    st.markdown("""
| KPI | Formula | What it tells you |
|---|---|---|
| **Net Profit per Order** | `Channel Net Profit ÷ Channel Orders` | True per-transaction efficiency, independent of volume |
| **Channel Margin %** | `Channel Net Profit ÷ Channel Revenue × 100` | Profitability strength as a % of sales |
| **Commission Drag Index** | `Commission Paid ÷ Pre-Commission Margin × 100` | % of the profit that *existed before commission* which the commission fee then wipes out. Only applies to Uber Eats / DoorDash. |
| **Self-Delivery ROI** | `Self-Delivery Net Profit ÷ Self-Delivery Logistics Cost` | Return generated per $1 spent running in-house delivery |
""")

# ---- Channel-level summary table ----------------------------------------
agg = long_f.groupby("Channel").agg(
    Orders=("Orders", "sum"),
    Revenue=("Revenue", "sum"),
    NetProfit=("NetProfit", "sum"),
).reset_index()
agg["ProfitPerOrder"] = agg["NetProfit"] / agg["Orders"]
agg["MarginPct"] = agg["NetProfit"] / agg["Revenue"] * 100
agg["ChannelLabel"] = agg["Channel"].map(ax.CHANNEL_LABELS)
agg = agg.sort_values("ProfitPerOrder", ascending=False)

cols = st.columns(4)
for i, (_, row) in enumerate(agg.iterrows()):
    with cols[i]:
        st.metric(
            row["ChannelLabel"],
            f"${row['ProfitPerOrder']:.2f} /order",
            f"{row['MarginPct']:.1f}% margin",
        )

st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    fig = px.bar(
        agg, x="ChannelLabel", y="ProfitPerOrder", color="ChannelLabel",
        title="Net Profit per Order — the fair comparison",
        text_auto=".2f", color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="$ per order")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.bar(
        agg, x="ChannelLabel", y="MarginPct", color="ChannelLabel",
        title="Channel Margin %",
        text_auto=".1f", color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Margin %")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ---- Commission Drag Index -----------------------------------------------
st.subheader("Commission Drag Index — Uber Eats vs DoorDash")
drag = long_f[long_f["Channel"].isin(["UberEats", "DoorDash"])].dropna(subset=["CommissionDragIndex"])
drag_agg = drag.groupby(["Channel", "CuisineType"])["CommissionDragIndex"].mean().reset_index()
drag_agg["ChannelLabel"] = drag_agg["Channel"].map(ax.CHANNEL_LABELS)

fig = px.bar(
    drag_agg, x="CuisineType", y="CommissionDragIndex", color="ChannelLabel", barmode="group",
    title="Average % of Pre-Commission Margin Wiped Out by Commission, per Cuisine",
    color_discrete_sequence=["#EF553B", "#636EFA"],
)
fig.update_layout(yaxis_title="Commission Drag Index (%)", xaxis_title="Cuisine")
st.plotly_chart(fig, use_container_width=True)
st.caption(
    "A higher bar means commission is destroying a larger share of that cuisine's "
    "pre-commission profitability — these are the strongest cases for aggregator "
    "fee renegotiation."
)

st.markdown("---")

# ---- Self Delivery ROI distribution --------------------------------------
st.subheader("Self-Delivery ROI Distribution")
sd = long_f[long_f["Channel"] == "SelfDelivery"].copy()
sd_roi = df_f.set_index("RestaurantID")["SelfDeliveryNetProfit"] / df_f.set_index("RestaurantID")["SD_DeliveryTotalCost"]
fig = px.histogram(
    sd_roi, nbins=40, title="Self-Delivery Return on Logistics Spend (Net Profit ÷ Delivery Cost)",
    color_discrete_sequence=["#00CC96"],
)
fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Breakeven")
fig.update_layout(xaxis_title="Self-Delivery ROI", yaxis_title="Number of Branches", showlegend=False)
st.plotly_chart(fig, use_container_width=True)

below_zero = (sd_roi < 0).sum()
st.warning(f"⚠️ **{below_zero} of {len(sd_roi)}** branches in view are running Self-Delivery at a net loss.")