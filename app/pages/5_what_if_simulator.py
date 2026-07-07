import streamlit as st
import plotly.express as px
import pandas as pd

from data_loader import get_raw_data, apply_sidebar_filters
import analytics as ax

st.set_page_config(page_title="What-If Simulator", page_icon="🎛️", layout="wide")
st.title("🎛️ Live What-If Scenario Simulator")
st.caption("Adjust commission rate, delivery cost, and forward months to see recalculated profitability — instantly, exactly, no approximation.")

df = get_raw_data()
df_f = apply_sidebar_filters(df, key_prefix="whatif")

st.info(
    "This dataset is a **single-month snapshot**, not a time series — so this tool "
    "does honest **scenario projection**, not statistical forecasting. Months-forward "
    "compounds the dataset's own `GrowthFactor`; commission/delivery sliders recompute "
    "net profit from the exact formulas, not a fitted model."
)

c1, c2, c3 = st.columns(3)
with c1:
    commission_delta = st.slider("Commission rate change (percentage points)", -10.0, 10.0, 0.0, 0.5) / 100
with c2:
    delivery_cost_delta = st.slider("Delivery cost per order change ($)", -3.0, 3.0, 0.0, 0.25)
with c3:
    months_forward = st.slider("Months forward (applies GrowthFactor)", 0, 12, 0, 1)

scenario = ax.apply_what_if(df_f, commission_delta, delivery_cost_delta, months_forward)

baseline_profit = df_f[["InStoreNetProfit", "UberEatsNetProfit", "DoorDashNetProfit", "SelfDeliveryNetProfit"]].sum().sum()
scenario_profit = scenario[[
    "Scenario_InStoreNetProfit", "Scenario_UberEatsNetProfit",
    "Scenario_DoorDashNetProfit", "Scenario_SelfDeliveryNetProfit"
]].sum().sum()

delta = scenario_profit - baseline_profit
st.markdown("---")
c1, c2, c3 = st.columns(3)
c1.metric("Baseline Total Net Profit", f"${baseline_profit:,.0f}")
c2.metric("Scenario Total Net Profit", f"${scenario_profit:,.0f}", f"{delta:+,.0f}")
c3.metric("% Change", f"{delta/baseline_profit*100:+.1f}%" if baseline_profit else "n/a")

st.markdown("---")
st.subheader("Channel-by-Channel Impact")

rows = []
channel_map = {
    "InStore": ("InStoreNetProfit", "Scenario_InStoreNetProfit"),
    "UberEats": ("UberEatsNetProfit", "Scenario_UberEatsNetProfit"),
    "DoorDash": ("DoorDashNetProfit", "Scenario_DoorDashNetProfit"),
    "SelfDelivery": ("SelfDeliveryNetProfit", "Scenario_SelfDeliveryNetProfit"),
}
for ch, (base_col, scen_col) in channel_map.items():
    rows.append({
        "Channel": ax.CHANNEL_LABELS[ch],
        "Baseline Profit": df_f[base_col].sum(),
        "Scenario Profit": scenario[scen_col].sum(),
    })
comp = pd.DataFrame(rows)
comp_melt = comp.melt(id_vars="Channel", var_name="Case", value_name="Net Profit")

fig = px.bar(
    comp_melt, x="Channel", y="Net Profit", color="Case", barmode="group",
    title="Baseline vs Scenario Net Profit by Channel",
    color_discrete_sequence=["#636EFA", "#00CC96"],
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("Self-Delivery Breakeven Finder")
st.markdown("At what delivery cost per order does Self-Delivery stop beating (or start beating) the aggregator channels, on average?")

test_costs = pd.Series([round(x, 2) for x in list(pd.Series(range(0, 800, 10)) / 100)])
breakeven_rows = []
for tc in test_costs:
    delta_cost = tc - df_f["DeliveryCostPerOrder"].mean()
    scen = ax.apply_what_if(df_f, 0.0, delta_cost, 0)
    sd_profit_per_order = scen["Scenario_SelfDeliveryNetProfit"].sum() / scen["Scenario_SelfDeliveryOrders"].sum()
    breakeven_rows.append({"DeliveryCostPerOrder": tc, "SelfDeliveryProfitPerOrder": sd_profit_per_order})

breakeven_df = pd.DataFrame(breakeven_rows)
agg_baseline = df_f[["UberEatsNetProfit", "DoorDashNetProfit"]].sum().sum() / df_f[["UberEatsOrders", "DoorDashOrders"]].sum().sum()

fig2 = px.line(breakeven_df, x="DeliveryCostPerOrder", y="SelfDeliveryProfitPerOrder",
               title="Self-Delivery Profit/Order vs. Delivery Cost/Order (aggregator average shown as reference line)")
fig2.add_hline(y=agg_baseline, line_dash="dash", line_color="red",
               annotation_text=f"Aggregator avg profit/order (${agg_baseline:.2f})")
fig2.add_hline(y=0, line_dash="dot", line_color="gray", annotation_text="Breakeven")
st.plotly_chart(fig2, use_container_width=True) 