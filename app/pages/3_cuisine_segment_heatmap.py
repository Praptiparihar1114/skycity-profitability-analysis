import streamlit as st
import plotly.express as px

from data_loader import get_raw_data, get_long_data, apply_sidebar_filters
import analytics as ax

st.set_page_config(page_title="Cuisine & Segment Heatmap", page_icon="🌶️", layout="wide")
st.title("🌶️ Cuisine & Segment Profitability Heatmaps")
st.caption("Which cuisine/segment combinations are margin-resilient vs margin-fragile, per channel")

df = get_raw_data()
long_df = get_long_data()
df_f = apply_sidebar_filters(df, key_prefix="heat")
long_f = long_df[long_df["RestaurantID"].isin(df_f["RestaurantID"])]

dimension = st.radio("Break down by", ["CuisineType", "Segment", "Subregion"], horizontal=True)

pivot = long_f.pivot_table(index=dimension, columns="Channel", values="MarginPct", aggfunc="mean")
pivot = pivot[ax.CHANNELS]
pivot.columns = [ax.CHANNEL_LABELS[c] for c in pivot.columns]

fig = px.imshow(
    pivot.round(1), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn",
    color_continuous_midpoint=0,
    title=f"Average Channel Margin % by {dimension}",
    labels=dict(color="Margin %"),
)
fig.update_layout(height=500)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("Margin-Resilient vs Margin-Fragile Categories")

overall = pivot.mean(axis=1).sort_values(ascending=False)
col1, col2 = st.columns(2)
with col1:
    st.success("**Most margin-resilient (highest avg. margin across all 4 channels):**")
    for name, val in overall.head(3).items():
        st.write(f"- **{name}** — {val:.1f}% avg margin")
with col2:
    st.error("**Most margin-fragile (lowest avg. margin across all 4 channels):**")
    for name, val in overall.tail(3).items():
        st.write(f"- **{name}** — {val:.1f}% avg margin")

st.markdown("---")
st.subheader("Profit-per-Order Heatmap")
pivot2 = long_f.pivot_table(index=dimension, columns="Channel", values="ProfitPerOrder", aggfunc="mean")
pivot2 = pivot2[ax.CHANNELS]
pivot2.columns = [ax.CHANNEL_LABELS[c] for c in pivot2.columns]

fig2 = px.imshow(
    pivot2.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn",
    color_continuous_midpoint=0,
    title=f"Average Net Profit per Order ($) by {dimension}",
    labels=dict(color="$/order"),
)
fig2.update_layout(height=500)
st.plotly_chart(fig2, use_container_width=True)