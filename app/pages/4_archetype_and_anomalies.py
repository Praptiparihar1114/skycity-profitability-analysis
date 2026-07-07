import streamlit as st
import plotly.express as px
import pandas as pd

from data_loader import get_raw_data, get_clusters, get_driver_importance, get_anomalies, apply_sidebar_filters
import analytics as ax

st.set_page_config(page_title="Archetypes & Risk", page_icon="🧠", layout="wide")
st.title("🧠 Profitability Archetypes, Drivers & Anomalies")
st.caption("Machine learning layer: clustering restaurants into behavioral profiles, explaining Self-Delivery efficiency, and auto-flagging loss-prone channel strategies")

df = get_raw_data()
clustered, profile = get_clusters()
df_f = apply_sidebar_filters(df, key_prefix="ml")
clustered_f = clustered[clustered["RestaurantID"].isin(df_f["RestaurantID"])]

st.subheader("1 · Profitability Archetypes (K-Means Clustering)")
st.markdown("""
Each restaurant is clustered on its **margin profile across all 3 economic modes**
(in-store, aggregator, self-delivery) plus its **volume mix**. Restaurants that
"look the same" financially — regardless of what they sell — land in the same
archetype. This turns 256 individual P&Ls into a handful of strategic groups.
""")

counts = clustered_f["ArchetypeName"].value_counts().reset_index()
counts.columns = ["Archetype", "Count"]
fig = px.bar(counts, x="Count", y="Archetype", orientation="h", title="Branches per Archetype",
             color="Archetype", color_discrete_sequence=px.colors.qualitative.Bold)
fig.update_layout(showlegend=False)
st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    profile[["InStore", "Aggregator", "SelfDelivery", "InStoreShare", "SD_share", "ArchetypeName"]]
    .rename(columns={
        "InStore": "In-Store Margin %", "Aggregator": "Aggregator Margin %", "SelfDelivery": "Self-Delivery Margin %",
        "InStoreShare": "In-Store Order Share", "SD_share": "Self-Delivery Order Share",
    }),
    use_container_width=True,
)

selected_archetype = st.selectbox("Drill into an archetype", sorted(clustered_f["ArchetypeName"].unique()))
detail = clustered_f[clustered_f["ArchetypeName"] == selected_archetype]
st.write(f"**{len(detail)} branches** · Top cuisines: " +
         ", ".join(detail["CuisineType"].value_counts().head(3).index.tolist()))
st.dataframe(
    detail[["RestaurantName", "CuisineType", "Segment", "Subregion", "MonthlyOrders"]].head(15),
    use_container_width=True,
)

st.markdown("---")
st.subheader("2 · What Drives Self-Delivery Efficiency? (Random Forest Feature Importance)")
st.markdown("""
Self-Delivery ROI is fully determined by the dataset's own formula — so this isn't
used to *predict* ROI (we already know it exactly). It's used to answer a genuinely
open question: **among all the operational levers a restaurant controls, which ones
actually move the needle on self-delivery efficiency?**
""")

importance, r2 = get_driver_importance()
top_importance = importance.head(8).sort_values()
fig2 = px.bar(
    x=top_importance.values, y=top_importance.index, orientation="h",
    title=f"Top Drivers of Self-Delivery ROI (model fit R²={r2:.2f})",
    labels={"x": "Relative Importance", "y": ""},
    color_discrete_sequence=["#636EFA"],
)
st.plotly_chart(fig2, use_container_width=True)
st.caption(
    "DeliveryRadiusKM and DeliveryCostPerOrder dominating means: restaurants offering "
    "wide delivery radii at low fixed per-order delivery cost see the best self-delivery "
    "returns — cuisine and subregion barely matter once cost structure is accounted for."
)

st.markdown("---")
st.subheader("3 · Anomaly Detection — Structurally Broken Channel Economics")
st.markdown("""
An **Isolation Forest** is run *separately within each channel* (so a Self-Delivery
row is only ever compared to other Self-Delivery rows — comparing across channels
would flag every Self-Delivery row as "weird" purely because its cost structure is
categorically different). This surfaces the "loss-prone channel strategy" cases the
brief calls for — automatically, instead of eyeballing 1,696 rows.
""")

anomalies = get_anomalies()
anomalies_f = anomalies[anomalies["RestaurantID"].isin(df_f["RestaurantID"])]

channel_pick = st.selectbox("Channel", ax.CHANNELS, format_func=lambda c: ax.CHANNEL_LABELS[c], key="anomaly_channel")
sub = anomalies_f[anomalies_f["Channel"] == channel_pick]
flagged = sub[sub["IsAnomaly"]].sort_values("AnomalyScore")

fig3 = px.scatter(
    sub, x="Orders", y="ProfitPerOrder", color="IsAnomaly",
    hover_data=["RestaurantName", "CuisineType", "Segment"],
    title=f"{ax.CHANNEL_LABELS[channel_pick]} — Flagged Outliers (red = anomalous)",
    color_discrete_map={True: "#EF553B", False: "#636EFA"},
)
st.plotly_chart(fig3, use_container_width=True)

st.warning(f"⚠️ **{len(flagged)} of {len(sub)}** branches flagged as anomalous on this channel.")
st.dataframe(
    flagged[["RestaurantName", "CuisineType", "Segment", "Subregion", "ProfitPerOrder", "MarginPct"]].head(20),
    use_container_width=True,
)