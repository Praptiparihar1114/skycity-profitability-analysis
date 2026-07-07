"""
Shared, cached data layer for the Streamlit app.
Every page imports from here so the (relatively expensive) clustering /
driver-analysis / anomaly-detection steps only run once per session,
not once per page.
"""

import streamlit as st
import analytics as ax

import os
DATA_PATH = os.path.join(os.path.dirname(__file__), "skycity_restaurants.csv")


@st.cache_data
def get_raw_data():
    return ax.load_data(DATA_PATH)


@st.cache_data
def get_long_data():
    df = get_raw_data()
    return ax.build_channel_metrics(df)


@st.cache_data
def get_restaurant_summary():
    df = get_raw_data()
    long_df = get_long_data()
    return ax.build_restaurant_summary(df, long_df)


@st.cache_data
def get_clusters():
    df = get_raw_data()
    long_df = get_long_data()
    clustered, profile, _ = ax.build_profitability_archetypes(df, long_df)
    return clustered, profile


@st.cache_data
def get_driver_importance():
    df = get_raw_data()
    summary = get_restaurant_summary()
    importance, r2 = ax.self_delivery_driver_importance(df, summary)
    return importance, r2


@st.cache_data
def get_anomalies():
    long_df = get_long_data()
    return ax.flag_anomalous_channels(long_df)


@st.cache_data
def get_what_if(commission_delta, delivery_cost_delta, months_forward):
    df = get_raw_data()
    return ax.apply_what_if(df, commission_delta, delivery_cost_delta, months_forward)


def apply_sidebar_filters(df, key_prefix=""):
    """Shared cuisine/segment/subregion filter widgets, used on every page."""
    st.sidebar.markdown("### Filters")
    cuisines = st.sidebar.multiselect(
        "Cuisine Type", sorted(df["CuisineType"].unique()),
        default=list(df["CuisineType"].unique()), key=f"{key_prefix}_cuisine"
    )
    segments = st.sidebar.multiselect(
        "Segment", sorted(df["Segment"].unique()),
        default=list(df["Segment"].unique()), key=f"{key_prefix}_segment"
    )
    subregions = st.sidebar.multiselect(
        "Subregion", sorted(df["Subregion"].unique()),
        default=list(df["Subregion"].unique()), key=f"{key_prefix}_subregion"
    )
    filtered = df[
        df["CuisineType"].isin(cuisines)
        & df["Segment"].isin(segments)
        & df["Subregion"].isin(subregions)
    ]
    return filtered