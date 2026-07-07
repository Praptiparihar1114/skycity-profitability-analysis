"""
SkyCity Auckland Restaurants & Bars
Cost Structure & Channel-Wise Profitability Analysis
Core Analytics Engine

This module is the single source of truth for every number shown in the
research paper AND the Streamlit dashboard. Nothing is calculated twice in
two different places -- both consume this module -- so the paper and the
app can never silently disagree with each other.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, IsolationForest

CHANNELS = ["InStore", "UberEats", "DoorDash", "SelfDelivery"]

CHANNEL_LABELS = {
    "InStore": "In-Store",
    "UberEats": "Uber Eats",
    "DoorDash": "DoorDash",
    "SelfDelivery": "Self-Delivery",
}


# --------------------------------------------------------------------------
# 1. LOAD + VALIDATE
# --------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def validate_profit_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recomputes each channel's net profit from first principles and compares
    it to the value supplied in the dataset. Returns a small summary table
    of the max absolute discrepancy per channel (used once in the paper as
    an audit step, not part of the main pipeline).
    """
    checks = {}

    calc_instore = df["InStoreRevenue"] * (1 - df["COGSRate"] - df["OPEXRate"])
    checks["InStore"] = (calc_instore - df["InStoreNetProfit"]).abs().max()

    calc_ue = df["UberEatsRevenue"] * (1 - df["COGSRate"] - df["OPEXRate"] - df["CommissionRate"])
    checks["UberEats"] = (calc_ue - df["UberEatsNetProfit"]).abs().max()

    calc_dd = df["DoorDashRevenue"] * (1 - df["COGSRate"] - df["OPEXRate"] - df["CommissionRate"])
    checks["DoorDash"] = (calc_dd - df["DoorDashNetProfit"]).abs().max()

    calc_sd = df["SelfDeliveryRevenue"] * (1 - df["COGSRate"] - df["OPEXRate"]) - df["SD_DeliveryTotalCost"]
    checks["SelfDelivery"] = (calc_sd - df["SelfDeliveryNetProfit"]).abs().max()

    return pd.DataFrame.from_dict(checks, orient="index", columns=["max_abs_discrepancy"])


# --------------------------------------------------------------------------
# 2. FEATURE ENGINEERING -- per-channel, per-order normalized metrics
# --------------------------------------------------------------------------

def build_channel_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reshapes the wide (one-row-per-restaurant) table into a long table with
    one row per (restaurant, channel), carrying normalized profitability
    metrics. This long format is what almost every downstream analysis,
    chart, and KPI in the app is built on.
    """
    df = df.copy()

    orders_col = {
        "InStore": "InStoreOrders",
        "UberEats": "UberEatsOrders",
        "DoorDash": "DoorDashOrders",
        "SelfDelivery": "SelfDeliveryOrders",
    }
    revenue_col = {
        "InStore": "InStoreRevenue",
        "UberEats": "UberEatsRevenue",
        "DoorDash": "DoorDashRevenue",
        "SelfDelivery": "SelfDeliveryRevenue",
    }
    profit_col = {
        "InStore": "InStoreNetProfit",
        "UberEats": "UberEatsNetProfit",
        "DoorDash": "DoorDashNetProfit",
        "SelfDelivery": "SelfDeliveryNetProfit",
    }

    frames = []
    id_cols = ["RestaurantID", "RestaurantName", "CuisineType", "Segment",
               "Subregion", "GrowthFactor", "COGSRate", "OPEXRate",
               "CommissionRate", "DeliveryRadiusKM", "DeliveryCostPerOrder"]

    for ch in CHANNELS:
        sub = df[id_cols].copy()
        sub["Channel"] = ch
        sub["Orders"] = df[orders_col[ch]]
        sub["Revenue"] = df[revenue_col[ch]]
        sub["NetProfit"] = df[profit_col[ch]]
        frames.append(sub)

    long_df = pd.concat(frames, ignore_index=True)

    # Core normalized KPIs -- safe division (avoid div-by-zero on Orders=0)
    long_df["ProfitPerOrder"] = np.where(
        long_df["Orders"] > 0, long_df["NetProfit"] / long_df["Orders"], np.nan
    )
    long_df["MarginPct"] = np.where(
        long_df["Revenue"] > 0, long_df["NetProfit"] / long_df["Revenue"] * 100, np.nan
    )

    # Commission Drag Index: only meaningful for aggregator channels.
    # Defined as: commission paid / pre-commission gross margin.
    # i.e. "of the profit that existed BEFORE commission, what % did the
    # commission fee wipe out?" -- this is more informative than the raw
    # commission rate because the SAME commission rate hurts a thin-margin
    # cafe far more than a fat-margin restaurant.
    pre_commission_margin = long_df["Revenue"] * (1 - (long_df["COGSRate"] + long_df["OPEXRate"]))
    commission_paid = np.where(
        long_df["Channel"].isin(["UberEats", "DoorDash"]),
        long_df["Revenue"] * long_df["CommissionRate"],
        0.0,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        drag = np.where(pre_commission_margin > 0, commission_paid / pre_commission_margin * 100, np.nan)
    long_df["CommissionDragIndex"] = np.where(
        long_df["Channel"].isin(["UberEats", "DoorDash"]), drag, np.nan
    )

    return long_df


def build_restaurant_summary(df: pd.DataFrame, long_df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per restaurant: which channel is the best/worst performer,
    Self-Delivery ROI, and a Profit Volatility Score (coefficient of
    variation of per-order profit across its 4 channels). A high volatility
    score means a restaurant's channels are wildly inconsistent in
    profitability -- a real operational risk signal.
    """
    piv_profit = long_df.pivot(index="RestaurantID", columns="Channel", values="ProfitPerOrder")
    piv_margin = long_df.pivot(index="RestaurantID", columns="Channel", values="MarginPct")

    summary = df[["RestaurantID", "RestaurantName", "CuisineType", "Segment",
                  "Subregion", "MonthlyOrders"]].set_index("RestaurantID").copy()

    summary["BestChannel"] = piv_profit.idxmax(axis=1)
    summary["WorstChannel"] = piv_profit.idxmin(axis=1)
    summary["ProfitSpread"] = piv_profit.max(axis=1) - piv_profit.min(axis=1)

    # Self-Delivery ROI: net profit generated per $1 spent on delivery logistics
    sd_profit = df.set_index("RestaurantID")["SelfDeliveryNetProfit"]
    sd_cost = df.set_index("RestaurantID")["SD_DeliveryTotalCost"]
    summary["SelfDeliveryROI"] = sd_profit / sd_cost

    # Profit Volatility Score = coefficient of variation of per-order profit
    # across the restaurant's own 4 channels (mean-centered, so it's
    # comparable across restaurants of different sizes)
    row_mean = piv_profit.mean(axis=1)
    row_std = piv_profit.std(axis=1)
    summary["ProfitVolatilityScore"] = (row_std / row_mean.abs()).replace([np.inf, -np.inf], np.nan)

    summary["AvgMarginPct"] = piv_margin.mean(axis=1)

    return summary.reset_index()


# --------------------------------------------------------------------------
# 3. CLUSTERING -- profitability archetypes
# --------------------------------------------------------------------------

ARCHETYPE_LABELS = {
    0: "Archetype A",
    1: "Archetype B",
    2: "Archetype C",
    3: "Archetype D",
}


def build_profitability_archetypes(df: pd.DataFrame, long_df: pd.DataFrame, n_clusters: int = 4, random_state: int = 42):
    """
    K-Means clustering on each restaurant's channel margin profile.

    Note: UberEats and DoorDash margins are numerically identical for a
    given restaurant in this dataset (both are driven off the single
    CommissionRate column), so they're collapsed into one "Aggregator"
    margin feature to avoid a redundant, double-weighted dimension. The
    features used are: InStore margin, Aggregator margin, SelfDelivery
    margin, plus InStoreShare, AggregatorShare (UE+DD), SD_share.

    Restaurants with similar profitability "shape" land in the same
    cluster. This turns 256 individual restaurants into ~4 actionable
    archetypes a stakeholder can reason about directly.

    Returns (labeled_dataframe, cluster_profile_table, fitted_model)
    """
    margin_piv = long_df.pivot(index="RestaurantID", columns="Channel", values="MarginPct")
    margin_piv["Aggregator"] = margin_piv[["UberEats", "DoorDash"]].mean(axis=1)
    margin_piv = margin_piv[["InStore", "Aggregator", "SelfDelivery"]]

    shares = df.set_index("RestaurantID")[["InStoreShare", "UE_share", "DD_share", "SD_share"]].copy()
    shares["AggregatorShare"] = shares["UE_share"] + shares["DD_share"]
    shares = shares[["InStoreShare", "AggregatorShare", "SD_share"]]

    features = margin_piv.join(shares).dropna()

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)

    features = features.copy()
    features["Cluster"] = labels

    profile = features.groupby("Cluster")[["InStore", "Aggregator", "SelfDelivery",
                                            "InStoreShare", "AggregatorShare", "SD_share"]].mean().round(2)

    # Data-driven naming: classify each cluster on (a) aggregator-channel
    # health and (b) overall margin strength across channels, then note
    # which channel it leans on for volume. Thresholds are anchored to
    # the full dataset's own distribution rather than fixed guesses.
    overall_avg_margin = profile[["InStore", "Aggregator", "SelfDelivery"]].mean(axis=1)
    margin_median = overall_avg_margin.median()

    # Tilt = SD_share - InStoreShare, ranked in magnitude across all
    # clusters so that two clusters leaning the same direction (e.g. both
    # self-delivery-tilted) still get distinguishable "Heavily" vs
    # "Moderately" qualifiers instead of an identical label.
    tilt = profile["SD_share"] - profile["InStoreShare"]
    tilt_rank = tilt.abs().rank(ascending=False)  # 1 = most extreme tilt

    names = {}
    for c in profile.index:
        row = profile.loc[c]

        if row["Aggregator"] < 0:
            agg_tag = "Aggregator Loss-Making"
        elif row["Aggregator"] < 10:
            agg_tag = "Aggregator Thin-Margin"
        else:
            agg_tag = "Aggregator Healthy"

        strength_tag = "Strong Margins" if overall_avg_margin[c] >= margin_median else "Fragile Margins"

        direction = "Self-Delivery-Tilted" if tilt[c] >= 0 else "In-Store-Tilted"
        intensity = "Heavily" if tilt_rank[c] <= len(profile) / 2 else "Moderately"
        share_tag = f"{intensity} {direction}"

        names[c] = f"{strength_tag} / {agg_tag} / {share_tag}"

    profile["ArchetypeName"] = [names[c] for c in profile.index]
    features["ArchetypeName"] = features["Cluster"].map(names)

    result = df.merge(
        features[["Cluster", "ArchetypeName"]].reset_index(), on="RestaurantID", how="left"
    )

    return result, profile, km


# --------------------------------------------------------------------------
# 4. DRIVER ANALYSIS -- what predicts Self-Delivery efficiency?
# --------------------------------------------------------------------------

def self_delivery_driver_importance(df: pd.DataFrame, restaurant_summary: pd.DataFrame):
    """
    Random Forest regression: target = Self-Delivery ROI, features = cost
    structure + operational attributes (encoded). Returns feature
    importances -- this answers "what actually drives whether a
    restaurant's own delivery operation is efficient?" rather than
    assuming it. Real driver-finding, not a black-box prediction the
    dashboard depends on -- the exact formula already gives us the ROI,
    this is purely explanatory.
    """
    merged = df.merge(restaurant_summary[["RestaurantID", "SelfDeliveryROI"]], on="RestaurantID")
    merged = merged.replace([np.inf, -np.inf], np.nan).dropna(subset=["SelfDeliveryROI"])

    feature_cols_numeric = ["DeliveryRadiusKM", "DeliveryCostPerOrder", "COGSRate",
                             "OPEXRate", "AOV", "SelfDeliveryOrders", "GrowthFactor"]
    cat_cols = ["CuisineType", "Segment", "Subregion"]

    X_num = merged[feature_cols_numeric]
    X_cat = pd.get_dummies(merged[cat_cols], drop_first=True)
    X = pd.concat([X_num, X_cat], axis=1)
    y = merged["SelfDeliveryROI"]

    rf = RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42)
    rf.fit(X, y)

    importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return importance, rf.score(X, y)


# --------------------------------------------------------------------------
# 5. ANOMALY DETECTION -- flag structurally broken channel economics
# --------------------------------------------------------------------------

def flag_anomalous_channels(long_df: pd.DataFrame, contamination: float = 0.05):
    """
    Isolation Forest applied WITHIN each channel group (so a self-delivery
    row is only compared to other self-delivery rows, etc. -- comparing
    across channels would flag every self-delivery row as weird purely
    because its cost structure differs categorically from in-store).

    Flags restaurants whose (ProfitPerOrder, MarginPct, CommissionDragIndex)
    combination is an outlier relative to peers in the same channel --
    these are the "loss-prone channel strategy" candidates the brief asks
    for, found systematically instead of by manual eyeballing.
    """
    results = []
    for ch in CHANNELS:
        sub = long_df[long_df["Channel"] == ch].copy()
        feat_cols = ["ProfitPerOrder", "MarginPct"]
        if ch in ("UberEats", "DoorDash"):
            feat_cols.append("CommissionDragIndex")

        X = sub[feat_cols].dropna()
        if len(X) < 20:
            continue

        iso = IsolationForest(contamination=contamination, random_state=42)
        pred = iso.fit_predict(X)  # -1 = anomaly

        sub = sub.loc[X.index].copy()
        sub["IsAnomaly"] = pred == -1
        sub["AnomalyScore"] = iso.decision_function(X)  # lower = more anomalous
        results.append(sub)

    return pd.concat(results, ignore_index=True)


# --------------------------------------------------------------------------
# 6. WHAT-IF SCENARIO ENGINE -- exact recomputation, no approximation
# --------------------------------------------------------------------------

def apply_what_if(df: pd.DataFrame, commission_delta: float = 0.0, delivery_cost_delta: float = 0.0,
                   months_forward: int = 0) -> pd.DataFrame:
    """
    Recomputes every channel's net profit under a hypothetical scenario:
      - commission_delta: absolute change to CommissionRate (e.g. +0.05 = +5pp)
      - delivery_cost_delta: absolute $ change to DeliveryCostPerOrder
      - months_forward: applies GrowthFactor compounded this many months to
        order volumes (this is the honest "scenario projection" substitute
        for time-series forecasting -- see README for why)

    Uses the EXACT closed-form formulas validated in validate_profit_formulas,
    not a fitted approximation -- this guarantees the what-if sliders in the
    dashboard are always mathematically exact, never a model's guess.
    """
    df = df.copy()

    growth = df["GrowthFactor"] ** months_forward

    new_commission = (df["CommissionRate"] + commission_delta).clip(lower=0, upper=0.95)
    new_delivery_cost = (df["DeliveryCostPerOrder"] + delivery_cost_delta).clip(lower=0)

    df["Scenario_InStoreRevenue"] = df["InStoreRevenue"] * growth
    df["Scenario_UberEatsRevenue"] = df["UberEatsRevenue"] * growth
    df["Scenario_DoorDashRevenue"] = df["DoorDashRevenue"] * growth
    df["Scenario_SelfDeliveryRevenue"] = df["SelfDeliveryRevenue"] * growth
    df["Scenario_SelfDeliveryOrders"] = df["SelfDeliveryOrders"] * growth

    df["Scenario_InStoreNetProfit"] = df["Scenario_InStoreRevenue"] * (1 - df["COGSRate"] - df["OPEXRate"])
    df["Scenario_UberEatsNetProfit"] = df["Scenario_UberEatsRevenue"] * (1 - df["COGSRate"] - df["OPEXRate"] - new_commission)
    df["Scenario_DoorDashNetProfit"] = df["Scenario_DoorDashRevenue"] * (1 - df["COGSRate"] - df["OPEXRate"] - new_commission)

    scenario_sd_cost = df["Scenario_SelfDeliveryOrders"] * new_delivery_cost
    df["Scenario_SelfDeliveryNetProfit"] = (
        df["Scenario_SelfDeliveryRevenue"] * (1 - df["COGSRate"] - df["OPEXRate"]) - scenario_sd_cost
    )

    return df


if __name__ == "__main__":
    df = load_data("../data/skycity_restaurants.csv")
    print("Formula validation (max abs discrepancy per channel):")
    print(validate_profit_formulas(df))

    long_df = build_channel_metrics(df)
    print("\nChannel metrics sample:")
    print(long_df.head())

    summary = build_restaurant_summary(df, long_df)
    print("\nRestaurant summary sample:")
    print(summary.head())

    clustered, profile, _ = build_profitability_archetypes(df, long_df)
    print("\nCluster profiles:")
    print(profile)

    importance, r2 = self_delivery_driver_importance(df, summary)
    print(f"\nSelf-Delivery ROI driver importance (R^2={r2:.3f}):")
    print(importance)

    anomalies = flag_anomalous_channels(long_df)
    print(f"\nFlagged anomalies: {anomalies['IsAnomaly'].sum()} of {len(anomalies)} channel-rows")