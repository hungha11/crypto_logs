import streamlit as st
import pandas as pd
import plotly.express as px
from app.utils.data_loader import load_entity_segments, load_conditional_profiles
from app.utils.charts import build_bridge_heatmap

@st.cache_data
def compute_bridge(taxonomy_df, profiles_df, min_blocks, agg_func):
    """Compute bridge matrix dynamically."""
    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    ri_cols = [f"{flag}_response_intensity" for flag in regime_flags]
    tier2_segments = ["Saver / Accumulator", "Flow-Through / Intermediary", "General Multi-Block"]
    
    # Filter by activity threshold
    filtered_ids = taxonomy_df[taxonomy_df["n_active_blocks"] >= min_blocks]["entity_id"]
    
    # Subsample profiles
    sub = profiles_df[profiles_df["entity_id"].isin(filtered_ids)].merge(
        taxonomy_df[["entity_id", "segment"]], on="entity_id"
    )
    
    # Only Tier 2
    sub = sub[sub["segment"].isin(tier2_segments)]
    
    if agg_func == "mean":
        bridge = sub.groupby("segment")[ri_cols].mean()
    else:
        bridge = sub.groupby("segment")[ri_cols].median()
        
    counts = sub["segment"].value_counts()
    return bridge, counts, sub

def render():
    st.title("🌉 The Intelligence Bridge")
    st.markdown("Mapping behavioral responses to market regimes across different activity tiers.")

    taxonomy_df = load_entity_segments()
    profiles_df = load_conditional_profiles()

    # 1. Controls
    with st.sidebar:
        st.header("Bridge Settings")
        min_blocks = st.select_slider("Minimum Active Blocks", options=[2, 5, 10], value=5)
        agg_func = st.radio("Aggregation Method", ["mean", "median"], index=0)

    # 2. Dynamic Bridge
    bridge, counts, full_sub = compute_bridge(taxonomy_df, profiles_df, min_blocks, agg_func)
    
    col_chart, col_meta = st.columns([2, 1])
    
    with col_chart:
        fig_bridge = build_bridge_heatmap(bridge)
        st.plotly_chart(fig_bridge, use_container_width=True)
    
    with col_meta:
        st.subheader("Population Sample")
        for seg, count in counts.items():
            st.metric(seg, f"{count:,} entities")

    st.markdown("---")

    # 3. Distribution Drilldown
    st.subheader("📉 Distribution Drill-Down")
    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    selected_regime = st.selectbox("Select Regime Dimenson", regime_flags, format_func=lambda x: x.replace("is_", "").replace("_", " ").title())
    
    ri_col = f"{selected_regime}_response_intensity"
    
    fig_hist = px.histogram(
        full_sub[full_sub[ri_col] != -0.2], # Hide base-rate noise if necessary, but keep for now
        x=ri_col,
        color="segment",
        marginal="box",
        barmode="overlay",
        title=f"Response Intensity Distribution: {selected_regime}",
        labels={ri_col: "Response Intensity"},
        template="plotly_white",
        color_discrete_map={
            "Saver / Accumulator": "#2ecc71",
            "Flow-Through / Intermediary": "#3498db",
            "General Multi-Block": "#e74c3c",
        }
    )
    fig_hist.add_vline(x=0, line_dash="dash", line_color="black")
    st.plotly_chart(fig_hist, use_container_width=True)

    st.info("**How to read RI:** A value of `0` means the entity's activity matches the macro base rate. Positive values indicate a preference for this regime; negative values indicate avoidance.")
