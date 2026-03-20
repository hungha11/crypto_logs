import streamlit as st
import pandas as pd
import plotly.express as px
from app.utils.data_loader import load_plot_sample, load_segment_profiles
from app.utils.charts import build_segment_distribution

def render():
    st.title("👥 Entity Explorer")
    st.markdown("Analyze the 1.15M entity population and their behavioral footprints.")

    df_sample = load_plot_sample()
    
    # 1. Segment Distribution
    st.subheader("Behavioral Taxonomy")
    fig_dist = build_segment_distribution(df_sample)
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("---")

    # 2. Scatter Plot Explorer
    st.subheader("Behavioral Multi-Space")
    
    # Sidebar Filters (simulated in-page for now, but usually in sidebar)
    with st.expander("📊 Population Filters & Plot Controls", expanded=True):
        c1, c2, c3 = st.columns(3)
        x_axis = c1.selectbox("X-Axis Feature", 
                              ["flow_balance_ratio", "turnover_ratio", "passthrough_score", "tx_per_active_day"],
                              index=0)
        y_axis = c2.selectbox("Y-Axis Feature", 
                              ["flow_balance_ratio", "turnover_ratio", "passthrough_score", "tx_per_active_day"],
                              index=1)
        size_feat = c3.selectbox("Marker Size", ["total_received_sats", "total_tx_count"], index=0)
        
        c4, c5 = st.columns(2)
        selected_segs = c4.multiselect("Filter segments", 
                                      options=df_sample["segment"].unique(),
                                      default=df_sample["segment"].unique())
        selected_sizes = c5.multiselect("Filter Size Class",
                                       options=["dust", "retail", "mid", "large"],
                                       default=["retail", "mid", "large"])

    # Apply filters
    plot_df = df_sample[
        (df_sample["segment"].isin(selected_segs)) &
        (df_sample["size_class"].isin(selected_sizes))
    ]
    
    if plot_df.empty:
        st.warning("No entities match the selected filters.")
    else:
        colors_map = {
            "Dust / Inactive": "#bdc3c7",
            "One-Time Receiver": "#95a5a6",
            "One-Time Spender": "#7f8c8d",
            "Miner / Coinbase": "#f1c40f",
            "Saver / Accumulator": "#2ecc71",
            "Flow-Through / Intermediary": "#3498db",
            "General Multi-Block": "#e74c3c",
        }
        
        fig_scatter = px.scatter(
            plot_df,
            x=x_axis,
            y=y_axis,
            color="segment",
            size=size_feat,
            hover_name="entity_id",
            hover_data=["size_class", "n_active_blocks"],
            color_discrete_map=colors_map,
            opacity=0.6,
            template="plotly_white"
        )
        fig_scatter.update_layout(height=600)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")

    # 3. Profile Table
    st.subheader("Segment Benchmarks")
    profile_df = load_segment_profiles()
    st.dataframe(profile_df.style.background_gradient(cmap="Blues"), use_container_width=True)
