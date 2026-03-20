import streamlit as st
import pandas as pd
import plotly.express as px
from app.utils.data_loader import (
    load_regime_table, load_entity_segments, 
    load_bridge_matrix, load_investor_profiles,
    load_network_metrics, load_plot_sample
)
from app.utils.charts import build_bridge_heatmap

def render():
    st.title("🔍 Deep Dive")
    st.markdown("Explore the detailed interactions between actor segments and market conditions.")
    
    # 1. Entity Scatter Plot
    with st.expander("📊 Entity Scatter Plot", expanded=True):
        plot_df = load_plot_sample()
        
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
                                       options=plot_df["segment"].unique(),
                                       default=plot_df["segment"].unique())
        
        filtered_df = plot_df[plot_df["segment"].isin(selected_segs)]
        
        fig_scatter = px.scatter(
            filtered_df,
            x=x_axis,
            y=y_axis,
            size=size_feat,
            color="segment",
            hover_data=["entity_id", "size_class", "n_active_blocks"],
            opacity=0.6,
            title=f"{x_axis} vs {y_axis} by Segment"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # 2. Bridge Matrix Controls
    with st.expander("🌉 Bridge Matrix Controls", expanded=False):
        st.info("Dynamic weighting of the micro-macro bridge.")
        # In a real app, this would recalculate based on raw data
        # For this PoC, we show the pre-computed matrix
        bridge_matrix = load_bridge_matrix()
        st.plotly_chart(build_bridge_heatmap(bridge_matrix), use_container_width=True)

    # 3. Block Inspector
    with st.expander("🔎 Block Inspector", expanded=False):
        regime_df = load_regime_table()
        min_h = int(regime_df['block_height'].min())
        max_h = int(regime_df['block_height'].max())
        target_h = st.slider("Select Block Height", min_h, max_h, min_h)
        
        block_data = regime_df[regime_df['block_height'] == target_h].iloc[0]
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Price", f"${block_data['mean_btc_price']:,.0f}")
        c2.metric("TXs", int(block_data['tx_count']))
        c3.metric("Fee Rate", f"{block_data['avg_fee_rate']:.1f}")
        c4.metric("Vol", f"{block_data['mean_realized_vol_1h']:.2%}")

    # 4. Investment Objectives
    with st.expander("🎯 Investment Objectives", expanded=False):
        profiles_df = load_investor_profiles()
        c1, c2 = st.columns(2)
        
        with c1:
            obj_counts = profiles_df['investment_objective'].value_counts().reset_index()
            fig_obj = px.pie(obj_counts, values='count', names='investment_objective', title="Objective Mix")
            st.plotly_chart(fig_obj, use_container_width=True)
            
        with c2:
            multi = profiles_df[profiles_df['n_active_blocks'] >= 2]
            risk_ct = pd.crosstab(multi['segment'], multi['risk_appetite'], normalize='index')
            fig_risk = px.bar(risk_ct, barmode='stack', title="Risk Appetite by Segment (%)")
            st.plotly_chart(fig_risk, use_container_width=True)

    # 5. Network Analytics
    with st.expander("🕸️ Network Analytics", expanded=False):
        network_df = load_network_metrics()
        st.write("**Graph Statistics**")
        st.write(f"- **Total Entities:** {len(network_df):,}")
        st.write(f"- **Largest Component:** {network_df['component_size'].max():,}")
        st.write(f"- **Connectivity:** {network_df['component_size'].max() / len(network_df):.1%}")
        
        fig_deg = px.histogram(network_df, x="total_degree", log_y=True, nbins=50, title="Degree Distribution (Log-Scale Y)")
        st.plotly_chart(fig_deg, use_container_width=True)
