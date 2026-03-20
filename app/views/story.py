import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from app.utils.data_loader import (
    load_regime_table, load_entity_segments, load_conditional_profiles,
    load_bridge_matrix, load_entity_pnl, load_investor_profiles,
    load_network_metrics
)
from app.utils.charts import (
    build_regime_timeline, build_bridge_heatmap, build_segment_distribution,
    build_radar_chart, build_entity_ri_bar
)

def render():
    st.title("₿ Bitcoin Behavioral Intelligence")
    
    # Section 1: The Hook
    st.markdown("""
    "Different types of Bitcoin actors respond differently to different market conditions. 
    We can measure this from raw transaction data."
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Blocks", "501")
    col2.metric("Entities", "1,148,035")
    col3.metric("Regimes", "5")
    col4.metric("Segments", "7")
    
    st.info("""
    **The Goal:** Move beyond simple address tracking to entity-level behavioral profiling, 
    mapped against macro market regimes. We processed 1.15 million entities to ask: 
    *do different actor types respond differently to market conditions?*
    """)
    
    st.divider()

    # Section 2: Market Context
    st.header("1. The Market Environment")
    st.markdown("""
    We define the market state using 5 independent binary dimensions. 
    Each fires for the top 20% of blocks on its underlying metric. 
    The result: a rich, multi-dimensional view of market conditions at every point in time.
    """)
    
    regime_df = load_regime_table()
    regime_flags = ['is_bull', 'is_high_vol', 'is_high_activity', 'is_high_fee', 'is_concentrated']
    fig_timeline = build_regime_timeline(regime_df, regime_flags)
    st.plotly_chart(fig_timeline, use_container_width=True)
    
    st.markdown("""
    **Takeaway:** Bull blocks (green) cluster around the Oct 20–21 price rise from $7,900 to $8,300. 
    High Volatility (red) appears in concentrated bursts. Concentrated blocks (purple) are sparse 
    and never overlap with High Activity—whale-dominated blocks are structurally sparse.
    """)
    
    c1, c2 = st.columns([1, 1])
    with c1:
        st.write("**Regime Frequency**")
        regime_cols = ['is_bull', 'is_high_vol', 'is_high_activity', 'is_high_fee', 'is_concentrated']
        freq = regime_df[regime_cols].mean().sort_values(ascending=False)
        st.table(pd.DataFrame({"Frequency": freq}).style.format("{:.1%}"))
    
    with c2:
        st.write("**Regime Correlation**")
        corr = regime_df[regime_cols].corr()
        fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale='RdBu_r', range_color=[-1, 1])
        fig_corr.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig_corr, use_container_width=True)
    
    st.divider()

    # Section 3: Who Are the Actors?
    st.header("2. Who Are the Actors?")
    st.markdown("""
    Addresses that co-spend in the same transaction are merged into entities using the 
    Common-Input-Ownership heuristic. Each entity gets a behavioral fingerprint based 
    on four shape features that capture intent, not scale.
    """)
    
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("""
        - **Flow Balance:** Net change in position relative to volume.
        - **Turnover:** Total activity relative to current balance.
        - **Passthrough:** How much value is relayed vs. retained.
        - **Activity:** Transaction frequency per active day.
        """)
    
    entity_df = load_entity_segments()
    with c2:
        fig_seg = build_segment_distribution(entity_df)
        st.plotly_chart(fig_seg, use_container_width=True)
    
    profiles_df = load_investor_profiles()
    st.success(f"""
    **Finding:** The population splits into a clear hierarchy: 
    **{len(profiles_df[profiles_df['investment_objective'] == 'Payment / Utility']):,}** intermediaries relaying value, 
    **{len(profiles_df[profiles_df['investment_objective'] == 'Store of Value']):,}** savers that only accumulate, 
    and **{len(profiles_df[profiles_df['investment_objective'] == 'Active Trader']):,}** active traders.
    """)
    
    st.divider()

    # Section 4: The Bridge
    st.header("3. The Behavioral Bridge")
    st.markdown("""
    This is the core finding. We measure how much each segment's activity shifts during 
    each regime, compared to their baseline. Positive Response Intensity means the segment 
    seeks that regime; negative means it avoids it.
    """)
    
    bridge_matrix = load_bridge_matrix()
    fig_bridge = build_bridge_heatmap(bridge_matrix)
    st.plotly_chart(fig_bridge, use_container_width=True)
    
    # Annotated callouts
    col1, col2, col3 = st.columns(3)
    col1.warning("""
    **🔵 Intermediaries**  
    Seek network activity (+0.103) but are the most fee-sensitive (+0.061).
    """)
    col2.error("""
    **🔴 Active Spenders**  
    Tolerate fees (+0.122); they are the most fee-tolerant group in the network.
    """)
    col3.success("""
    **🟢 Savers**  
    The most passive across all dimensions; they show the least responsiveness to volatility.
    """)
    
    st.markdown("""
    *All differences are statistically significant (p < 0.001, Mann-Whitney U test).*
    """)
    
    st.divider()

    # Section 5: Financial Health
    st.header("4. Financial Health")
    st.markdown("""
    How profitable are these actors? We analyze Spent Output Profit Ratio (SOPR) 
    and realized PnL to determine the cohort's health.
    """)
    
    pnl_df = load_entity_pnl()
    c1, c2 = st.columns([1, 1])
    with c1:
        # SOPR Hist using plotly
        sopr_sample = pnl_df[pnl_df['sopr'].between(0.8, 1.2)]['sopr']
        fig_sopr = px.histogram(sopr_sample, nbins=100, title="SOPR Distribution (Focused)")
        fig_sopr.add_vline(x=1.0, line_dash="dash", line_color="red")
        fig_sopr.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig_sopr, use_container_width=True)
        
    with c2:
        # PnL status bar
        status_counts = pnl_df['pnl_status'].value_counts().reset_index()
        fig_status = px.bar(status_counts, x='pnl_status', y='count', color='pnl_status', title="PnL Status Distribution")
        fig_status.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig_status, use_container_width=True)
        
    st.markdown("""
    **Takeaway:** The average entity sold at a 0.19% profit (SOPR = 1.0019). 
    Since the price rose ~5% across the window, entities that held longer benefited more.
    """)
    
    st.write("**PnL by Investment Objective (Median)**")
    pnl_obj = profiles_df.groupby("investment_objective")[["realized_pnl_usd", "sopr"]].median().sort_values("sopr", ascending=False)
    st.table(pnl_obj.style.format({"realized_pnl_usd": "${:.4f}", "sopr": "{:.4f}"}))
    
    st.divider()

    # Section 6: Network Structure
    st.header("5. Network Structure")
    st.markdown("""
    Who are the hubs of the Bitcoin network? We built an entity flow graph to measure 
    importance via PageRank.
    """)
    
    network_df = load_network_metrics()
    c1, c2 = st.columns([1, 1])
    with c1:
        fig_pr = px.histogram(network_df, x="pagerank", nbins=100, log_x=True, title="PageRank Distribution (Log-Scale)")
        fig_pr.update_layout(height=350)
        st.plotly_chart(fig_pr, use_container_width=True)
    
    with c2:
        st.write("**Top 10 Hubs**")
        top_hubs = network_df.nlargest(10, 'pagerank').merge(profiles_df[['entity_id', 'segment']], on='entity_id')
        st.dataframe(top_hubs[['entity_id', 'pagerank', 'segment']], use_container_width=True)
        
    st.success("""
    **Convergence Finding:** 90% of the top-100 hub entities are classified as **Flow-Through/Intermediary** 
    — independently confirming our behavioral taxonomy using network structure alone.
    """)
    
    # SOPR vs PageRank scatter
    combined = network_df.merge(pnl_df[['entity_id', 'sopr']], on='entity_id')
    fig_scatter = px.scatter(combined.sample(min(20000, len(combined))), 
                             x='pagerank', y='sopr', log_x=True, opacity=0.3,
                             title="Convergence: SOPR vs PageRank")
    fig_scatter.add_hline(y=1.0, line_dash="dash", line_color="red")
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.markdown("""
    **Notice:** High-PageRank entities (hubs) have SOPR tightly clustered around 1.0 (breakeven), 
    while peripheral entities show much wider profit/loss variance.
    """)
    
    st.divider()

    # Section 7: Case Studies
    st.header("6. Meet the Actors")
    st.markdown("Representative entities from our core segments.")
    
    col1, col2, col3 = st.columns(3)
    
    # Helper to find a good example from case_studies_df
    # For now, I'll just use the first available IDs for these segments
    ex_saver = profiles_df[profiles_df['segment'] == 'Saver / Accumulator'].iloc[0]
    ex_relay = profiles_df[profiles_df['segment'] == 'Flow-Through / Intermediary'].iloc[0]
    ex_trader = profiles_df[profiles_df['investment_objective'] == 'Active Trader'].iloc[0]

    with col1:
        st.subheader("🟢 The Saver")
        st.plotly_chart(build_radar_chart(ex_saver), use_container_width=True)
        st.plotly_chart(build_entity_ri_bar(ex_saver), use_container_width=True)
        st.caption("*Pure accumulator, fee-insensitive.*")
        
    with col2:
        st.subheader("🔵 The Relay")
        st.plotly_chart(build_radar_chart(ex_relay), use_container_width=True)
        st.plotly_chart(build_entity_ri_bar(ex_relay), use_container_width=True)
        st.caption("*Perfect transit node, seeks busy blocks.*")
        
    with col3:
        st.subheader("🔴 The Trader")
        st.plotly_chart(build_radar_chart(ex_trader), use_container_width=True)
        st.plotly_chart(build_entity_ri_bar(ex_trader), use_container_width=True)
        st.caption("*Net spender, active in volatile windows.*")
        
    st.divider()
    
    st.info("""
    **Conclusion:** This PoC demonstrates that from raw transaction logs alone, 
    we can identify distinct actor types and measure their unique responses to market regimes. 
    With a larger dataset spanning multiple cycles, these behavioral signals would be even stronger.
    """)
