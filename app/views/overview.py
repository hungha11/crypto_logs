import streamlit as st
import pandas as pd
from app.utils.data_loader import (
    load_regime_table, 
    load_entity_segments, 
    load_bridge_matrix
)
from app.utils.charts import build_bridge_heatmap

def render():
    st.title("📊 PoC Overview")
    st.markdown("""
    Welcome to the **Bitcoin Behavioral Intelligence PoC**. This system moves beyond simple address-level tracking to 
    **Entity-level behavioral profiling** mapped against macro market regimes.
    """)

    # 1. KPI Cards
    regime_df = load_regime_table()
    taxonomy_df = load_entity_segments()
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Analysis Window", f"{len(regime_df)} Blocks")
    col2.metric("Total Entities", f"{len(taxonomy_df):,}")
    col3.metric("Macro Regimes", "5 Dimensions")
    col4.metric("Behavioral Segments", "7 Groups")

    st.markdown("---")

    # 2. The Core Claim
    col_left, col_right = st.columns([1, 1.5])
    
    with col_left:
        st.subheader("The Architecture")
        st.markdown("""
        The 4-Layer pipeline transforms raw on-chain data into actionable intelligence:
        - **Layer 1: Macro Environment** (Time-series regimes)
        - **Layer 2: Entity Foundation** (Address clustering)
        - **Layer 3: Behavioral Matrix** (Feature engineering)
        - **Layer 4: Intelligence Bridge** (Micro-Macro mapping)
        """)
        
        st.info("**Core Finding:** Specific actor groups (Savers, Intermediaries, Spenders) exhibit statistically distinct response patterns to market volatility and network congestion.")

    with col_right:
        st.subheader("The Intelligence Bridge")
        bridge_df = load_bridge_matrix()
        fig = build_bridge_heatmap(bridge_df)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Quick Links")
    colA, colB, colC = st.columns(3)
    if colA.button("Explore Regimes →"):
        st.session_state.navigation = "Market Regimes" # Note: navigation in sidebar radio
    if colB.button("Explore Entities →"):
        st.session_state.navigation = "Entity Explorer"
    if colC.button("View Case Studies →"):
        st.session_state.navigation = "Case Studies"
