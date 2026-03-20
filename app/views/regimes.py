import streamlit as st
import pandas as pd
from app.utils.data_loader import load_regime_table
from app.utils.charts import build_regime_timeline

def render():
    st.title("📈 Market Regimes")
    st.markdown("Explore the macro context of the Bitcoin network during the analysis period.")

    regime_df = load_regime_table()
    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    
    # 1. Interactive Timeline
    st.subheader("Regime Timeline")
    selected_regimes = st.multiselect(
        "Select Regimes to Highlight",
        options=regime_flags,
        default=regime_flags
    )
    
    if not selected_regimes:
        st.warning("Please select at least one regime flag to visualize.")
    else:
        fig = build_regime_timeline(regime_df, selected_regimes)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # 2. Statistics & Correlation
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.subheader("Regime Prevalence")
        stats = []
        for flag in regime_flags:
            active_pct = (regime_df[flag] == 1).mean() * 100
            stats.append({
                "Regime": flag.replace("is_", "").replace("_", " ").title(),
                "Active %": f"{active_pct:.1f}%",
                "Total Blocks": int(regime_df[flag].sum())
            })
        st.table(pd.DataFrame(stats))

    with col2:
        st.subheader("Regime Correlation")
        corr = regime_df[regime_flags].corr()
        import plotly.express as px
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1
        )
        fig_corr.update_layout(height=400, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("---")
    
    # 3. Block Inspector
    st.subheader("🔍 Block Inspector")
    block_h = st.slider("Select Block Height", 
                        int(regime_df["block_height"].min()), 
                        int(regime_df["block_height"].max()),
                        int(regime_df["block_height"].median()))
    
    block_data = regime_df[regime_df["block_height"] == block_h].iloc[0]
    
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Price", f"${block_data['mean_btc_price']:,.0f}")
    c2.metric("Tx Count", f"{int(block_data['tx_count'])}")
    c3.metric("Avg Fee", f"{block_data['avg_fee_rate']:.1f} sat/vB")
    c4.metric("Volatility", f"{block_data['mean_realized_vol_1h']: .2%}")
    c5.metric("Concentration (HHI)", f"{block_data['output_value_hhi']:.4f}")

    # Badges for active regimes
    active_badges = []
    for flag in regime_flags:
        if block_data[flag] == 1:
            label = flag.replace("is_", "").replace("_", " ").upper()
            active_badges.append(f" `{label}`")
    
    if active_badges:
        st.markdown(f"**Active Regimes for block {block_h}:**" + "".join(active_badges))
    else:
        st.markdown(f"**Active Regimes for block {block_h}:** `NORMAL STATE`")
