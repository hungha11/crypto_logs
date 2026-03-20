import streamlit as st
import pandas as pd
from app.utils.data_loader import (
    load_case_studies, 
    load_entity_segments, 
    load_conditional_profiles,
    get_data_paths
)
from app.utils.charts import build_radar_chart, build_entity_ri_bar

def render_entity_card(entity_row, profile_row, narrative=""):
    """Reusable entity profile card with radar and bar charts."""
    st.markdown(f"### 🆔 Entity: `{entity_row['entity_id']}`")
    
    col_info, col_radar, col_ri = st.columns([1, 1.2, 1.2])
    
    with col_info:
        st.write("**Core Metrics**")
        st.write(f"- **Segment:** `{entity_row['segment']}`")
        st.write(f"- **Size Class:** `{entity_row['size_class']}`")
        st.write(f"- **Total Received:** `{entity_row['total_received_sats'] / 1e8: .4f} BTC`")
        st.write(f"- **Active Blocks:** `{entity_row['n_active_blocks']}`")
        st.write(f"- **TX Count:** `{entity_row['total_tx_count']}`")
        st.write(f"- **Whale:** `{'Yes' if entity_row['is_whale'] else 'No'}`")
        
        st.write("**Shape Features**")
        st.write(f"- **Flow Balance:** `{entity_row['flow_balance_ratio']:.3f}`")
        st.write(f"- **Turnover:** `{entity_row['turnover_ratio']:.3f}`")
        st.write(f"- **Passthrough:** `{entity_row['passthrough_score']:.3f}`")

    with col_radar:
        fig_radar = build_radar_chart(entity_row)
        st.plotly_chart(fig_radar, use_container_width=True)
        
    with col_ri:
        fig_ri = build_entity_ri_bar(profile_row)
        st.plotly_chart(fig_ri, use_container_width=True)

    if narrative:
        st.markdown("**Behavioral Interpretation:**")
        st.info(narrative)

def render():
    st.title("👤 Behavioral Personas")
    st.markdown("Deep dive into representative entities and qualitative interpretations.")

    case_studies_df = load_case_studies()
    taxonomy_df = load_entity_segments()
    profiles_df = load_conditional_profiles()

    # 1. Representative Tabs
    st.subheader("Representative Tier 2 Actors")
    
    # We take one from each unique segment in case studies
    unique_segs = case_studies_df["segment"].unique()
    tabs = st.tabs(list(unique_segs))
    
    # Try to load narratives from file
    paths = get_data_paths()
    narrative_path = paths["exports"] / "case_study_narratives.md"
    narrative_text = ""
    if narrative_path.exists():
        with open(narrative_path, "r") as f:
            narrative_text = f.read()

    def get_narrative_for_segment(seg):
        # Extremely basic parser for the MD file
        if not narrative_text: return "No narrative available."
        marker = f"## 🛡️ Case Study 1: {seg}" if "Saver" in seg else \
                 f"## 🔄 Case Study 2: {seg}" if "Intermediary" in seg else \
                 f"## ⚡ Case Study 3: {seg}"
        if marker in narrative_text:
            content = narrative_text.split(marker)[1].split("##")[0]
            # Strip out the title line if any
            return content.strip()
        return "Narrative section not found in file."

    for i, seg in enumerate(unique_segs):
        with tabs[i]:
            # Allow user to select from available case study IDs for this segment
            segment_ids = case_studies_df[case_studies_df["segment"] == seg]["entity_id"].tolist()
            if not segment_ids:
                st.warning("No entities found for this segment.")
                continue
                
            eid = st.selectbox(f"Select representative {seg}", options=segment_ids, key=f"select_{seg}")
            
            # Get full rows
            full_entity = taxonomy_df[taxonomy_df["entity_id"] == eid].iloc[0]
            full_profile = profiles_df[profiles_df["entity_id"] == eid].iloc[0]
            
            render_entity_card(full_entity, full_profile, get_narrative_for_segment(seg))

    st.markdown("---")

    # 2. Entity Lookup
    st.subheader("🔍 Individual Entity Lookup")
    look_up_id = st.text_input("Enter any Entity/Address ID:", help="e.g. 1B2XkdRtkdY9ftAoQeaTsdzqRTmwURrM9w")
    
    if look_up_id:
        match = taxonomy_df[taxonomy_df["entity_id"] == look_up_id]
        if match.empty:
            st.error("Entity ID not found in the current dataset.")
        else:
            prof_match = profiles_df[profiles_df["entity_id"] == look_up_id]
            render_entity_card(match.iloc[0], prof_match.iloc[0])
