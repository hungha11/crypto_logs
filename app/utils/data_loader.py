import streamlit as st
import pandas as pd
from pathlib import Path

# Setup paths relative to project root
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
EXPORTS_DIR = ROOT_DIR / "exports" / "final_showcase"

@st.cache_data
def load_regime_table():
    return pd.read_parquet(DATA_DIR / "macro_regime_table.parquet")

@st.cache_data
def load_entity_segments():
    return pd.read_parquet(EXPORTS_DIR / "entity_segments.parquet")

@st.cache_data
def load_conditional_profiles():
    return pd.read_parquet(DATA_DIR / "entity_conditional_profiles.parquet")

@st.cache_data
def load_bridge_matrix():
    return pd.read_csv(EXPORTS_DIR / "micro_macro_bridge_matrix.csv", index_col=0)

@st.cache_data
def load_case_studies():
    return pd.read_csv(EXPORTS_DIR / "case_study_pack.csv")

@st.cache_data
def load_segment_profiles():
    return pd.read_csv(EXPORTS_DIR / "segment_profile_table.csv", index_col=0)

@st.cache_data
def load_entity_edges_sample(n=100000):
    """Load a sample of entity edges to keep memory usage low."""
    df = pd.read_parquet(DATA_DIR / "entity_edges.parquet")
    if len(df) > n:
        return df.sample(n, random_state=42)
    return df

@st.cache_data
def load_plot_sample():
    """Pre-sampled dataframe for scatter plots — all Tier 2 + 10K Tier 1."""
    df = load_entity_segments()
    tier2 = df[df["n_active_blocks"] >= 2]
    tier1 = df[df["n_active_blocks"] == 1]
    
    tier1_sample = tier1.sample(
        min(10000, len(tier1)), 
        random_state=42
    )
    return pd.concat([tier2, tier1_sample])

def get_data_paths():
    return {
        "root": ROOT_DIR,
        "data": DATA_DIR,
        "exports": EXPORTS_DIR
    }

@st.cache_data
def load_entity_pnl():
    return pd.read_parquet(DATA_DIR / "entity_pnl.parquet")

@st.cache_data
def load_investor_profiles():
    return pd.read_parquet(DATA_DIR / "investor_profiles.parquet")

@st.cache_data
def load_network_metrics():
    return pd.read_parquet(DATA_DIR / "entity_network_metrics.parquet")
