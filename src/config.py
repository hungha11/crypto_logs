import os
from pathlib import Path

# Project root setup
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
MARKET_DIR = DATA_DIR / "market"
PROCESSED_DIR = DATA_DIR / "processed"
EXPORTS_DIR = ROOT_DIR / "exports"

# Price data
BTC_PRICE_PARQUET = MARKET_DIR / "btc_1m.parquet"
PRICE_PARQUET = BTC_PRICE_PARQUET  # Alias for backward compatibility

# Layer 0 — Data Foundation
TX_FEATURES_PARQUET = PROCESSED_DIR / "tx_features.parquet"
TX_ADDRESS_EDGES_PARQUET = PROCESSED_DIR / "tx_address_edges.parquet"

# Layer 1 — Macro Regimes
REGIME_TABLE_PARQUET = PROCESSED_DIR / "macro_regime_table.parquet"

# Layer 2 — Entity Layer
ENTITY_MAP_PARQUET = PROCESSED_DIR / "address_to_entity_map.parquet"
ENTITY_EDGES_PARQUET = PROCESSED_DIR / "entity_edges.parquet"
ENTITY_PNL_PARQUET = PROCESSED_DIR / "entity_pnl.parquet"
INVESTOR_PROFILES_PARQUET = PROCESSED_DIR / "investor_profiles.parquet"
ENTITY_FLOW_GRAPH_PARQUET = PROCESSED_DIR / "entity_flow_graph.parquet"
ENTITY_NETWORK_METRICS_PARQUET = PROCESSED_DIR / "entity_network_metrics.parquet"
ENTITY_FEATURES_PARQUET = PROCESSED_DIR / "entity_features.parquet"

# Layer 3 — Conditional Bridge
ENTITY_CONDITIONAL_PARQUET = PROCESSED_DIR / "entity_conditional_profiles.parquet"

# Layer 4 — Taxonomy
ENTITY_SEGMENTS_PARQUET = EXPORTS_DIR / "final_showcase" / "entity_segments.parquet"
SEGMENT_PROFILE_CSV = EXPORTS_DIR / "final_showcase" / "segment_profile_table.csv"
BRIDGE_MATRIX_CSV = EXPORTS_DIR / "final_showcase" / "micro_macro_bridge_matrix.csv"
CASE_STUDY_PACK_CSV = EXPORTS_DIR / "final_showcase" / "case_study_pack.csv"

# Ensure directories exist
for d in [RAW_DIR, MARKET_DIR, PROCESSED_DIR, EXPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
