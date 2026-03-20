import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add current directory to sys.path to import src
sys.path.append(os.getcwd())

from src.config import TX_ADDRESS_EDGES_PARQUET, ENTITY_MAP_PARQUET, ENTITY_EDGES_PARQUET, ENTITY_FEATURES_PARQUET
from src.entity_clustering import build_address_to_entity_map
from src.entity_features import build_entity_edges, build_entity_features

def main():
    print("--- 1. Load Data ---")
    edges_df = pd.read_parquet(TX_ADDRESS_EDGES_PARQUET)
    print(f"Loaded {len(edges_df)} address edges.")

    print("--- 2. Run Entity Pipeline ---")
    print("Building address-to-entity map...")
    entity_map_df = build_address_to_entity_map(edges_df)

    print("Building entity edges...")
    entity_edges = build_entity_edges(edges_df, entity_map_df)

    print("Building entity features...")
    entity_df = build_entity_features(entity_edges)

    print("--- 3. Add Size Class ---")
    def assign_size_class(sats):
        if sats < 1e5:        return "dust"       # < 0.001 BTC
        elif sats < 1e8:      return "retail"      # 0.001 - 1 BTC
        elif sats < 1e10:     return "mid"         # 1 - 100 BTC
        else:                 return "large"       # > 100 BTC

    entity_df["size_class"] = entity_df["total_received_sats"].apply(assign_size_class)
    print("Size classes assigned.")
    print(entity_df["size_class"].value_counts())

    print("--- 4. Save to Parquet ---")
    ENTITY_MAP_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    entity_map_df.to_parquet(ENTITY_MAP_PARQUET, index=False)
    entity_edges.to_parquet(ENTITY_EDGES_PARQUET, index=False)
    entity_df.to_parquet(ENTITY_FEATURES_PARQUET, index=False)
    print("All entity layer files saved.")

    print("--- 5. Verification ---")
    # V1. Address-entity coverage
    assert entity_map_df["address"].nunique() == edges_df["address"].nunique()
    print("V1 Passed: Global address coverage confirmed.")

    # V2. Compression ratio
    n_addr = entity_map_df["address"].nunique()
    n_ent = entity_map_df["entity_id"].nunique()
    compression = 1 - n_ent / n_addr
    print(f"V2: Addresses: {n_addr}, Entities: {n_ent}, Compression: {compression:.1%}")

    # V3. Shape features exist and have variance
    for col in ["flow_balance_ratio", "turnover_ratio", "passthrough_score", "tx_per_active_day"]:
        assert col in entity_df.columns
        assert entity_df[col].std() > 0
        print(f"V3: {col}: mean={entity_df[col].mean():.4f}, std={entity_df[col].std():.4f}, "
              f"min={entity_df[col].min():.4f}, max={entity_df[col].max():.4f}")

    # V4. Size class distribution
    print("\nV4: Size Class Distribution:")
    print(entity_df["size_class"].value_counts())

    # V5. Coinbase sanity
    coinbase_edges = entity_edges[entity_edges["is_coinbase"] == 1]
    coinbase_entity_ids = coinbase_edges["entity_id"].unique()
    coinbase_feat = entity_df[entity_df["entity_id"].isin(coinbase_entity_ids)]
    print(f"\nV5: Coinbase entities: {len(coinbase_entity_ids)}")
    if len(coinbase_feat) > 0:
        print(f"Coinbase flow_balance_ratio median: {coinbase_feat['flow_balance_ratio'].median():.4f}")

    # V6. Row count
    print(f"\nV6: Entity features rows: {len(entity_df)}")

if __name__ == "__main__":
    main()
