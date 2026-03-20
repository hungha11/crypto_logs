import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans

def build_taxonomy(entity_df: pd.DataFrame, entity_edges: pd.DataFrame, profiles_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify entities into a behavioral taxonomy using a two-tier approach.
    Tier 1: Single-block entities (deterministic rules)
    Tier 2: Multi-block entities (K-Means clustering)
    """
    
    # Step A — Count blocks per entity
    blocks_per_entity = entity_edges.groupby("entity_id")["block_height"].nunique()
    entity_df = entity_df.set_index("entity_id")
    entity_df["n_active_blocks"] = blocks_per_entity
    entity_df["n_active_blocks"] = entity_df["n_active_blocks"].fillna(1).astype(int)
    
    n_single = (entity_df["n_active_blocks"] == 1).sum()
    n_multi = (entity_df["n_active_blocks"] >= 2).sum()
    print(f"Tier 1 (single-block): {n_single} ({n_single/len(entity_df):.1%})")
    print(f"Tier 2 (multi-block):  {n_multi} ({n_multi/len(entity_df):.1%})")
    
    # Step B — Deterministic filters (applied to ALL entities)
    # Dust: received < 100K sats AND single block
    is_dust = (entity_df["total_received_sats"] < 1e5) & (entity_df["n_active_blocks"] == 1)
    
    # Coinbase/Miner: entity received at least one coinbase tx
    coinbase_edges = entity_edges[entity_edges["is_coinbase"] == 1]
    coinbase_ids = set(coinbase_edges["entity_id"].unique())
    is_miner = entity_df.index.isin(coinbase_ids)
    
    # Step C — No change needed, turnover_ratio is now fixed in entity_features.py
    
    # Step D — Assign Tier 1 segments (deterministic)
    entity_df["segment"] = "unassigned"
    entity_df.loc[is_dust, "segment"] = "Dust / Inactive"
    entity_df.loc[is_miner, "segment"] = "Miner / Coinbase"
    
    # Remaining single-block entities: classify by size and flow direction
    single_block_unassigned = (
        (entity_df["n_active_blocks"] == 1) & 
        (entity_df["segment"] == "unassigned")
    )
    
    # Single-block, net receiver (flow_balance > 0.3) = one-time receiver
    entity_df.loc[
        single_block_unassigned & (entity_df["flow_balance_ratio"] > 0.3), 
        "segment"
    ] = "One-Time Receiver"
    
    # Single-block, net spender or passthrough = one-time spender
    entity_df.loc[
        single_block_unassigned & (entity_df["flow_balance_ratio"] <= 0.3), 
        "segment"
    ] = "One-Time Spender"
    
    # Step E — Cluster Tier 2 entities (multi-block)
    tier2 = entity_df[entity_df["segment"] == "unassigned"].copy()
    
    cluster_features = ["flow_balance_ratio", "turnover_ratio", "passthrough_score", "tx_per_active_day"]
    
    X = tier2[cluster_features].fillna(0)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    tier2["cluster_id"] = km.fit_predict(X_scaled)
    
    # Step F — Name Tier 2 clusters by centroid inspection
    centroids = tier2.groupby("cluster_id")[cluster_features].median()
    print("\nTier 2 cluster centroids (median values):")
    print(centroids.round(4))
    
    def name_cluster(row):
        # Heuristics based on centroids
        if row["flow_balance_ratio"] > 0.3 and row["turnover_ratio"] < 0.3:
            return "Saver / Accumulator"
        if row["passthrough_score"] > 0.6 and row["turnover_ratio"] > 0.4:
            return "Flow-Through / Intermediary"
        if row["tx_per_active_day"] > 1.0:
            return "Active Operator"
        return "General Multi-Block"
    
    cluster_names = {cid: name_cluster(row) for cid, row in centroids.iterrows()}
    tier2["segment"] = tier2["cluster_id"].map(cluster_names)
    
    # Step G — Write back and add whale flag
    entity_df.loc[tier2.index, "segment"] = tier2["segment"]
    
    # Whale flag: top 1% by total_received_sats
    whale_threshold = entity_df["total_received_sats"].quantile(0.99)
    entity_df["is_whale"] = (entity_df["total_received_sats"] >= whale_threshold).astype(int)
    
    return entity_df.reset_index()
