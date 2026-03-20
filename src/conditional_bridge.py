import pandas as pd
import numpy as np

def build_conditional_profiles(entity_edges: pd.DataFrame, regime_df: pd.DataFrame) -> pd.DataFrame:
    """
    Measure how each entity's behavior shifts under different macro regimes.
    Produces one row per entity with conditional flow and activity shares.
    """
    
    # Step A — Join entity edges with regime labels on block_height
    regime_cols = ["block_height", "is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    df = entity_edges.merge(regime_df[regime_cols], on="block_height", how="left")
    
    # Step B — Compute signed flow
    df["signed_value"] = np.where(
        df["edge_role"] == "output",
        df["value_sats"],
        -df["value_sats"]
    )
    
    # Step C — Compute per-entity totals (denominators for normalization)
    entity_totals = df.groupby("entity_id").agg(
        total_abs_flow=("value_sats", "sum"),
        total_tx_count=("signed_value", "count"),
    ).replace(0, 1)  # avoid division by zero
    
    # Step D — Loop over each regime flag and compute conditional metrics
    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    all_results = []
    
    for flag in regime_flags:
        base_rate = regime_df[flag].mean()  # fraction of blocks where regime is active
        
        active = df[df[flag] == 1].groupby("entity_id").agg(
            net_flow=("signed_value", "sum"),
            tx_count=("signed_value", "count"),
        )
        
        # Normalize by entity totals
        # Join ensures all entities are present even if they had no activity in this regime
        merged = active.join(entity_totals, how="right").fillna(0)
        
        result = pd.DataFrame({
            f"{flag}_net_flow_active": merged["net_flow"],
            f"{flag}_flow_share": merged["net_flow"] / merged["total_abs_flow"],
            f"{flag}_activity_share": merged["tx_count"] / merged["total_tx_count"],
            f"{flag}_response_intensity": (merged["tx_count"] / merged["total_tx_count"]) - base_rate,
        }, index=merged.index)
        
        all_results.append(result)
        
    # Step E — Combine and winsorize
    profiles = pd.concat(all_results, axis=1).fillna(0)
    
    # Winsorize / Clip all columns at 1st/99th percentile
    for col in profiles.columns:
        lo, hi = profiles[col].quantile(0.01), profiles[col].quantile(0.99)
        profiles[col] = profiles[col].clip(lo, hi)
        
    profiles = profiles.reset_index()
    return profiles
