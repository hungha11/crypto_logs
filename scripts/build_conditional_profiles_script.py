import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add current directory to sys.path to import src
sys.path.append(os.getcwd())

from src.config import ENTITY_EDGES_PARQUET, REGIME_TABLE_PARQUET, ENTITY_CONDITIONAL_PARQUET, ENTITY_FEATURES_PARQUET
from src.conditional_bridge import build_conditional_profiles

def main():
    print("--- 1. Load Data ---")
    entity_edges = pd.read_parquet(ENTITY_EDGES_PARQUET)
    regime_df = pd.read_parquet(REGIME_TABLE_PARQUET)
    entity_df = pd.read_parquet(ENTITY_FEATURES_PARQUET)
    print(f"Loaded {len(entity_edges)} entity edges, {len(regime_df)} blocks, and {len(entity_df)} entity features.")

    print("--- 2. Build Conditional Profiles ---")
    profiles_df = build_conditional_profiles(entity_edges, regime_df)
    print(f"Built conditional profiles for {len(profiles_df)} entities.")

    print("--- 3. Save to Parquet ---")
    ENTITY_CONDITIONAL_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    profiles_df.to_parquet(ENTITY_CONDITIONAL_PARQUET, index=False)
    print(f"Saved conditional profiles to {ENTITY_CONDITIONAL_PARQUET}")

    print("--- 4. Validation Checks ---")
    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]

    # V1. Row count matches entity features
    print(f"V1: Profiles: {len(profiles_df)}, Entity features: {len(entity_df)}")
    assert len(profiles_df) == len(entity_df)

    # V2. Mean response intensity near zero for each regime
    for flag in regime_flags:
        col = f"{flag}_response_intensity"
        m = profiles_df[col].mean()
        print(f"V2: {col}: mean = {m:.6f}")

    # V3. Response intensity has non-trivial variance
    for flag in regime_flags:
        col = f"{flag}_response_intensity"
        s = profiles_df[col].std()
        print(f"V3: {col}: std = {s:.6f}")
        assert s > 0

    # V4. Activity share bounded [0, 1]
    for flag in regime_flags:
        col = f"{flag}_activity_share"
        mi, ma = profiles_df[col].min(), profiles_df[col].max()
        print(f"V4: {col}: min={mi:.4f}, max={ma:.4f}")
        assert 0 <= mi <= 1 and 0 <= ma <= 1

    # V5. Coinbase entities should show near-zero response intensity
    cb_ents = entity_edges[entity_edges["is_coinbase"] == 1]["entity_id"].unique()
    coinbase_profiles = profiles_df[profiles_df["entity_id"].isin(cb_ents)]
    print(f"\nV5: Coinbase entity count: {len(coinbase_profiles)}")
    for flag in regime_flags:
        col = f"{flag}_response_intensity"
        med = coinbase_profiles[col].median()
        print(f"Coinbase {col}: median = {med:.6f}")

    # V6. Describe each response intensity distribution
    for flag in regime_flags:
        col = f"{flag}_response_intensity"
        print(f"\nV6: {col} description:")
        print(profiles_df[col].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]))

    # V7. Correlation between response intensities across regimes
    ri_cols = [f"{flag}_response_intensity" for flag in regime_flags]
    print("\nV7: Response intensity correlations:")
    print(profiles_df[ri_cols].corr().round(3))

if __name__ == "__main__":
    main()
