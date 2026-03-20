import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import mannwhitneyu

# Add current directory to sys.path to import src
sys.path.append(os.getcwd())

from src.config import (
    ENTITY_FEATURES_PARQUET, 
    ENTITY_EDGES_PARQUET, 
    ENTITY_CONDITIONAL_PARQUET,
    REGIME_TABLE_PARQUET,
    EXPORTS_DIR
)

def main():
    output_dir = EXPORTS_DIR / "final_showcase"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("--- 1. Load Data ---")
    taxonomy_df = pd.read_parquet(output_dir / "entity_segments.parquet")
    profiles_df = pd.read_parquet(ENTITY_CONDITIONAL_PARQUET)
    entity_edges = pd.read_parquet(ENTITY_EDGES_PARQUET)
    print(f"Loaded {len(taxonomy_df)} entities, {len(entity_edges)} edges, and {len(profiles_df)} profiles.")

    print("\n--- 2. Compute Blocks Per Entity & Tiers ---")
    blocks_per_entity = entity_edges.groupby("entity_id")["block_height"].nunique()
    taxonomy_df = taxonomy_df.set_index("entity_id")
    taxonomy_df["n_active_blocks"] = blocks_per_entity
    taxonomy_df["n_active_blocks"] = taxonomy_df["n_active_blocks"].fillna(1).astype(int)

    tier_filters = [
        ("2+ blocks", taxonomy_df[taxonomy_df["n_active_blocks"] >= 2].index),
        ("5+ blocks", taxonomy_df[taxonomy_df["n_active_blocks"] >= 5].index),
        ("10+ blocks", taxonomy_df[taxonomy_df["n_active_blocks"] >= 10].index)
    ]

    for label, ids in tier_filters:
        sub = taxonomy_df.loc[taxonomy_df.index.isin(ids)]
        print(f"\n{label} ({len(sub)} entities):")
        print(sub["segment"].value_counts())

    print("\n--- 3. Build Bridge Matrix Variants ---")
    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    ri_cols = [f"{flag}_response_intensity" for flag in regime_flags]
    tier2_segments = ["Saver / Accumulator", "Flow-Through / Intermediary", "General Multi-Block"]

    def build_bridge(taxonomy_df, profiles_df, entity_ids, agg_func):
        sub_profiles = profiles_df[profiles_df["entity_id"].isin(entity_ids)].copy()
        sub_profiles = sub_profiles.merge(
            taxonomy_df[["segment"]].reset_index(),
            on="entity_id"
        )
        # Only Tier 2 segments
        sub_profiles = sub_profiles[sub_profiles["segment"].isin(tier2_segments)]
        
        bridge = sub_profiles.groupby("segment")[ri_cols].agg(agg_func)
        return bridge, sub_profiles

    tier2_ids = tier_filters[0][1]
    tier5_ids = tier_filters[1][1]

    bridge_median, _ = build_bridge(taxonomy_df, profiles_df, tier2_ids, "median")
    bridge_mean, _ = build_bridge(taxonomy_df, profiles_df, tier2_ids, "mean")
    bridge_5plus_mean, profiles_5plus = build_bridge(taxonomy_df, profiles_df, tier5_ids, "mean")
    bridge_5plus_median, _ = build_bridge(taxonomy_df, profiles_df, tier5_ids, "median")

    print("\nBridge (2+ blocks, median):")
    print(bridge_median.round(4))
    print("\nBridge (5+ blocks, mean):")
    print(bridge_5plus_mean.round(4))

    print("\n--- 4. Significance Tests (5+ blocks) ---")
    print("Significance tests (5+ blocks, Mann-Whitney U):")
    for col in ri_cols:
        for i in range(len(tier2_segments)):
            for j in range(i+1, len(tier2_segments)):
                s1 = profiles_5plus[profiles_5plus["segment"] == tier2_segments[i]][col]
                s2 = profiles_5plus[profiles_5plus["segment"] == tier2_segments[j]][col]
                if len(s1) >= 20 and len(s2) >= 20:
                    stat, p = mannwhitneyu(s1, s2, alternative="two-sided")
                    sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
                    median_diff = s1.median() - s2.median()
                    print(f"  {col}: {tier2_segments[i]} vs {tier2_segments[j]} "
                          f"-> p={p:.4f}{sig}, median_diff={median_diff:.4f}, "
                          f"n1={len(s1)}, n2={len(s2)}")

    print("\n--- 5. Save Primary Bridge and Comparison ---")
    # Save 5+ mean as primary
    bridge_5plus_mean.to_csv(output_dir / "micro_macro_bridge_matrix.csv")
    print(f"Primary bridge (5+ mean) saved to {output_dir / 'micro_macro_bridge_matrix.csv'}")

    comparison = pd.concat({
        "2+_median": bridge_median,
        "2+_mean": bridge_mean,
        "5+_median": bridge_5plus_median,
        "5+_mean": bridge_5plus_mean,
    }, axis=0)
    comparison.to_csv(output_dir / "bridge_comparison_all_methods.csv")
    print(f"Comparison table saved to {output_dir / 'bridge_comparison_all_methods.csv'}")

if __name__ == "__main__":
    main()
