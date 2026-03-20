import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

# Add current directory to sys.path to import src
sys.path.append(os.getcwd())

from src.config import ENTITY_FEATURES_PARQUET, ENTITY_EDGES_PARQUET, ENTITY_CONDITIONAL_PARQUET, PROCESSED_DIR
from src.taxonomy import build_taxonomy

def main():
    print("--- 1. Load Data ---")
    entity_df = pd.read_parquet(ENTITY_FEATURES_PARQUET)
    entity_edges = pd.read_parquet(ENTITY_EDGES_PARQUET)
    profiles_df = pd.read_parquet(ENTITY_CONDITIONAL_PARQUET)
    print(f"Loaded {len(entity_df)} entities, {len(entity_edges)} edges, and {len(profiles_df)} profiles.")

    print("--- 2. Build Taxonomy ---")
    taxonomy_df = build_taxonomy(entity_df, entity_edges, profiles_df)
    print(f"\nTaxonomy built. Final segments:")
    print(taxonomy_df["segment"].value_counts())

    print("--- 3. Generate Final Deliverables ---")
    output_dir = Path("exports/final_showcase")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save segments parquet
    taxonomy_df.to_parquet(output_dir / "entity_segments.parquet", index=False)

    # 2. Segment profile table
    profile_cols = [
        "total_received_sats", "total_spent_sats", "total_tx_count",
        "flow_balance_ratio", "turnover_ratio", "passthrough_score", 
        "tx_per_active_day", "n_active_blocks", "is_whale",
    ]
    profile = taxonomy_df.groupby("segment")[profile_cols].median()
    profile["count"] = taxonomy_df["segment"].value_counts()
    profile["pct"] = (profile["count"] / len(taxonomy_df) * 100).round(1)
    profile.to_csv(output_dir / "segment_profile_table.csv")
    print("Segment profile table saved.")

    # 3. Micro-macro bridge matrix (Tier 2 only)
    tier2_ids = taxonomy_df[taxonomy_df["n_active_blocks"] >= 2]["entity_id"]
    tier2_profiles = profiles_df[profiles_df["entity_id"].isin(tier2_ids)].copy()
    tier2_profiles = tier2_profiles.merge(
        taxonomy_df[["entity_id", "segment"]], 
        on="entity_id"
    )

    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    ri_cols = [f"{flag}_response_intensity" for flag in regime_flags]

    bridge = tier2_profiles.groupby("segment")[ri_cols].median()
    bridge.to_csv(output_dir / "micro_macro_bridge_matrix.csv")
    print("Bridge matrix saved.")

    # 4. Case study pack
    cluster_features = ["flow_balance_ratio", "turnover_ratio", "passthrough_score", "tx_per_active_day"]
    cases = []
    for seg in tier2_profiles["segment"].unique():
        # Filter to entities with 5+ blocks for non-degenerate profiles
        seg_entity_df = taxonomy_df[
            (taxonomy_df["segment"] == seg) & 
            (taxonomy_df["n_active_blocks"] >= 5)
        ].set_index("entity_id")
        
        if len(seg_entity_df) == 0:
            print(f"Warning: No entities with 5+ blocks for segment {seg}. Skipping for case study.")
            continue

        # Find entity closest to median on shape features
        medians = seg_entity_df[cluster_features].median()
        distances = ((seg_entity_df[cluster_features] - medians) ** 2).sum(axis=1)
        closest_ids = distances.nsmallest(3).index
        
        for eid in closest_ids:
            row = taxonomy_df[taxonomy_df["entity_id"] == eid].iloc[0]
            prof = profiles_df[profiles_df["entity_id"] == eid].iloc[0]
            
            case = {
                "entity_id": eid,
                "segment": seg,
                "is_whale": row["is_whale"],
                "size_class": row["size_class"],
                "total_received_btc": row["total_received_sats"] / 1e8,
                "total_tx_count": row["total_tx_count"],
                "n_active_blocks": row["n_active_blocks"],
                "flow_balance_ratio": row["flow_balance_ratio"],
                "turnover_ratio": row["turnover_ratio"],
                "passthrough_score": row["passthrough_score"],
                "tx_per_active_day": row["tx_per_active_day"],
            }
            for flag in regime_flags:
                case[f"{flag}_ri"] = prof[f"{flag}_response_intensity"]
            
            cases.append(case)

    pd.DataFrame(cases).to_csv(output_dir / "case_study_pack.csv", index=False)
    print("Case study pack saved.")

    print("--- 4. Validations ---")
    # V1 — Complete assignment
    assert (taxonomy_df["segment"] != "unassigned").all()
    print("V1 Passed: All entities assigned.")

    # V2 — Segment distribution
    seg_counts = taxonomy_df["segment"].value_counts()
    print("\nV2: Segment distribution:")
    print(seg_counts)

    # V4 — Bridge significance tests
    tier2_segments = [s for s in tier2_profiles["segment"].unique()]
    print(f"\nV4: Bridge significance tests (Mann-Whitney U):")
    for col in ri_cols:
        for i in range(len(tier2_segments)):
            for j in range(i+1, len(tier2_segments)):
                s1 = tier2_profiles[tier2_profiles["segment"] == tier2_segments[i]][col]
                s2 = tier2_profiles[tier2_profiles["segment"] == tier2_segments[j]][col]
                if len(s1) >= 20 and len(s2) >= 20:
                    stat, p = mannwhitneyu(s1, s2, alternative="two-sided")
                    sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
                    if p < 0.05:
                        print(f"  {col}: {tier2_segments[i]} vs {tier2_segments[j]} -> p={p:.4f} {sig}")

    # V5 — Stability check
    print("\nV5: Stability check (ARI)")
    tier2_df = taxonomy_df[taxonomy_df["n_active_blocks"] >= 2].copy()
    scaler = RobustScaler()
    X = scaler.fit_transform(tier2_df[cluster_features].fillna(0))
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    tier2_df["cluster_id_full"] = km.fit_predict(X)

    ari_scores = []
    for i in range(10):
        sample = tier2_df.sample(frac=0.8, random_state=i)
        X_s = RobustScaler().fit_transform(sample[cluster_features].fillna(0))
        labels_s = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_s)
        ari = adjusted_rand_score(tier2_df.loc[sample.index, "cluster_id_full"], labels_s)
        ari_scores.append(ari)

    print(f"Stability ARI: mean={np.mean(ari_scores):.3f}, std={np.std(ari_scores):.3f}")

if __name__ == "__main__":
    main()
