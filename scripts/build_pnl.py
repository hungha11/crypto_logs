import pandas as pd
import numpy as np
from src.config import ENTITY_EDGES_PARQUET, ENTITY_FEATURES_PARQUET, ENTITY_PNL_PARQUET
from src.pnl import build_entity_pnl

def main():
    print("Loading entity edges...")
    entity_edges = pd.read_parquet(ENTITY_EDGES_PARQUET)
    
    print("Computing entity-level PnL...")
    pnl_df = build_entity_pnl(entity_edges)
    
    print(f"Saving to {ENTITY_PNL_PARQUET}...")
    pnl_df.to_parquet(ENTITY_PNL_PARQUET)
    
    # Validation
    entity_df = pd.read_parquet(ENTITY_FEATURES_PARQUET)
    
    print("\n--- Validation ---")
    # V1. Row count matches entity features
    print(f"PnL Rows: {len(pnl_df)}, Entity Rows: {len(entity_df)}")
    assert len(pnl_df) == len(entity_df)

    # V2. No negative received/spent totals
    assert (pnl_df["total_received_sats"] >= 0).all()
    assert (pnl_df["total_spent_sats"] >= 0).all()

    # V3. SOPR distribution
    has_sopr = pnl_df["sopr"].notnull()
    print(f"Entities with SOPR: {has_sopr.sum()} ({has_sopr.mean():.1%})")
    if has_sopr.any():
        print(f"SOPR: mean={pnl_df.loc[has_sopr, 'sopr'].mean():.4f}, "
              f"median={pnl_df.loc[has_sopr, 'sopr'].median():.4f}")

    # V4. PnL status distribution
    print("\nPnL Status Distribution:")
    print(pnl_df["pnl_status"].value_counts())

    # V5. Realized PnL summary
    print(f"\nRealized PnL: mean=${pnl_df['realized_pnl_usd'].mean():.2f}, "
          f"median=${pnl_df['realized_pnl_usd'].median():.2f}, "
          f"total=${pnl_df['realized_pnl_usd'].sum():.2f}")

    # V6. Aggregate check
    print(f"Aggregate realized PnL: ${pnl_df['realized_pnl_usd'].sum():.2f}")

if __name__ == "__main__":
    main()
