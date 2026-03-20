import pandas as pd
import numpy as np
from src.config import (
    ENTITY_SEGMENTS_PARQUET, 
    ENTITY_CONDITIONAL_PARQUET, 
    ENTITY_PNL_PARQUET,
    INVESTOR_PROFILES_PARQUET
)
from src.investor_profile import build_investor_profiles

def main():
    print("Loading data layers...")
    entity_df = pd.read_parquet(ENTITY_SEGMENTS_PARQUET)
    profiles_df = pd.read_parquet(ENTITY_CONDITIONAL_PARQUET)
    pnl_df = pd.read_parquet(ENTITY_PNL_PARQUET)
    
    print("Building investor profiles...")
    df = build_investor_profiles(entity_df, profiles_df, pnl_df)
    
    print(f"Saving to {INVESTOR_PROFILES_PARQUET}...")
    df.to_parquet(INVESTOR_PROFILES_PARQUET)
    
    print("\n--- Validation ---")
    # V1. Complete classification
    assert (df["investment_objective"] != "Unclassified").all()
    print("\nInvestment Objective Distribution:")
    print(df["investment_objective"].value_counts())

    # V2. Risk appetite distribution (multi-block only)
    multi = df[df["n_active_blocks"] >= 2]
    print("\nRisk Appetite Distribution (Multi-block):")
    print(multi["risk_appetite"].value_counts())

    # V3. Cross-tab: segment × investment objective
    print("\nSegment vs Investment Objective:")
    print(pd.crosstab(df["segment"], df["investment_objective"]))

    # V7. PnL by investment objective
    print("\nPnL by Investment Objective (Median):")
    pnl_summary = df.groupby("investment_objective")[["realized_pnl_usd", "unrealized_pnl_usd", "sopr"]].median()
    print(pnl_summary)

if __name__ == "__main__":
    main()
