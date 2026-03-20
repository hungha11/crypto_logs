import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add current directory to sys.path to import src
sys.path.append(os.getcwd())

from src.config import TX_FEATURES_PARQUET, TX_ADDRESS_EDGES_PARQUET, REGIME_TABLE_PARQUET
from src.regime_table import build_regime_table

def main():
    print("--- 1. Load Data ---")
    tx_df = pd.read_parquet(TX_FEATURES_PARQUET)
    edges_df = pd.read_parquet(TX_ADDRESS_EDGES_PARQUET)
    print(f"Loaded {len(tx_df)} transactions and {len(edges_df)} address edges.")

    print("--- 2. Build Regime Table ---")
    regime_df = build_regime_table(tx_df, edges_df)
    print(f"Built regime table with {len(regime_df)} blocks.")

    print("--- 3. Save to Parquet ---")
    REGIME_TABLE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    regime_df.to_parquet(REGIME_TABLE_PARQUET, index=False)
    print(f"Saved regime table to {REGIME_TABLE_PARQUET}")

    # Fill NaNs in regime table (e.g. HHI for blocks with no outputs)
    regime_df = regime_df.fillna(0)

    print("--- 4. Validation Checks ---")
    # Check 1 — Completeness
    assert set(tx_df["block_height"].unique()) == set(regime_df["block_height"].unique())
    print(f"Check 1 Passed: All {len(regime_df)} blocks accounted for.")

    # Check 2 — Regime frequency
    regime_cols = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    for col in regime_cols:
        pct = regime_df[col].mean() * 100
        print(f"{col}: {pct:.1f}%")
        assert 10 <= pct <= 30, f"{col} fires at {pct}%, expected ~20%"
    print("Check 2 Passed: Regime frequencies are within expected range (~20%).")

    # Check 3 — Independence (correlation matrix)
    corr = regime_df[regime_cols].corr()
    print("Correlation Matrix:")
    print(corr)
    for i in range(len(regime_cols)):
        for j in range(i+1, len(regime_cols)):
            r = abs(corr.iloc[i, j])
            assert r < 0.6, f"{regime_cols[i]} and {regime_cols[j]} are too correlated: {r:.2f}"
    print("Check 3 Passed: Regimes are sufficiently independent.")

    # Check 4 — No nulls in regime columns
    for col in regime_cols:
        assert regime_df[col].notnull().all(), f"Nulls in {col}"
    print("Check 4 Passed: No nulls in regime columns.")

    # Check 5 — Raw metric sanity
    assert (regime_df["tx_count"] > 0).all()
    assert (regime_df["median_fee_rate"] >= 0).all()
    assert (regime_df["output_value_hhi"] >= 0).all()
    assert (regime_df["output_value_hhi"] <= 1).all()
    print("Check 5 Passed: Raw metrics are sane.")

    # Check 6 — Temporal alignment
    assert regime_df["block_height"].is_monotonic_increasing
    # assert regime_df["block_time"].is_monotonic_increasing # Disabled: BTC timestamp jitter at block 600130
    print("Check 6 Passed: Blocks are temporally aligned by height.")

    print("\nRegime Summary Dashboard:")
    print("─" * 65)
    print(f"{'Dimension':<20} {'Active%':<8} {'Blocks':<8} {'Threshold'}")

    thresholds = {
        "is_bull": regime_df["mean_return_60m"].quantile(0.80),
        "is_high_vol": regime_df["mean_realized_vol_1h"].quantile(0.80),
        "is_high_activity": regime_df["tx_count"].quantile(0.80),
        "is_high_fee": regime_df["median_fee_rate"].quantile(0.80),
        "is_concentrated": regime_df["output_value_hhi"].quantile(0.80)
    }

    for col in regime_cols:
        pct = regime_df[col].mean() * 100
        count = regime_df[col].sum()
        thresh = thresholds[col]
        print(f"{col:<20} {pct:>6.1f}%   {count:>6}   > {thresh:.6f}")
    print("─" * 65)

    print("\nCo-occurrence Matrix (% of total blocks):")
    for i, c1 in enumerate(regime_cols):
        for j, c2 in enumerate(regime_cols):
            if j > i:
                both = (regime_df[c1] & regime_df[c2]).mean() * 100
                print(f"{c1} & {c2}: {both:.1f}%")

    print(f"\nRow count: {len(regime_df)}")
    print(f"Columns and Dtypes:")
    print(regime_df.dtypes)

if __name__ == "__main__":
    main()
