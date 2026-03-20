import pandas as pd
import numpy as np

def build_regime_table(tx_df: pd.DataFrame, edges_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build standalone macro regime table.
    - Aggregates to block level
    - Derives 5 binary regimes using 80th percentile thresholds
    """
    
    # Step A — Aggregate to block level
    # Ensuring necessary columns exist before aggregation
    needed_cols = [
        "block_height", "ts_minute", "block_time", "tx_hash", 
        "outputs_value_sats", "fee_sats", "vsize", "fee_rate_sat_vb",
        "btc_price_usd", "btc_return_60m", "btc_realized_vol_1h",
        "is_sw_tx", "is_batch"
    ]
    for col in needed_cols:
        if col not in tx_df.columns:
            raise KeyError(f"Column '{col}' missing from tx_df")

    block_agg = tx_df.groupby("block_height").agg(
        ts_minute=("ts_minute", "first"),
        block_time=("block_time", "first"),
        tx_count=("tx_hash", "count"),
        total_output_sats=("outputs_value_sats", "sum"),
        total_fee_sats=("fee_sats", "sum"),
        total_vsize=("vsize", "sum"),
        median_fee_rate=("fee_rate_sat_vb", "median"),
        mean_btc_price=("btc_price_usd", "mean"),
        mean_return_60m=("btc_return_60m", "mean"),
        mean_realized_vol_1h=("btc_realized_vol_1h", "mean"),
        segwit_share=("is_sw_tx", "mean"),
        batch_share=("is_batch", "mean"),
    )

    # Step B — Add concentration metric from edges
    output_edges = edges_df[edges_df["edge_role"] == "output"]
    block_hhi = output_edges.groupby("block_height")["value_sats"].apply(
        lambda s: ((s / s.sum())**2).sum() if s.sum() > 0 else 0
    )
    block_agg["output_value_hhi"] = block_hhi

    block_addr_count = edges_df.groupby("block_height")["address"].nunique()
    block_agg["unique_active_addresses"] = block_addr_count

    # Step C — Compute derived metrics
    block_agg["avg_fee_rate"] = block_agg["total_fee_sats"] / block_agg["total_vsize"]

    # Step D — Apply regime thresholds (80th percentile)
    block_agg["is_bull"] = (block_agg["mean_return_60m"] > block_agg["mean_return_60m"].quantile(0.80)).astype(int)
    block_agg["is_high_vol"] = (block_agg["mean_realized_vol_1h"] > block_agg["mean_realized_vol_1h"].quantile(0.80)).astype(int)
    block_agg["is_high_activity"] = (block_agg["tx_count"] > block_agg["tx_count"].quantile(0.80)).astype(int)
    block_agg["is_high_fee"] = (block_agg["median_fee_rate"] > block_agg["median_fee_rate"].quantile(0.80)).astype(int)
    block_agg["is_concentrated"] = (block_agg["output_value_hhi"] > block_agg["output_value_hhi"].quantile(0.80)).astype(int)

    # Step E — Return the table
    regime_table = block_agg.reset_index()
    
    # Final column ordering
    final_cols = [
        "block_height", "ts_minute", "block_time",
        # Raw metrics
        "tx_count", "total_output_sats", "total_fee_sats", "total_vsize",
        "median_fee_rate", "avg_fee_rate", "mean_btc_price",
        "mean_return_60m", "mean_realized_vol_1h",
        "segwit_share", "batch_share",
        "output_value_hhi", "unique_active_addresses",
        # Binary regime labels
        "is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated",
    ]
    
    return regime_table[final_cols]
