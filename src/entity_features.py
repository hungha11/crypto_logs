import pandas as pd
import numpy as np


def build_entity_edges(edges_df: pd.DataFrame, entity_map_df: pd.DataFrame) -> pd.DataFrame:
    """
    Map address events to entity events.
    Collapses multiple addresses of the same entity in the same transaction/role.
    """
    # Join edges with entity map
    df = edges_df.merge(entity_map_df, on="address", how="left")
    
    # Fill missing with address itself (should not happen if map is global)
    df["entity_id"] = df["entity_id"].fillna(df["address"])
    
    # Aggregate by (tx_hash, entity_id, edge_role)
    # Summable fields: value_sats
    # Consistency fields: block_height, block_time, ts_minute, is_coinbase, is_sw_tx, btc_price_usd
    group_cols = ["tx_hash", "entity_id", "edge_role"]
    agg_cols = {
        "value_sats": "sum",
        "block_height": "first",
        "block_time": "first",
        "ts_minute": "first",
        "is_coinbase": "first",
        "is_sw_tx": "first",
        "btc_price_usd": "first"
    }
    
    entity_edges = df.groupby(group_cols).agg(agg_cols).reset_index()
    
    # Calculate value_usd
    if "btc_price_usd" in entity_edges.columns:
        entity_edges["value_usd"] = (entity_edges["value_sats"] / 1e8) * entity_edges["btc_price_usd"]
        
    return entity_edges


def build_entity_features(entity_edges: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate entity-level events into behavioral features.
    """
    # 1. Basic behavior (similar to address_features but at entity level)
    grouped = entity_edges.groupby(["entity_id", "edge_role"])
    
    # Aggregate values and counts
    agg = grouped.agg({
        "value_sats": ["sum", "count", "mean", "median"],
        "block_time": ["min", "max", "nunique"],
    })
    agg.columns = ["_".join(col).strip() for col in agg.columns.values]
    
    entity_df = agg.unstack(fill_value=0)
    entity_df.columns = ["_".join(col).strip() for col in entity_df.columns.values]
    
    # Reuse renaming logic from address_features
    rename_cols = {
        "value_sats_sum_input": "total_spent_sats",
        "value_sats_sum_output": "total_received_sats",
        "value_sats_count_input": "input_tx_count",
        "value_sats_count_output": "output_tx_count",
        "value_sats_mean_input": "mean_input_size_sats",
        "value_sats_mean_output": "mean_output_size_sats",
        "block_time_min_input": "first_spent_ts",
        "block_time_min_output": "first_received_ts",
        "block_time_nunique_input": "active_days_spent",
        "block_time_nunique_output": "active_days_received",
    }
    entity_df = entity_df.rename(columns=rename_cols)
    
    # Base Aggregations
    entity_df["net_position_sats"] = entity_df["total_received_sats"] - entity_df["total_spent_sats"]
    entity_df["total_tx_count"] = entity_df["input_tx_count"] + entity_df["output_tx_count"]
    
    # 1. Flow Balance: -1 to +1
    entity_df["flow_balance_ratio"] = (entity_df["total_received_sats"] - entity_df["total_spent_sats"]) / (entity_df["total_received_sats"] + entity_df["total_spent_sats"] + 1)
    
    # 2. Turnover Ratio: spent / (received + spent + 1) -> [0, 1] range
    entity_df["turnover_ratio"] = entity_df["total_spent_sats"] / (entity_df["total_received_sats"] + entity_df["total_spent_sats"] + 1)
    
    # 3. Activity Intensity: TXs per active day
    entity_df["tx_per_active_day"] = entity_df["total_tx_count"] / (entity_df["active_days_spent"] + entity_df["active_days_received"] + 1)
    
    # 4. Passthrough Score (Refined)
    total_flow = entity_df["total_received_sats"] + entity_df["total_spent_sats"]
    entity_df["passthrough_score"] = 1 - (np.abs(entity_df["net_position_sats"]) / (total_flow + 1))
    
    # Overall lifecycles
    overall_agg = entity_edges.groupby("entity_id").agg({
        "block_time": ["min", "max", "nunique"],
    })
    overall_agg.columns = ["first_seen_overall", "last_seen_overall", "active_days"]
    entity_df = entity_df.join(overall_agg)
    entity_df["lifetime_days"] = (entity_df["last_seen_overall"] - entity_df["first_seen_overall"]) / (24 * 3600)

    entity_df = entity_df.reset_index()
    return entity_df
