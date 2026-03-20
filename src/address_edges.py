import pandas as pd
from pathlib import Path
from src.raw_io import iter_unique_transactions


def build_tx_address_edges(
    raw_dir: str | Path,
    tx_features_df: pd.DataFrame | None = None,
    price_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build a flattened address-event table from raw transactions.
    One row per (tx_hash, edge_role, address, position).
    """
    edges = []

    # If tx_features_df is provided, we can use it for lookup
    tx_lookup = {}
    if tx_features_df is not None:
        # Pre-filter only relevant columns to save memory
        cols = ["tx_hash", "block_height", "block_time", "ts_minute", "is_coinbase", "is_sw_tx", "btc_price_usd"]
        relevant_df = tx_features_df[cols]
        tx_lookup = relevant_df.set_index("tx_hash").to_dict("index")

    for tx in iter_unique_transactions(raw_dir):
        tx_hash = tx.get("hash")
        
        # Get base info from lookup or raw
        if tx_hash in tx_lookup:
            base_info = tx_lookup[tx_hash]
        else:
            # Fallback to local calculation if not in lookup
            block_dt = pd.to_datetime(tx.get("block_time"), unit="s", utc=True)
            base_info = {
                "block_height": tx.get("block_height"),
                "block_time": tx.get("block_time"),
                "ts_minute": block_dt.floor("min"),
                "is_coinbase": int(tx.get("is_coinbase", False)),
                "is_sw_tx": int(tx.get("is_sw_tx", False)),
                "btc_price_usd": None, # Price join later if needed
            }

        # 1. Inputs (edge_role='input')
        for i, inp in enumerate(tx.get("inputs", [])):
            addresses = inp.get("prev_addresses", [])
            value_sats = inp.get("prev_value", 0)
            script_type = inp.get("prev_type")
            
            for addr in addresses:
                if addr:
                    edge = {
                        "tx_hash": tx_hash,
                        "edge_role": "input",
                        "address": addr,
                        "position": i,
                        "value_sats": value_sats,
                        "script_type": script_type,
                    }
                    edge.update(base_info)
                    edges.append(edge)

        # 2. Outputs (edge_role='output')
        for i, outp in enumerate(tx.get("outputs", [])):
            addresses = outp.get("addresses", [])
            value_sats = outp.get("value", 0)
            script_type = outp.get("type")
            
            for addr in addresses:
                if addr:
                    edge = {
                        "tx_hash": tx_hash,
                        "edge_role": "output",
                        "address": addr,
                        "position": i,
                        "value_sats": value_sats,
                        "script_type": script_type,
                    }
                    edge.update(base_info)
                    edges.append(edge)

    df = pd.DataFrame(edges)
    
    # Calculate value_usd if price is available
    if "btc_price_usd" in df.columns and df["btc_price_usd"].notnull().any():
        df["value_usd"] = (df["value_sats"] / 1e8) * df["btc_price_usd"]
    elif price_df is not None:
        # Join with price_df on ts_minute
        df = df.merge(price_df[["ts_minute", "close"]], on="ts_minute", how="left")
        df = df.rename(columns={"close": "btc_price_usd"})
        df["value_usd"] = (df["value_sats"] / 1e8) * df["btc_price_usd"]
        
    return df
