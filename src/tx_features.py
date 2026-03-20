import pandas as pd
import numpy as np
from pathlib import Path
from src.raw_io import iter_unique_transactions


def build_tx_features(
    raw_dir: str | Path,
    price_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build transaction-level features from raw JSON files.
    """
    rows = []

    for tx in iter_unique_transactions(raw_dir):
        # Base fields
        fee_sats = tx.get("fee", 0)
        vsize = tx.get("vsize", 1)  # Avoid division by zero
        inputs_count = tx.get("inputs_count", 0)
        outputs_count = tx.get("outputs_count", 0)
        inputs_value_sats = tx.get("inputs_value", 0)
        outputs_value_sats = tx.get("outputs_value", 0)

        # Input values and addresses
        input_values = [i.get("prev_value", 0) for i in tx.get("inputs", []) if "prev_value" in i]
        output_values = [o.get("value", 0) for o in tx.get("outputs", []) if "value" in o]
        
        input_addresses = []
        for i in tx.get("inputs", []):
            addrs = i.get("prev_addresses", [])
            if addrs:
                input_addresses.extend(addrs)
        
        output_addresses = []
        for o in tx.get("outputs", []):
            addrs = o.get("addresses", [])
            if addrs:
                output_addresses.extend(addrs)

        # Derived structural features
        row = {
            "tx_hash": tx.get("hash"),
            "block_height": tx.get("block_height"),
            "block_time": tx.get("block_time"),
            "fee_sats": fee_sats,
            "inputs_count": inputs_count,
            "outputs_count": outputs_count,
            "inputs_value_sats": inputs_value_sats,
            "outputs_value_sats": outputs_value_sats,
            "size": tx.get("size"),
            "vsize": vsize,
            "weight": tx.get("weight"),
            "version": tx.get("version"),
            "lock_time": tx.get("lock_time"),
            "is_sw_tx": int(tx.get("is_sw_tx", False)),
            "is_coinbase": int(tx.get("is_coinbase", False)),
            "is_double_spend": int(tx.get("is_double_spend", False)),
        }

        # Derived fields
        row["fee_rate_sat_vb"] = fee_sats / vsize if vsize > 0 else 0
        row["avg_input_value_sats"] = inputs_value_sats / inputs_count if inputs_count > 0 else 0
        row["avg_output_value_sats"] = outputs_value_sats / outputs_count if outputs_count > 0 else 0
        row["max_input_value_sats"] = max(input_values) if input_values else 0
        row["max_output_value_sats"] = max(output_values) if output_values else 0
        row["io_count_ratio"] = inputs_count / outputs_count if outputs_count > 0 else 0
        row["io_value_ratio"] = inputs_value_sats / outputs_value_sats if outputs_value_sats > 0 else 0
        
        unique_in = set(input_addresses)
        unique_out = set(output_addresses)
        row["unique_input_addrs"] = len(unique_in)
        row["unique_output_addrs"] = len(unique_out)
        row["unique_addrs_total"] = len(unique_in | unique_out)

        # Structural flags
        row["is_1in_1out"] = int(inputs_count == 1 and outputs_count == 1)
        row["is_1in_2out"] = int(inputs_count == 1 and outputs_count == 2)
        row["is_consolidation"] = int(inputs_count >= 5 and outputs_count <= 2)
        row["is_batch"] = int(outputs_count >= 10)
        row["is_self_spend"] = int(len(unique_in & unique_out) > 0)

        rows.append(row)

    df = pd.DataFrame(rows)
    
    # Timestamp fields
    df["block_dt"] = pd.to_datetime(df["block_time"], unit="s", utc=True)
    df["ts_minute"] = df["block_dt"].dt.floor("min")

    # Optional price join
    if price_df is not None:
        # Prepare price_df (assumes it has ts_minute and returns calculated)
        df = df.merge(price_df, on="ts_minute", how="left")
        
        # Rename price column to match spec
        if "close" in df.columns:
            df = df.rename(columns={"close": "btc_price_usd"})
        
        # Derived USD values
        df["value_usd"] = (df["outputs_value_sats"] / 1e8) * df["btc_price_usd"]
        df["fee_usd"] = (df["fee_sats"] / 1e8) * df["btc_price_usd"]

        # Derived USD values
        df["value_usd"] = (df["outputs_value_sats"] / 1e8) * df["btc_price_usd"]
        df["fee_usd"] = (df["fee_sats"] / 1e8) * df["btc_price_usd"]

    return df
