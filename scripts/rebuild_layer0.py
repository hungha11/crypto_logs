import os
import sys
import pandas as pd
from pathlib import Path

# Add current directory to sys.path to import src
sys.path.append(os.getcwd())

from src.config import RAW_DIR, PRICE_PARQUET, TX_FEATURES_PARQUET, TX_ADDRESS_EDGES_PARQUET
from src.price_utils import compute_returns, compute_realized_vol
from src.tx_features import build_tx_features
from src.address_edges import build_tx_address_edges
from src.validation import run_mandatory_checks, summarize_nulls

def rebuild_layer0():
    print("--- 1. Load Price Data ---")
    if not PRICE_PARQUET.exists():
        print(f"Error: {PRICE_PARQUET} not found.")
        return
    
    price_df = pd.read_parquet(PRICE_PARQUET)
    price_df = compute_returns(price_df, column="close", horizons=[5, 15, 60])
    price_df = compute_realized_vol(price_df, column="close", window=60)
    print(f"Loaded {len(price_df)} rows of price data")

    print("--- 2. Build TX Features ---")
    tx_df = build_tx_features(RAW_DIR, price_df=price_df)
    print(f"Built features for {len(tx_df)} unique transactions")

    print("--- 3. Run Validations ---")
    is_valid = run_mandatory_checks(tx_df)
    if is_valid:
        print("✅ All mandatory checks passed!")
    else:
        print("❌ Some validation checks failed.")

    print("--- 4. Save Features ---")
    TX_FEATURES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    tx_df.to_parquet(TX_FEATURES_PARQUET, index=False)
    print(f"Saved tx features to {TX_FEATURES_PARQUET}")

    print("--- 5. Build Address Edges ---")
    edges_df = build_tx_address_edges(RAW_DIR, tx_features_df=tx_df)
    print(f"Built {len(edges_df)} address edges")

    print("--- 6. Save Edges ---")
    TX_ADDRESS_EDGES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    edges_df.to_parquet(TX_ADDRESS_EDGES_PARQUET, index=False)
    print(f"Saved address edges to {TX_ADDRESS_EDGES_PARQUET}")

if __name__ == "__main__":
    rebuild_layer0()
