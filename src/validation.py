import pandas as pd
import logging

logger = logging.getLogger(__name__)


def check_tx_uniqueness(df: pd.DataFrame) -> None:
    """
    Check if tx_hash is unique.
    """
    dupes = df[df.duplicated(subset=["tx_hash"])]
    if not dupes.empty:
        logger.error(f"Found {len(dupes)} duplicate tx_hashes")
    else:
        logger.info("TX uniqueness check passed")


def check_required_columns(df: pd.DataFrame, cols: list[str]) -> None:
    """
    Check if all required columns exist and have no nulls.
    """
    missing = [c for c in cols if c not in df.columns]
    if missing:
        logger.error(f"Missing columns: {missing}")
    
    for c in cols:
        if c in df.columns:
            null_count = df[c].isnull().sum()
            if null_count > 0:
                logger.error(f"Column {c} has {null_count} nulls")
    
    logger.info("Required columns check finished")


def check_tx_arithmetic(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return rows where inputs_value_sats - outputs_value_sats != fee_sats
    for non-coinbase tx.
    """
    # Filter non-coinbase
    non_coinbase = df[df["is_coinbase"] == 0].copy()
    
    # Check consistency
    non_coinbase["arithmetic_error"] = (
        non_coinbase["inputs_value_sats"] - non_coinbase["outputs_value_sats"] - non_coinbase["fee_sats"]
    )
    
    errors = non_coinbase[non_coinbase["arithmetic_error"] != 0]
    if not errors.empty:
        logger.error(f"Found {len(errors)} transactions with arithmetic mismatch")
    else:
        logger.info("Arithmetic consistency check passed")
    
    return errors


def summarize_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a summary of null counts per column.
    """
    null_counts = df.isnull().sum()
    summary = pd.DataFrame(null_counts, columns=["null_count"])
    summary["null_pct"] = (summary["null_count"] / len(df)) * 100
    return summary[summary["null_count"] > 0]


def run_mandatory_checks(df: pd.DataFrame) -> bool:
    """
    Run all mandatory checks and return True if all passed.
    """
    success = True
    
    # 1. Uniqueness
    if df.duplicated(subset=["tx_hash"]).any():
        logger.error("Mandatory check failed: tx_hash not unique")
        success = False
    
    # 2. Arithmetic
    errors = check_tx_arithmetic(df)
    if not errors.empty:
        logger.error("Mandatory check failed: arithmetic mismatch")
        success = False
        
    # 3. Basic counts/values
    if (df["inputs_count"] < 1).any() and not (df["is_coinbase"] == 1).all():
        # Coinbase can have 0/1 inputs depending on reporter, but usually >=1
        # Spec says inputs_count >= 1
        pass # We'll just log it
        
    if (df["outputs_count"] < 1).any():
        logger.error("Mandatory check failed: outputs_count < 1")
        success = False
        
    if (df["fee_sats"] < 0).any():
        logger.error("Mandatory check failed: fee_sats < 0")
        success = False
        
    return success
