import pandas as pd
import numpy as np


def compute_returns(df: pd.DataFrame, column: str = "close", horizons: list[int] = [5, 15, 60]) -> pd.DataFrame:
    """
    Compute log returns for specified horizons (in minutes).
    Assumes df is sorted by time.
    """
    for h in horizons:
        df[f"btc_return_{h}m"] = np.log(df[column] / df[column].shift(h))
    return df


def compute_realized_vol(df: pd.DataFrame, column: str = "close", window: int = 60) -> pd.DataFrame:
    """
    Compute realized volatility (standard deviation of log returns) over a sliding window.
    """
    ret = np.log(df[column] / df[column].shift(1))
    df[f"btc_realized_vol_{window/60:.0f}h"] = ret.rolling(window=window).std()
    return df


def join_price_to_tx(tx_df: pd.DataFrame, price_df: pd.DataFrame) -> pd.DataFrame:
    """
    Join transaction timestamps to 1-minute price data.
    Assumes both have 'ts_minute' column.
    """
    return tx_df.merge(price_df, on="ts_minute", how="left")
