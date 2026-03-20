import ccxt
import pandas as pd
from pathlib import Path


def collect_btc(start: str, end: str, timeframe: str = "1m") -> pd.DataFrame:
    """
    Collect BTC/USDT OHLCV data from Binance using CCXT.

    Args:
        start (str): start datetime in ISO format (e.g. '2019-10-18')
        end (str): end datetime in ISO format
        timeframe (str): candle timeframe (default '1m')

    Returns:
        pd.DataFrame: OHLCV dataframe with required schema
    """

    exchange = ccxt.binance({"enableRateLimit": True})
    symbol = "BTC/USDT"

    # Handle date-only strings by adding time component
    if "T" not in start:
        start = start + "T00:00:00"
    if "T" not in end:
        end = end + "T23:59:59"

    since = exchange.parse8601(start)
    end_ts = exchange.parse8601(end)

    all_data = []
    print(f"Collecting {symbol} {timeframe} from {start} to {end}...")

    while since < end_ts:
        data = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)

        if not data:
            break

        all_data.extend(data)
        last_ts = data[-1][0]

        # Safety: avoid infinite loop
        if last_ts <= since:
            break

        # Move forward
        since = last_ts + 1

    # Convert to DataFrame
    df = pd.DataFrame(
        all_data, columns=["timestamp_ms", "open", "high", "low", "close", "volume"]
    )

    # Convert time
    df["ts"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df["ts_minute"] = df["ts"].dt.floor("min")

    # Filter exact range
    df = df[(df["timestamp_ms"] >= exchange.parse8601(start)) & (df["timestamp_ms"] <= end_ts)]

    # Sort and Dedupe
    df = df.sort_values("timestamp_ms").drop_duplicates(subset=["timestamp_ms"])

    # Reset index
    df = df.reset_index(drop=True)

    # Reorder columns to match spec
    cols = [
        "timestamp_ms",
        "ts",
        "ts_minute",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    df = df[cols]

    return df


def save_price_data(df: pd.DataFrame, output_path: str | Path):
    """
    Save price data to parquet.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    # Example range for block 600,000 (~2019-10-18)
    price_df = collect_btc(start="2019-10-18", end="2019-11-03")
    save_price_data(price_df, "data/market/btc_1m.parquet")