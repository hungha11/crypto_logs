import pandas as pd
import numpy as np

def build_entity_pnl(entity_edges: pd.DataFrame) -> pd.DataFrame:
    """
    For every entity, compute acquisition cost basis, disposal price, 
    realized PnL, unrealized PnL, and SOPR.
    """
    # Separate receives (outputs) and spends (inputs)
    receives = entity_edges[entity_edges["edge_role"] == "output"].copy()
    spends = entity_edges[entity_edges["edge_role"] == "input"].copy()

    # Step A — Compute per-entity acquisition metrics
    # weighted average acquisition price per entity
    receives["value_usd"] = (receives["value_sats"] / 1e8) * receives["btc_price_usd"]

    acq = receives.groupby("entity_id").agg(
        total_received_sats=("value_sats", "sum"),
        total_received_usd=("value_usd", "sum"),
        n_receives=("value_sats", "count"),
        first_receive_price=("btc_price_usd", "first"),
        last_receive_price=("btc_price_usd", "last"),
    )
    # Avoid division by zero
    acq["avg_acquisition_price"] = np.where(
        acq["total_received_sats"] > 0,
        acq["total_received_usd"] / (acq["total_received_sats"] / 1e8),
        0.0
    )

    # Step B — Same for disposals
    spends["value_usd"] = (spends["value_sats"] / 1e8) * spends["btc_price_usd"]

    disp = spends.groupby("entity_id").agg(
        total_spent_sats=("value_sats", "sum"),
        total_spent_usd=("value_usd", "sum"),
        n_spends=("value_sats", "count"),
        first_spend_price=("btc_price_usd", "first"),
        last_spend_price=("btc_price_usd", "last"),
    )
    disp["avg_disposal_price"] = np.where(
        disp["total_spent_sats"] > 0,
        disp["total_spent_usd"] / (disp["total_spent_sats"] / 1e8),
        0.0
    )

    # Step C — Join and compute PnL metrics
    pnl = acq.join(disp, how="outer").fillna(0)

    # Net position in sats
    pnl["net_position_sats"] = pnl["total_received_sats"] - pnl["total_spent_sats"]

    # SOPR: avg_disposal_price / avg_acquisition_price
    # Only meaningful for entities that both received AND spent
    has_both = (pnl["total_received_sats"] > 0) & (pnl["total_spent_sats"] > 0)
    pnl["sopr"] = np.where(
        has_both & (pnl["avg_acquisition_price"] > 0),
        pnl["avg_disposal_price"] / pnl["avg_acquisition_price"],
        np.nan
    )

    # Realized PnL (USD): only on the spent portion
    pnl["realized_pnl_usd"] = np.where(
        has_both,
        (pnl["avg_disposal_price"] - pnl["avg_acquisition_price"]) * (pnl["total_spent_sats"] / 1e8),
        0.0
    )

    # Unrealized PnL (USD): on the remaining position
    # Use the last known price in the dataset as "current price"
    last_price = entity_edges["btc_price_usd"].dropna().iloc[-1]
    pnl["unrealized_pnl_usd"] = np.where(
        pnl["net_position_sats"] > 0,
        (last_price - pnl["avg_acquisition_price"]) * (pnl["net_position_sats"] / 1e8),
        0.0
    )

    # PnL category
    pnl["pnl_status"] = "no_activity"
    pnl.loc[pnl["realized_pnl_usd"] > 0.01, "pnl_status"] = "realized_profit"
    pnl.loc[pnl["realized_pnl_usd"] < -0.01, "pnl_status"] = "realized_loss"
    
    # Unrealized portion
    mask_unrealized_prof = (pnl["pnl_status"] == "no_activity") & (pnl["unrealized_pnl_usd"] > 0.01)
    pnl.loc[mask_unrealized_prof, "pnl_status"] = "unrealized_profit"
    
    mask_unrealized_loss = (pnl["pnl_status"] == "no_activity") & (pnl["unrealized_pnl_usd"] < -0.01)
    pnl.loc[mask_unrealized_loss, "pnl_status"] = "unrealized_loss"
    
    mask_breakeven = (pnl["pnl_status"] == "no_activity") & (pnl["net_position_sats"] != 0)
    pnl.loc[mask_breakeven, "pnl_status"] = "breakeven"

    return pnl.reset_index()
