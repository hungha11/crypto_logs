import pandas as pd
import numpy as np

def build_investor_profiles(entity_df: pd.DataFrame, profiles_df: pd.DataFrame, pnl_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify every entity with an investment_objective label and a 
    risk_appetite label based on existing features.
    """
    df = entity_df.set_index("entity_id").copy()

    # Step A — Investment objective classification (deterministic rules with priority)
    df["investment_objective"] = "Unclassified"

    # Priority 1: Store of Value / HODLer (most restrictive, requires multi-block holding)
    is_hodler = (
        (df["flow_balance_ratio"] > 0.5) & 
        (df["turnover_ratio"] < 0.1) &
        (df["n_active_blocks"] >= 2)
    )
    df.loc[is_hodler & (df["investment_objective"] == "Unclassified"), "investment_objective"] = "Store of Value"

    # Priority 2: Distribution / Exit
    is_exit = (
        (df["flow_balance_ratio"] < -0.3) & 
        (df["turnover_ratio"] > 0.5)
    )
    df.loc[is_exit & (df["investment_objective"] == "Unclassified"), "investment_objective"] = "Distribution / Exit"

    # Priority 3: Payment / Utility
    is_payment = (
        (df["passthrough_score"] > 0.7) & 
        (df["turnover_ratio"] > 0.4)
    )
    df.loc[is_payment & (df["investment_objective"] == "Unclassified"), "investment_objective"] = "Payment / Utility"

    # Priority 4: Active Trader
    is_trader = (
        (df["n_active_blocks"] >= 3) & 
        (df["turnover_ratio"].between(0.2, 0.8)) & 
        (df["flow_balance_ratio"].between(-0.5, 0.5))
    )
    df.loc[is_trader & (df["investment_objective"] == "Unclassified"), "investment_objective"] = "Active Trader"

    # Priority 5: Accumulation
    is_accumulating = (
        (df["flow_balance_ratio"].between(0.1, 0.5)) & 
        (df["turnover_ratio"].between(0.1, 0.4))
    )
    df.loc[is_accumulating & (df["investment_objective"] == "Unclassified"), "investment_objective"] = "Accumulation"

    # Priority 6: Casual / One-Time
    is_casual = (df["n_active_blocks"] == 1)
    df.loc[is_casual & (df["investment_objective"] == "Unclassified"), "investment_objective"] = "Casual / One-Time"

    # Fallback
    df.loc[df["investment_objective"] == "Unclassified", "investment_objective"] = "Mixed / Unclear"

    # Step B — Risk appetite classification
    # Join with conditional profiles (RI columns)
    ri_cols_needed = [
        "is_bull_response_intensity", 
        "is_high_vol_response_intensity",
        "is_high_activity_response_intensity",
        "is_high_fee_response_intensity",
        "is_concentrated_response_intensity"
    ]
    df = df.join(
        profiles_df.set_index("entity_id")[ri_cols_needed],
        how="left"
    ).fillna({col: 0 for col in ri_cols_needed})

    # Risk classification rules
    is_multi = df["n_active_blocks"] >= 2
    df["risk_appetite"] = "Undetermined"
    
    # Use high vol response as primary proxy for risk appetite
    risk_seeking = (is_multi & (df["is_high_vol_response_intensity"] > 0.05))
    df.loc[risk_seeking, "risk_appetite"] = "Risk-Seeking"

    risk_averse = (is_multi & (df["is_high_vol_response_intensity"] < -0.05))
    df.loc[risk_averse, "risk_appetite"] = "Risk-Averse"

    risk_neutral = (is_multi & (df["risk_appetite"] == "Undetermined"))
    df.loc[risk_neutral, "risk_appetite"] = "Risk-Neutral"

    # Override for single block
    df.loc[~is_multi, "risk_appetite"] = "Insufficient Data"

    # Step C — Join PnL data for enrichment
    pnl_cols = ["entity_id", "avg_acquisition_price", "realized_pnl_usd", "unrealized_pnl_usd", "sopr", "pnl_status"]
    df = df.join(pnl_df.set_index("entity_id")[pnl_cols[1:]], how="left")

    return df.reset_index()
