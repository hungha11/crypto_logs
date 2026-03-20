import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add current directory to sys.path to import src
sys.path.append(os.getcwd())

from src.config import (
    REGIME_TABLE_PARQUET, 
    EXPORTS_DIR
)

def main():
    showcase_dir = EXPORTS_DIR / "final_showcase"
    charts_dir = EXPORTS_DIR / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    print("--- 1. Regime Timeline ---")
    regime_df = pd.read_parquet(REGIME_TABLE_PARQUET)
    regime_flags = ["is_bull", "is_high_vol", "is_high_activity", "is_high_fee", "is_concentrated"]
    
    fig, axes = plt.subplots(6, 1, figsize=(16, 8), sharex=True, 
                              gridspec_kw={"height_ratios": [2, 1, 1, 1, 1, 1]})

    # Top panel: price
    axes[0].plot(regime_df["block_height"], regime_df["mean_btc_price"], color="black", linewidth=0.8)
    axes[0].set_ylabel("BTC Price")
    axes[0].set_title("Market State Timeline: 5 Regime Dimensions")

    # Bottom 5 panels: regime strips
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]
    labels = ["Bull", "High Vol", "High Activity", "High Fee", "Concentrated"]

    for i, (flag, color, label) in enumerate(zip(regime_flags, colors, labels)):
        ax = axes[i + 1]
        active_blocks = regime_df[regime_df[flag] == 1]["block_height"]
        ax.bar(active_blocks, height=1, width=1, color=color, alpha=0.7)
        ax.set_ylabel(label, fontsize=8, rotation=0, labelpad=60, ha="right")
        ax.set_ylim(0, 1)
        ax.set_yticks([])

    axes[-1].set_xlabel("Block Height")
    plt.tight_layout()
    plt.savefig(charts_dir / "regime_timeline.png", dpi=150)
    plt.close()
    print(f"Saved {charts_dir / 'regime_timeline.png'}")

    print("\n--- 2. Bridge Heatmap ---")
    bridge_path = showcase_dir / "micro_macro_bridge_matrix.csv"
    if not bridge_path.exists():
        print(f"Error: {bridge_path} not found.")
    else:
        bridge = pd.read_csv(bridge_path, index_col=0)
        display_cols = {
            "is_bull_response_intensity": "Bull",
            "is_high_vol_response_intensity": "High Vol",
            "is_high_activity_response_intensity": "High Activity",
            "is_high_fee_response_intensity": "High Fee",
            "is_concentrated_response_intensity": "Concentrated",
        }
        bridge_display = bridge.rename(columns=display_cols)

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(
            bridge_display,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            center=0,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title("Micro-Macro Bridge: How Actor Types Respond to Market Regimes")
        ax.set_ylabel("Entity Segment")
        ax.set_xlabel("Market Regime")
        plt.tight_layout()
        plt.savefig(charts_dir / "bridge_heatmap.png", dpi=150)
        plt.close()
        print(f"Saved {charts_dir / 'bridge_heatmap.png'}")

    print("\n--- 3. Segment Distribution ---")
    segments_path = showcase_dir / "entity_segments.parquet"
    if not segments_path.exists():
        print(f"Error: {segments_path} not found.")
    else:
        taxonomy_df = pd.read_parquet(segments_path)
        seg_counts = taxonomy_df["segment"].value_counts()

        fig, ax = plt.subplots(figsize=(10, 5))
        colors_map = {
            "Dust / Inactive": "#bdc3c7",
            "One-Time Receiver": "#95a5a6",
            "One-Time Spender": "#7f8c8d",
            "Miner / Coinbase": "#f1c40f",
            "Saver / Accumulator": "#2ecc71",
            "Flow-Through / Intermediary": "#3498db",
            "General Multi-Block": "#e74c3c",
        }
        ordered_segments = [s for s in colors_map.keys() if s in seg_counts.index]
        ordered_counts = [seg_counts[s] for s in ordered_segments]
        
        bars = ax.barh(
            ordered_segments, 
            ordered_counts,
            color=[colors_map.get(s, "#999") for s in ordered_segments]
        )
        ax.set_xlabel("Entity Count")
        ax.set_title("Behavioral Taxonomy: Entity Segments")

        # Add count labels
        for bar, count in zip(bars, ordered_counts):
            ax.text(bar.get_width() + 1000, bar.get_y() + bar.get_height()/2,
                    f"{count:,}", va="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(charts_dir / "segment_distribution.png", dpi=150)
        plt.close()
        print(f"Saved {charts_dir / 'segment_distribution.png'}")

if __name__ == "__main__":
    main()
