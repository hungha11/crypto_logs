# Bitcoin Behavioral Intelligence PoC

This repository contains a professional-grade proof-of-concept for a Bitcoin Behavioral Intelligence system. The objective is to move beyond simple address-level tracking to **Entity-level behavioral profiling** mapped against **Macro-market states**.

---

## 🏗️ Architectural Logic: The 4-Layer Pipeline

The system is designed as a modular DAG (Directed Acyclic Graph) where each layer increases the dimensionality and interpretability of the data.

### Layer 0: The Data Foundation
*   **Logic:** Converts low-level, high-volume Bitcoin block JSON into a "Transaction Registry" and an "Address-Event Edge List".
*   **Enrichment:** It joins 1-minute ticker data (BTC/USD) by timestamp (`ts_minute`). 
*   **Key Innovation:** We compute "Realized Volatility" and "Block Congestion" at the source to provide immediate context to every transaction.

### Layer 1: Macro Market Regimes
*   **Logic:** Instead of looking at price alone, we define the "Market State" (Regime) using 5 binary dimensions.
*   **Method:** We use **80th-percentile activation**. For any block, a regime is `True` if its underlying metric (e.g., Median Fee) is in the top 20% of the historical window.
*   **Dimensions:** `is_bull` (Price), `is_high_vol` (Risk), `is_high_activity` (Network), `is_high_fee` (Congestion), `is_concentrated` (Structure).

### Layer 2: Entity Clustering & Shape Features
*   **Clustering Heuristic:** **Common-Input-Ownership (CIP)**. If multiple addresses co-spend in a single transaction, they are unified into a single "Entity ID" via a Disjoint Set Union (DSU) algorithm.
*   **Feature Engineering (The "Shape" of Behavior):**
    1.  **Flow Balance Ratio:** `(Received - Spent) / (Received + Spent + 1)`. Bounded [-1, 1]. Distinguishes Accumulators from Sellers.
    2.  **Turnover Ratio:** `Spent / (Received + Spent + 1)`. Bounded [0, 1]. Measures velocity/liquidity.
    3.  **Passthrough Score:** Degree to which an entity acts as a transit node (relative to total volume).
    4.  **Activity Intensity:** Transactions per active day.

### Layer 3: The Micro-Macro Bridge
*   **Logic:** This layer identifies the **Response Intensity** of an entity—how much more (or less) likely they are to be active during a specific regime compared to their baseline.
*   **Metric:** A difference-from-baseline activity share.
    *   *Positive:* Entity seeks this regime (e.g., Arbitrageurs seeking high volatility).
    *   *Negative:* Entity avoids this regime (e.g., Casual users avoiding high fees).

### Layer 4: Behavioral Taxonomy
*   **Logic:** Splitting the population into two tiers to prevent "Binary Noise" from single-event entities.
*   **Tier 1 (Deterministic):** Classified by hard limits (e.g., `total_received < 100k sats` -> Dust).
*   **Tier 2 (Unsupervised):** Multi-block entities are clustered using **K-Means (n=3)** on the four shape features.
*   **Result:** A 7-segment taxonomy including *Savers*, *Intermediaries*, *Miners*, and *One-Time Actors*.

---

## ⚠️ Scope & Limitations

- **Sample:** 501 blocks (~2 days, Oct 2019), 428K transactions, 816K unique addresses.
- **Price range:** ~$7,900–$7,980 (a low volatility window).
- **Regime labels** are relative to this specific sample, not absolute historical market states.
- **Conditional analysis** is most robust for entities active in 5+ blocks (Tier 2).
- **Disclaimer:** Results are a **methodology proof**, not production findings. Production use requires 10,000+ blocks across multiple market phases.

---

## 📂 Codebase Structure

```bash
main/
├── scripts/                  # Orchestration (The "Run")
│   ├── rebuild_layer0.py     # Fresh build of foundation
│   ├── build_regime_table.py # Layer 1 builder
│   ├── rebuild_entity_layer.py # Run clustering & features
│   ├── build_conditional_profiles_script.py # Build bridge
│   └── build_taxonomy_and_outputs_script.py # Final classification
│
├── src/                      # Core Logic (The "How")
│   ├── config.py             # Path configuration
│   ├── raw_io.py             # Layer 0: JSON parsing
│   ├── tx_features.py        # Layer 0: Transaction features
│   ├── address_edges.py      # Layer 0: Address-event edges
│   ├── price_utils.py        # Layer 0: Returns & volatility
│   ├── validation.py         # Layer 0: QA checks
│   ├── regime_table.py       # Layer 1: Regime classification
│   ├── entity_clustering.py  # Layer 2: CIP / DSU clustering
│   ├── entity_features.py    # Layer 2: Shape features
│   ├── conditional_bridge.py # Layer 3: Response intensity
│   └── taxonomy.py           # Layer 4: Two-tier segmentation
│
├── notebooks/                # Research & Exploration (01-08)
│   ├── 04_pipeline_qa.ipynb  # End-to-end data integrity checks
│   ├── 08_taxonomy_and_outputs.ipynb # Final showcase development
│
├── price_collector.py        # CLI tool to fetch price data
└── README.md                 # Project documentation
```

---

## 📊 Data Requirements

- `data/raw/`: Bitcoin block JSON files (standard Bitcoin Core/API format).
- `data/market/btc_1m.parquet`: 1-minute BTC/USDT OHLCV (generated by `price_collector.py`).

---

## 🛡️ Validation & Trust Framework

*   **Stability ARI = 1.0:** Confirms clustering is deterministic for this feature set, ensuring reproducibility.
*   **Mann-Whitney p < 0.001:** Reflects large sample sizes (40K+ per segment). In production, effect sizes (Response Intensity magnitude) should be prioritized over p-values.
*   **Consistency:** Validated via `notebooks/04_pipeline_qa.ipynb` checking the "Golden Balance" between edge value and transaction outputs.

---

## 🚀 Running the Pipeline

To reproduce the entire PoC:

1.  `python3 scripts/rebuild_layer0.py`
2.  `python3 scripts/build_regime_table.py`
3.  `python3 scripts/rebuild_entity_layer.py`
4.  `python3 scripts/build_conditional_profiles_script.py`
5.  `python3 scripts/build_taxonomy_and_outputs_script.py`
