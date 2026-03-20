import pandas as pd
import numpy as np
from src.config import (
    ENTITY_EDGES_PARQUET, 
    ENTITY_SEGMENTS_PARQUET,
    ENTITY_FLOW_GRAPH_PARQUET, 
    ENTITY_NETWORK_METRICS_PARQUET
)
from src.network_analytics import build_entity_flow_graph, compute_network_metrics

def main():
    print("Loading entity edges...")
    entity_edges = pd.read_parquet(ENTITY_EDGES_PARQUET)
    
    print("Building entity flow graph...")
    flow_graph = build_entity_flow_graph(entity_edges, max_tx_size=100)
    
    print(f"Saving flow graph to {ENTITY_FLOW_GRAPH_PARQUET}...")
    flow_graph.to_parquet(ENTITY_FLOW_GRAPH_PARQUET)
    
    print("Computing network metrics...")
    network_metrics = compute_network_metrics(flow_graph)
    
    print(f"Saving network metrics to {ENTITY_NETWORK_METRICS_PARQUET}...")
    network_metrics.to_parquet(ENTITY_NETWORK_METRICS_PARQUET)
    
    # Validation
    print("\n--- Validation ---")
    print(f"Flow graph edges: {len(flow_graph)}")
    print(f"Unique senders: {flow_graph['sender_entity'].nunique()}")
    print(f"Unique receivers: {flow_graph['receiver_entity'].nunique()}")

    # V2. No self-loops
    assert (flow_graph["sender_entity"] != flow_graph["receiver_entity"]).all()

    # V4. PageRank sums to ~1
    print(f"PageRank sum: {network_metrics['pagerank'].sum():.4f}")

    # V5. Degree distribution
    print("\nDegree Stats:")
    print(network_metrics[["in_degree_count", "out_degree_count", "total_degree"]].describe())

    # V6. Top 10 by PageRank
    entity_df = pd.read_parquet(ENTITY_SEGMENTS_PARQUET)
    top_pr = network_metrics.nlargest(10, "pagerank")
    top_pr_full = top_pr.merge(entity_df[["entity_id", "segment"]], on="entity_id", how="left")
    
    print("\nTop 10 Entities by PageRank:")
    print(top_pr_full[["entity_id", "pagerank", "segment", "total_degree"]])

    # V7. Component distribution
    print(f"\nConnected Components: {network_metrics['component_id'].nunique()}")
    print(f"Largest Component Size: {network_metrics['component_size'].max()}")
    print(f"Isolated Nodes (size=1): {(network_metrics['component_size'] == 1).sum()}")

if __name__ == "__main__":
    main()
