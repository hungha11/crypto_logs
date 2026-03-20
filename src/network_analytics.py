import pandas as pd
import numpy as np
import networkx as nx

def build_entity_flow_graph(entity_edges: pd.DataFrame, max_tx_size: int = 100) -> pd.DataFrame:
    """
    For each transaction, connect input entities to output entities.
    Result: one row per (sender_entity, receiver_entity, tx_hash) with value.
    """
    # Pre-filter: skip very large transactions to prevent memory explosion
    tx_sizes = entity_edges.groupby("tx_hash")["entity_id"].count()
    normal_txs = tx_sizes[tx_sizes <= max_tx_size].index
    entity_edges_filtered = entity_edges[entity_edges["tx_hash"].isin(normal_txs)]
    
    inputs = entity_edges_filtered[entity_edges_filtered["edge_role"] == "input"][
        ["tx_hash", "entity_id", "value_sats", "block_height", "btc_price_usd"]
    ].rename(columns={"entity_id": "sender_entity", "value_sats": "input_sats"})
    
    outputs = entity_edges_filtered[entity_edges_filtered["edge_role"] == "output"][
        ["tx_hash", "entity_id", "value_sats"]
    ].rename(columns={"entity_id": "receiver_entity", "value_sats": "output_sats"})
    
    # Cross join within each transaction: each sender connects to each receiver
    flow = inputs.merge(outputs, on="tx_hash")
    
    # Remove self-loops (sender == receiver)
    flow = flow[flow["sender_entity"] != flow["receiver_entity"]]
    
    # Aggregate: total flow between each entity pair
    agg_flow = flow.groupby(["sender_entity", "receiver_entity"]).agg(
        total_flow_sats=("output_sats", "sum"),
        n_transactions=("tx_hash", "nunique"),
        first_block=("block_height", "min"),
        last_block=("block_height", "max"),
    ).reset_index()
    
    agg_flow["total_flow_btc"] = agg_flow["total_flow_sats"] / 1e8
    
    return agg_flow

def compute_network_metrics(flow_graph: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-entity network centrality metrics using NetworkX.
    """
    # Build directed graph
    G = nx.DiGraph()
    for _, row in flow_graph.iterrows():
        G.add_edge(
            row["sender_entity"], 
            row["receiver_entity"], 
            weight=row["total_flow_sats"]
        )
    
    print(f"Graph nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")
    
    # Degree metrics
    in_degree = dict(G.in_degree(weight="weight"))
    out_degree = dict(G.out_degree(weight="weight"))
    
    # PageRank (flow importance)
    try:
        print("Computing PageRank...")
        pagerank = nx.pagerank(G, weight="weight", max_iter=100)
    except Exception as e:
        print(f"PageRank failed: {e}. Using zero.")
        pagerank = {n: 0 for n in G.nodes()}
    
    # Simple community detection via connected components
    print("Computing connected components...")
    G_undirected = G.to_undirected()
    components = list(nx.connected_components(G_undirected))
    component_map = {}
    for i, comp in enumerate(components):
        for node in comp:
            component_map[node] = i
    
    # Build metrics dataframe
    metrics = pd.DataFrame({
        "entity_id": list(G.nodes()),
        "in_flow_sats": [in_degree.get(n, 0) for n in G.nodes()],
        "out_flow_sats": [out_degree.get(n, 0) for n in G.nodes()],
        "in_degree_count": [G.in_degree(n) for n in G.nodes()],
        "out_degree_count": [G.out_degree(n) for n in G.nodes()],
        "pagerank": [pagerank.get(n, 0) for n in G.nodes()],
        "component_id": [component_map.get(n, -1) for n in G.nodes()],
    })
    
    metrics["total_degree"] = metrics["in_degree_count"] + metrics["out_degree_count"]
    metrics["net_flow_sats"] = metrics["in_flow_sats"] - metrics["out_flow_sats"]
    
    # Component size
    comp_sizes = metrics.groupby("component_id")["entity_id"].transform("count")
    metrics["component_size"] = comp_sizes
    
    return metrics
