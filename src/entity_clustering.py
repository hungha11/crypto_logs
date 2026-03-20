import pandas as pd
from pathlib import Path


class DSU:
    """
    Disjoint Set Union (DSU) with path compression and union by rank.
    """
    def __init__(self):
        self.parent = {}
        self.rank = {}

    def find(self, i):
        if i not in self.parent:
            self.parent[i] = i
            self.rank[i] = 0
            return i
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if self.rank[root_i] < self.rank[root_j]:
                self.parent[root_i] = root_j
            elif self.rank[root_i] > self.rank[root_j]:
                self.parent[root_j] = root_i
            else:
                self.parent[root_i] = root_j
                self.rank[root_j] += 1


def build_address_to_entity_map(edges_df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify entities using the Common-Input-Ownership (CIP) heuristic.
    Addresses co-spent in the same transaction are grouped into the same entity.
    """
    dsu = DSU()
    
    # 1. Group inputs by transaction
    # edge_role='input'
    inputs = edges_df[edges_df["edge_role"] == "input"]
    tx_inputs = inputs.groupby("tx_hash")["address"].unique()
    
    # 2. Apply CIP: Union all addresses in the same transaction's input
    for addresses in tx_inputs:
        if len(addresses) > 1:
            first = addresses[0]
            for other in addresses[1:]:
                dsu.union(first, other)
                
    # 3. Build the mapping
    all_addresses = edges_df["address"].unique()
    mapping = []
    for addr in all_addresses:
        mapping.append({
            "address": addr,
            "entity_id": dsu.find(addr)
        })
        
    return pd.DataFrame(mapping)
