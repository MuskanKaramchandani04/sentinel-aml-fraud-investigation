from __future__ import annotations

import networkx as nx
import pandas as pd


def account_network(transactions: pd.DataFrame, account_id: str, hops: int = 1) -> dict:
    graph = nx.DiGraph()
    for row in transactions.itertuples():
        graph.add_edge(row.account_id, row.beneficiary_id, amount=float(row.amount), transaction_id=row.transaction_id)
    if account_id not in graph:
        return {"account_id": account_id, "nodes": [], "edges": [], "signals": []}
    nodes = {account_id}
    frontier = {account_id}
    for _ in range(hops):
        expanded = set()
        for node in frontier:
            expanded.update(graph.successors(node))
            expanded.update(graph.predecessors(node))
        nodes.update(expanded)
        frontier = expanded
    subgraph = graph.subgraph(nodes)
    signals = []
    if graph.out_degree(account_id) >= 8:
        signals.append("fan_out_pattern")
    if graph.in_degree(account_id) >= 8:
        signals.append("fan_in_pattern")
    try:
        if any(len(cycle) >= 3 for cycle in nx.simple_cycles(subgraph, length_bound=5)):
            signals.append("circular_flow")
    except nx.NetworkXNoCycle:
        pass
    return {
        "account_id": account_id,
        "nodes": [{"id": node, "type": "account" if node.startswith("ACC") else "beneficiary"} for node in subgraph.nodes],
        "edges": [{"source": u, "target": v, **data} for u, v, data in subgraph.edges(data=True)],
        "signals": signals,
    }

