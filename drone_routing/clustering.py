"""K-means decomposition of the inspection points into one trip per cluster."""

import networkx as nx
import numpy as np
from scipy.cluster.vq import kmeans2

KMEANS_SEED = 90


def valid_service_nodes(graph, building, base):
    """Inspection points the drone can reach from the base and fly back from."""
    service_nodes = building.index[~building["is_base"]].tolist()
    reachable_from_base = nx.single_source_dijkstra_path_length(
        graph, base, weight="energy_consumption"
    )
    reachable_to_base = nx.single_source_dijkstra_path_length(
        graph.reverse(), base, weight="energy_consumption"
    )
    return [n for n in service_nodes if n in reachable_from_base and n in reachable_to_base]


def kmeans_clusters(building, nodes, k, seed=KMEANS_SEED):
    """Split the nodes into at most k geographic clusters; empty clusters are dropped."""
    # kmeans2 draws its initial centroids from NumPy's global RNG.
    np.random.seed(seed)
    coords = building.loc[nodes, ["x", "y", "z"]].to_numpy()
    _, labels = kmeans2(coords, k, minit="points", iter=30)

    clusters = [[] for _ in range(k)]
    for node, label in zip(nodes, labels):
        clusters[label].append(node)
    return [c for c in clusters if c]


def cluster_subproblem(graph, base, cluster_nodes):
    """Sets S, N and A of the MILP that covers one cluster.

    N adds to the cluster the transit nodes on the minimum-energy paths
    between the base and each service node, so the subgraph stays
    connected. Returns S, N, A and the nodes dropped as unreachable.
    """
    S = []
    skipped = []
    for node in cluster_nodes:
        if node == base:
            skipped.append(node)
            continue
        try:
            nx.shortest_path(graph, base, node, weight="energy_consumption")
            nx.shortest_path(graph, node, base, weight="energy_consumption")
            S.append(node)
        except nx.NetworkXNoPath:
            skipped.append(node)

    if not S:
        return S, [], [], skipped

    intermediate_nodes = set()
    for node in S:
        intermediate_nodes.update(
            nx.shortest_path(graph, base, node, weight="energy_consumption")
        )
        intermediate_nodes.update(
            nx.shortest_path(graph, node, base, weight="energy_consumption")
        )

    N_set = {base} | set(S) | intermediate_nodes
    N = list(N_set)
    A = [(u, v) for u, v in graph.edges if u in N_set and v in N_set]

    subgraph = nx.DiGraph()
    subgraph.add_edges_from(A)
    unreachable_in_sub = [
        n
        for n in S
        if not nx.has_path(subgraph, base, n) or not nx.has_path(subgraph, n, base)
    ]
    if unreachable_in_sub:
        S = [n for n in S if n not in unreachable_in_sub]
        N_set = {base} | set(S) | intermediate_nodes
        N = list(N_set)
        A = [(u, v) for u, v in graph.edges if u in N_set and v in N_set]

    return S, N, A, skipped
