"""Graph-theory analysis of the swarm topology (todo: node overlap,
graph behaviour, scalability).

Computed per simulation snapshot (aerial nodes only):
  * mean/std degree
  * clustering coefficient (fraction of closed triangles)
  * algebraic connectivity lambda_2 of the graph Laplacian
  * giant-component fraction
  * neighbour-set overlap (mean Jaccard similarity across adjacent
    pairs) — quantifies redundant coverage / "node overlapping"
"""
from __future__ import annotations

import numpy as np


def graph_metrics(nodes: dict[int, "Node"]) -> dict:
    aerial = {n.id: n for n in nodes.values() if n.kind in ("scout", "relay")}
    ids = list(aerial)
    idx = {nid: i for i, nid in enumerate(ids)}
    n = len(ids)
    if n == 0:
        return {}
    A = np.zeros((n, n))
    nbr_sets = {}
    for nid, node in aerial.items():
        nbrs = {j for j in node.neighbors if j in idx}
        nbr_sets[nid] = nbrs
        for j in nbrs:
            A[idx[nid], idx[j]] = 1.0

    deg = A.sum(axis=1)

    # clustering coefficient
    tri = clustering = 0.0
    for i in range(n):
        nbs = np.where(A[i] > 0)[0]
        k = len(nbs)
        if k < 2:
            continue
        links = 0.0
        for a in nbs:
            links += A[a, nbs].sum()
        tri += links / (k * (k - 1))
    clustering = tri / n

    # Laplacian and algebraic connectivity
    L = np.diag(deg) - A
    try:
        eig = np.linalg.eigvalsh(L.astype(float))
        lam2 = float(sorted(eig)[1]) if n > 1 else 0.0
    except np.linalg.LinAlgError:
        lam2 = 0.0

    # giant component (BFS)
    seen = set()
    best = 0
    adj = {i: set(np.where(A[i] > 0)[0]) for i in range(n)}
    for s in range(n):
        if s in seen:
            continue
        stack, comp = [s], {s}
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in comp:
                    comp.add(v)
                    stack.append(v)
        seen |= comp
        best = max(best, len(comp))
    giant_frac = best / n

    # neighbour-set overlap across adjacent pairs (Jaccard)
    ov = []
    for nid, nbrs in nbr_sets.items():
        i = idx[nid]
        for j in nbrs:
            if j not in nbr_sets:
                continue
            other = nbr_sets[j]
            union = nbrs | other
            if union:
                ov.append(len(nbrs & other) / len(union))
    overlap = float(np.mean(ov)) if ov else 0.0

    return {
        "n_nodes": n,
        "mean_degree": float(deg.mean()),
        "degree_std": float(deg.std()),
        "clustering": float(clustering),
        "algebraic_connectivity": lam2,
        "giant_frac": float(giant_frac),
        "neighbor_overlap": overlap,
    }
