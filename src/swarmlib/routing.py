"""SWANET multi-metric on-demand routing (Phase 2).

Hybrid protocol: routes are discovered on demand (RREQ/RREP counted as
control overhead) using Dijkstra over the current neighbor graph with the
documented cost function

    LinkCost = w1/ResidualEnergy + w2/LinkExpirationTime + w3*QueueDelay

plus a trust penalty (Phase 5) that steers traffic away from low-trust
nodes.  Costs are computed from *claimed* positions, which is exactly
what GPS-spoofing nodes abuse.
"""
from __future__ import annotations

import heapq

from .node import Node, NeighborEntry


class RouteRequest:
    """Control packet accounting for RREQ/RREP overhead."""
    __slots__ = ("origin", "dst", "hops")
    def __init__(self, origin, dst, hops=0):
        self.origin, self.dst, self.hops = origin, dst, hops


class Router:
    def __init__(self, cfg):
        self.cfg = cfg
        self.routes: dict[tuple, tuple[int, list[int]]] = {}  # (src,dst) -> (dst, path)
        self.route_age: dict[tuple, float] = {}
        self.ctrl_overhead: list[tuple] = []   # (time, bytes, kind)

    # ------------------------------------------------------------------
    def link_cost(self, a: Node, nb: NeighborEntry, queue_delay: float) -> float:
        c = self.cfg
        energy = max(nb.energy, 50.0)
        let = max(nb.let, c.link_min_let_s)
        cost = (c.w_energy / energy * 1000.0
                + c.w_let / let
                + c.w_queue * queue_delay)
        # SWANET trust-aware penalty: distrust multiplies cost
        cost *= 1.0 + 4.0 * (1.0 - nb.trust)
        return cost

    def dijkstra(self, src: Node, dst_id: int, nodes: dict[int, Node],
                 now: float) -> list[int] | None:
        """Least-cost path over the current neighbor graph.  Returns the
        node-id path from src to dst (exclusive of src)."""
        pq = [(0.0, src.id, [])]
        best: dict[int, float] = {src.id: 0.0}
        while pq:
            cost, nid, path = heapq.heappop(pq)
            if nid == dst_id:
                return path
            if cost > best.get(nid, float("inf")):
                continue
            node = nodes[nid]
            if node.is_ground and nid != src.id and nid != dst_id:
                continue                     # ground nodes are sources, not relays
            for nb in node.neighbors.values():
                if nb.node_id in path or nb.node_id == src.id:
                    continue
                qdelay = len(node.queue) * self.cfg.dt
                c2 = cost + self.link_cost(node, nb, qdelay)
                if c2 < best.get(nb.node_id, float("inf")):
                    best[nb.node_id] = c2
                    heapq.heappush(pq, (c2, nb.node_id, path + [nb.node_id]))
        return None

    # ------------------------------------------------------------------
    def get_route(self, src: Node, dst_id: int, nodes: dict[int, Node],
                  now: float) -> list[int] | None:
        """On-demand discovery with TTL cache and invalidation on link
        breakage.  Every discovery generates RREQ+RREP control overhead
        proportional to the discovered path length."""
        # key: (src, dst)
        key = (src.id, dst_id)
        cached = self.routes.get(key)
        if cached and now - self.route_age.get(key, -1e9) < self.cfg.route_ttl_s:
            path = cached[1]
            if self._path_valid(src, path, nodes):
                return path
        # route error -> new RREQ
        path = self.dijkstra(src, dst_id, nodes, now)
        n_ctrl = 2 * (len(path) if path else 1) * 64
        self.ctrl_overhead.append((now, n_ctrl, "rreq"))
        src.rreqs_originated += 1
        if path:
            self.routes[key] = (dst_id, path)
            self.route_age[key] = now
            for hop in path:
                nodes[hop].ctrl_pkts += 1
        else:
            self.routes.pop(key, None)
        return path

    def _path_valid(self, src: Node, path: list[int], nodes) -> bool:
        """Every consecutive hop must be a currently live neighbor link."""
        if not path:
            return False
        prev = src
        for nid in path:
            peer = nodes.get(nid)
            if peer is None or nid not in prev.neighbors:
                return False
            prev = peer
        return True
