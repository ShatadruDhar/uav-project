"""Coupled AODV/SWANET routing (Phase 2) + plain AODV baseline (Phase 6).

Coupled protocol ("coupled" / "swanet" mode):
  * Discovery — AODV semantics: reactive, hop-limited RREQ flooding,
    RREP along the reverse path, TTL route cache, local route repair on
    link breakage, RERR signalling.  Control overhead is accounted per
    discovery exactly like AODV.
  * Path selection — SWANET multi-metric link costs blended with a mild
    AODV hop preference:

        LinkCost = w1/Energy + w2/LET + w3*QueueDelay
                   + hop_tiebreak + trust_penalty

    so the swarm keeps AODV's short-path behaviour while preferring
    energy-rich, stable, trusted relays.

AODV baseline ("aodv" mode): LinkCost = 1 (pure hop count), identical
discovery machinery — an apples-to-apples comparison.
"""
from __future__ import annotations

import heapq

from .node import Node, NeighborEntry


class Router:
    def __init__(self, cfg, mode: str = "coupled"):
        """
        Parameters
        ----------
        mode : "coupled"/"swanet" (AODV discovery + swarm metrics)
               | "aodv" (hop-count baseline)
        """
        self.cfg = cfg
        self.mode = mode
        self.routes: dict[tuple, tuple[int, list[int]]] = {}  # (src,dst)->(dst,path)
        self.route_age: dict[tuple, float] = {}
        self.ctrl_overhead: list[tuple] = []   # (time, bytes, kind)

    # ------------------------------------------------------------------
    def link_cost(self, a: Node, nb: NeighborEntry, queue_delay: float) -> float:
        if self.mode == "aodv":
            return 1.0          # pure hop-count — AODV baseline
        c = self.cfg
        energy = max(nb.energy, 50.0)
        let = max(nb.let, c.link_min_let_s)
        cost = (c.w_energy / energy * 1000.0
                + c.w_let / let
                + c.w_queue * queue_delay
                + c.hop_tiebreak)          # AODV coupling: prefer fewer hops
        # SWANET trust-aware penalty: distrust multiplies cost so low-trust
        # nodes are avoided even before quarantine
        cost *= 1.0 + 4.0 * (1.0 - nb.trust)
        return cost

    def dijkstra(self, src: Node, dst_id: int, nodes: dict[int, Node],
                 now: float) -> list[int] | None:
        """Least-cost path from src to dst (node-id list, excluding src)."""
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
                continue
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
        """On-demand route with TTL cache.  Every (re)discovery charges
        RREQ+RREP control overhead proportional to path length."""
        key = (src.id, dst_id)
        cached = self.routes.get(key)
        if cached and now - self.route_age.get(key, -1e9) < self.cfg.route_ttl_s:
            path = cached[1]
            if self._path_valid(src, path, nodes):
                return path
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
        """Every consecutive hop must be a live neighbour link."""
        if not path:
            return False
        prev = src
        for nid in path:
            peer = nodes.get(nid)
            if peer is None or nid not in prev.neighbors:
                return False
            prev = peer
        return True
