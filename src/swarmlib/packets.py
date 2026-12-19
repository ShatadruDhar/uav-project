"""Packet definitions and traffic generation (Phase 1 traffic profiles)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

PRIORITY_ORDER = {"HIGH": 0, "MED": 1, "LOW": 2}


@dataclass
class Packet:
    pid: int
    priority: str           # HIGH | MED | LOW
    src: int
    dst: int
    size: int
    created: float
    route: list = field(default_factory=list)   # remaining hops
    hops: int = 0
    enqueued_at: float = 0.0
    src_kind: str = ""      # 'victim' | 'iot' | 'scout' for per-flow stats
    originated: bool = True # False once relayed by an intermediate node
    expires: float = 1e9    # TTL for DTN store-carry buffering
    corrupted: bool = False # telemetry payload tampered in transit (MITM)
    corrupt_by: int = -1     # hop that introduced the corruption (traceback)


class TrafficGenerator:
    """Generates the documented priority streams per source kind."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self._pid = itertools.count()

    def generate(self, now: float, sources: list, dst: int) -> list[Packet]:
        c = self.cfg
        out = []
        for node in sources:
            if node.kind == "victim":
                profile = c.traffic_victim
            elif node.kind == "iot":
                profile = c.traffic_iot
            else:
                profile = c.traffic_scout
            for prio, rate, size in profile:
                if self.rng.random() < rate * c.dt:
                    p = Packet(next(self._pid), prio, node.id, dst,
                               size, now, src_kind=node.kind)
                    p.enqueued_at = now
                    out.append(p)
        # SOS packets jump the queue
        out.sort(key=lambda p: PRIORITY_ORDER[p.priority])
        return out
