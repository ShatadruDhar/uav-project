"""Phase 3: malicious behavior implementations injected into rogue UAVs."""
from __future__ import annotations

import numpy as np

from .config import AttackConfig
from .node import Node
from .packets import Packet


class AttackEngine:
    def __init__(self, cfg: AttackConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng

    def choose_attackers(self, nodes: list[Node]) -> list[Node]:
        """Mark a fraction of scouts as rogues, cycling the attack types."""
        if not self.cfg.enabled or self.cfg.fraction <= 0:
            return []
        scouts = [n for n in nodes if n.kind == "scout"]
        k = int(round(self.cfg.fraction * len(scouts)))
        chosen = self.rng.choice(len(scouts), size=k, replace=False)
        for rank, i in enumerate(chosen):
            node = scouts[int(i)]
            node.attack = self.cfg.types[rank % len(self.cfg.types)]
        return [scouts[int(i)] for i in chosen]

    def on_forward(self, node: Node, pkt: Packet, now: float) -> bool:
        """Decide whether a rogue node forwards or drops.  Returns True if
        the packet survives this hop (from the network's point of view)."""
        if now < self.cfg.start_s or node.attack == "normal":
            return True
        if node.attack == "blackhole":
            node.dropped += 1
            node.total_dropped += 1
            return False
        if node.attack == "grayhole":
            if self.rng.random() < self.cfg.grayhole_drop_prob:
                node.dropped += 1
                node.total_dropped += 1
                return False
            return True
        return True   # sybil/spoof corrupt topology, they still forward
