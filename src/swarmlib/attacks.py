"""Phase 3: malicious behaviour implementations injected into rogue UAVs.

Attack roster (todo: full threat model):
  blackhole  — drops 100% of transiting rescue packets
  grayhole   — drops a random fraction (default 50%)
  sybil      — phantom-identity HELLO storm, corrupts neighbour tables
  spoof      — GPS/trajectory falsification, geographic misdirection
  drainer    — battery-drain via control storms + spoofed survivor lures
               that cause scouts to detour to empty locations
  hijacker   — MITM: tampers telemetry payload so delivered packets carry
               false victim coordinates / fabricated sensor readings
"""
from __future__ import annotations

import numpy as np

from .config import AttackConfig
from .node import Node
from .packets import Packet


class AttackEngine:
    def __init__(self, cfg: AttackConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng

    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    def on_forward(self, node: Node, pkt: Packet, now: float) -> bool:
        """Packet forwarding decision for rogue receivers.

        Returns True if the packet survives this hop.
        Side-effects: accounting on the node, payload corruption.
        """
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

        if node.attack == "hijacker":
            # MITM: forward the packet but tamper the payload
            if self.rng.random() < self.cfg.hijack_corrupt_prob:
                pkt.corrupted = True
                pkt.corrupt_by = node.id
                node.total_integrity += 1
            return True

        # drainer, sybil, spoof — forward (damage is at the
        # network/energy layer, not the packet-drop layer)
        return True

    # ------------------------------------------------------------------
    def apply_drainer(self, node: Node, all_nodes: dict, now: float,
                      dt: float):
        """Battery-drain attack: broadcast control storms + lure scouts.

        Activated every sim step once attacks are live.
        """
        if now < self.cfg.start_s or node.attack != "drainer":
            return
        cfg = self.cfg
        # 1. Control storm — inflated RREQ flood drains neighbours
        for nb_id, nb_entry in list(node.neighbors.items()):
            nb = all_nodes.get(nb_id)
            if nb is None or nb.kind not in ("scout", "relay"):
                continue
            nb.energy = max(0.0, nb.energy - node.cfg.drainer_drain_w * dt)
        # 2. Lure — the drainer's spoofed SOS beacon was already planted
        #    via its signal_profile; the scan energy cost is charged when
        #    a scout scans it (handled in _scan_signals in world.py)
        node.hello_dup += 2   # extra RREQ/HELLO churn per step
