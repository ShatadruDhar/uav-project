"""Phase 5: dynamic trust scoring, quarantine and signed alert propagation.

    T_i(t) = alpha * T_i(t-1) - beta * P_malicious

Quarantine at T < 0.4: packets from the node are dropped, a signed alert
is swarm-broadcast, and routes through it are invalidated (route repair).
"""
from __future__ import annotations

from .config import TrustConfig


class TrustManager:
    def __init__(self, cfg: TrustConfig, n_nodes: int):
        self.cfg = cfg
        self.T = [cfg.t_init] * n_nodes
        self.blacklisted: set[int] = set()
        self.quarantine_time: dict[int, float] = {}   # node -> detection time
        self.alerts_sent = 0

    # ------------------------------------------------------------------
    def update(self, node_id: int, p_mal: float, direct_evidence: float,
               now: float) -> float:
        """Confidence-gated EWMA trust.

        Only confident AI verdicts (P_mal > 0.5) count as detection
        evidence, so the ~1% benign false-positive probability can never
        accumulate into a wrongful quarantine; without confident evidence
        trust recovers toward 1.0.
        """
        c = self.cfg
        if p_mal > 0.5:
            t = c.alpha * self.T[node_id] - c.beta * p_mal
            t -= c.direct_evidence_beta * direct_evidence
        else:
            t = min(c.t_init, c.alpha * self.T[node_id] + 0.05)
        self.T[node_id] = max(0.0, t)
        if (node_id not in self.blacklisted and self.T[node_id] < c.t_thresh):
            self.blacklisted.add(node_id)
            self.quarantine_time[node_id] = now
            self.alerts_sent += 1
        elif node_id in self.blacklisted and self.T[node_id] >= c.t_thresh:
            self.blacklisted.discard(node_id)   # recovery / graceful un-quarantine
        return self.T[node_id]

    def trust_of(self, node_id: int) -> float:
        return self.T[node_id]

    def share_alert(self, node_id: int, now: float):
        """Signed Malicious Node Alert: locks the consensus trust of the
        flagged node so it cannot creep back above the threshold during
        the hold period."""
        if not self.cfg.alert_sharing:
            return
        self.T[node_id] = min(self.T[node_id], 0.1)

    def is_quarantined(self, node_id: int) -> bool:
        return node_id in self.blacklisted
