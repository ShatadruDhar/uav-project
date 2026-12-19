"""Phase 5: per-drone trust tables, HMAC-signed Malicious Node Alerts,
quarantine and swarm-wide propagation.

Architecture change from the original single global array:
    - Each node owns a dict[neighbour_id -> float] trust table.
    - TrustManager is a coordinator: it aggregates evidence, calls each
      node's table, and broadcasts signed alerts.
    - Alert signing: hmac-sha256 over (reporter_id | target_id | timestamp)
      with a shared symmetric key (pre-shared key — simulates the PKI
      stage that would use certificate-bound ECDSA in production).

Trust update rule (from spec):
    T_i(t) = alpha * T_i(t-1) - beta * P_malicious
with confidence gating: only P_mal > 0.5 counts as detection evidence so
the ~1 % benign false-positive rate can never accumulate into a wrongful
quarantine. Without confident evidence trust recovers toward 1.0.
"""
from __future__ import annotations

import hashlib
import hmac
import struct
import time as _time

from .config import TrustConfig

# ---------------------------------------------------------------------------
# 13-criterion trust scoring (todo: "12-13 criteria every 2 seconds")
# ---------------------------------------------------------------------------
# Each telemetry window produces one criterion vector per neighbour drone;
# every criterion maps to a normalized penalty in [0, 1] and the weighted
# sum yields a criterion score in [0, 1] (1 = fully trusted).  The AI
# verdict then modulates the EWMA trust T_i per the spec formula.

TRUST_CRITERIA = [
    "pfr", "drop_rate", "rreq_rate", "ctrl_overhead", "hello_dup",
    "rssi_mean", "snr_mean", "pos_consistency", "neighbor_count",
    "queue_delay_mean", "nb_energy_slope", "integrity_flags", "lure_flags",
]

TRUST_WEIGHTS = {
    "pfr":               0.18,
    "drop_rate":         0.18,
    "rreq_rate":         0.04,
    "ctrl_overhead":      0.06,
    "hello_dup":          0.10,
    "rssi_mean":          0.02,
    "snr_mean":           0.02,
    "pos_consistency":    0.10,
    "neighbor_count":     0.06,
    "queue_delay_mean":   0.04,
    "nb_energy_slope":    0.06,
    "integrity_flags":    0.07,
    "lure_flags":         0.07,
}


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def criterion_penalty(name: str, row: dict) -> float:
    """Map one raw telemetry value to a normalized suspicion penalty."""
    v = row.get(name, 0.0) or 0.0
    if name == "pfr":
        return _clip01(1.0 - v)
    if name == "drop_rate":
        return _clip01(v)
    if name == "rreq_rate":
        return _clip01(v / 5.0)
    if name == "ctrl_overhead":
        return _clip01(v / 12.0)
    if name == "hello_dup":
        return _clip01(v / 12.0)
    if name == "rssi_mean":
        return _clip01((-70.0 - v) / 25.0) if v < -70 else 0.0
    if name == "snr_mean":
        return _clip01((20.0 - v) / 40.0)
    if name == "pos_consistency":
        return _clip01(v / 1.5)
    if name == "neighbor_count":
        return _clip01((v - 30.0) / 20.0)
    if name == "queue_delay_mean":
        return _clip01(v / 1.0)
    if name == "nb_energy_slope":
        # baseline neighbour drain ~ base power; excess implies drainer
        return _clip01((v - 9.0) / 4.0)
    if name == "integrity_flags":
        return _clip01(v / 3.0)
    if name == "lure_flags":
        return _clip01(v / 3.0)
    return 0.0


def criteria_report(row: dict) -> dict:
    """Explainable per-criterion contributions for one window."""
    return {c: round(TRUST_WEIGHTS[c] * criterion_penalty(c, row), 4)
            for c in TRUST_CRITERIA}


def trust_score_from_criteria(row: dict) -> float:
    """Weighted 13-criterion trust score in [0, 1]."""
    penalty = sum(TRUST_WEIGHTS[c] * criterion_penalty(c, row)
                  for c in TRUST_CRITERIA)
    return _clip01(1.0 - penalty)

# Shared pre-distributed key (in production, each UAV pair has an
# individual PSK; here one swarm-level key is sufficient)
_PSK = b"swanet-flood-rescue-psk-2024"


def _sign_alert(reporter_id: int, target_id: int, timestamp: float) -> bytes:
    """Return a 32-byte HMAC-SHA256 tag over (reporter|target|ts)."""
    payload = struct.pack(">IId", reporter_id, target_id, timestamp)
    return hmac.new(_PSK, payload, hashlib.sha256).digest()


def _verify_alert(reporter_id: int, target_id: int, timestamp: float,
                  tag: bytes) -> bool:
    expected = _sign_alert(reporter_id, target_id, timestamp)
    return hmac.compare_digest(expected, tag)


class NodeTrustTable:
    """Per-drone trust store: maps neighbour_id -> trust score in [0,1]."""

    def __init__(self, t_init: float):
        self._t: dict[int, float] = {}
        self._t_init = t_init

    def get(self, nid: int) -> float:
        return self._t.get(nid, self._t_init)

    def set(self, nid: int, val: float):
        self._t[nid] = max(0.0, min(1.0, val))

    def decay_toward(self, nid: int, target: float, alpha: float):
        """Move stored trust toward `target` by one EWMA step."""
        current = self.get(nid)
        self._t[nid] = alpha * current + (1.0 - alpha) * target

    def __repr__(self):
        return f"NodeTrustTable({self._t})"


class TrustManager:
    def __init__(self, cfg: TrustConfig, n_nodes: int):
        self.cfg = cfg
        # coordinator-level table (used for routing cost + quarantine
        # decisions); individual NodeTrustTables live on each Node
        self.T: list[float] = [cfg.t_init] * n_nodes
        self.blacklisted: set[int] = set()
        self.quarantine_time: dict[int, float] = {}
        self.alerts_sent = 0
        # alert log: list of (reporter, target, ts, tag)
        self._alert_log: list[tuple] = []

    # ------------------------------------------------------------------
    def _ensure_capacity(self, node_id: int):
        while len(self.T) <= node_id:
            self.T.append(self.cfg.t_init)

    # ------------------------------------------------------------------
    def update(self, node_id: int, p_mal: float, direct_evidence: float,
               now: float, reporter_id: int | None = None,
               criteria_score: float | None = None) -> float:
        """Confidence-gated EWMA trust update.

        Parameters
        ----------
        node_id       : the node being assessed
        p_mal         : AI-inferred probability of malicious behaviour
        direct_evidence : observed drop_rate from telemetry window
        now           : simulation time
        reporter_id   : the scout running its own trust table
        criteria_score: 13-criterion weighted score for this window
                        (used as the recovery ceiling when the AI has no
                        confident verdict, so sustained suspicious
                        criteria still erode trust slowly)
        """
        self._ensure_capacity(node_id)
        c = self.cfg
        if p_mal > 0.5:
            t = c.alpha * self.T[node_id] - c.beta * p_mal
            t -= c.direct_evidence_beta * direct_evidence
        else:
            ceiling = criteria_score if criteria_score is not None else c.t_init
            t = min(ceiling, c.alpha * self.T[node_id] + 0.05)
        self.T[node_id] = max(0.0, t)

        if (node_id not in self.blacklisted
                and self.T[node_id] < c.t_thresh):
            self.blacklisted.add(node_id)
            self.quarantine_time[node_id] = now
            self.alerts_sent += 1
        elif (node_id in self.blacklisted
              and self.T[node_id] >= c.t_thresh):
            self.blacklisted.discard(node_id)   # graceful un-quarantine
        return self.T[node_id]

    # ------------------------------------------------------------------
    def issue_alert(self, reporter_id: int, target_id: int, now: float,
                    peers: "list[Node]"):
        """Sign and broadcast a Malicious Node Alert.

        Each recipient verifies the HMAC before accepting the alert, then
        updates its own NodeTrustTable for the flagged neighbour.
        """
        if not self.cfg.alert_sharing:
            return
        tag = _sign_alert(reporter_id, target_id, now)
        self._alert_log.append((reporter_id, target_id, now, tag))
        # propagate to all currently-alive aerial peers
        for peer in peers:
            if peer.id == reporter_id:
                continue
            if _verify_alert(reporter_id, target_id, now, tag):
                peer.trust_table.set(target_id,
                                     min(peer.trust_table.get(target_id), 0.1))
        # lock the coordinator score so it cannot creep back above threshold
        self._ensure_capacity(target_id)
        self.T[target_id] = min(self.T[target_id], 0.1)

    def trust_of(self, node_id: int) -> float:
        self._ensure_capacity(node_id)
        return self.T[node_id]

    def is_quarantined(self, node_id: int) -> bool:
        return node_id in self.blacklisted

    @property
    def n_alerts_verified(self) -> int:
        """Number of HMAC-valid alerts in the log."""
        return sum(
            1 for rep, tgt, ts, tag in self._alert_log
            if _verify_alert(rep, tgt, ts, tag)
        )
