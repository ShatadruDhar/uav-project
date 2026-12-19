"""Phase 5: per-drone trust tables, HMAC-signed Malicious Node Alerts,
quarantine and swarm-wide propagation.

Architecture
------------
* Each node owns a NodeTrustTable mapping neighbour_id -> score [0,1].
* TrustManager is a swarm-level coordinator that:
    - aggregates AI evidence into the shared T[] array,
    - issues HMAC-SHA256-signed Malicious Node Alerts,
    - decides quarantine from the coordinator score.

Note on centralisation (todo §6)
---------------------------------
Quarantine is currently decided by the coordinator (TrustManager).
In a real deployment this role would be replaced by a majority vote
across each node's own NodeTrustTable — a node is quarantined when
>50% of its direct neighbours independently flag it below t_thresh.
The coordinator approach is used here for simulation tractability;
the report states this limitation explicitly.

HMAC key management (todo §6)
------------------------------
The PSK is passed in from ScenarioConfig.hmac_psk and is noted as a
placeholder for real certificate-bound ECDSA key management.  In
production each UAV pair would have an individual symmetric key
derived from a PKI at mission start.

Permanent quarantine (todo §6)
-------------------------------
TrustConfig.t_perm_quaran controls whether a quarantined node can
recover within the same flight (False = trust can grow back above
t_thresh) or stays quarantined for the duration (True, default).
"""
from __future__ import annotations

import hashlib
import hmac as _hmac
import struct

from .config import TrustConfig

# ---------------------------------------------------------------------------
# 13-criterion trust scoring
# ---------------------------------------------------------------------------
TRUST_CRITERIA = [
    "pfr", "drop_rate", "rreq_rate", "ctrl_overhead", "hello_dup",
    "rssi_mean", "snr_mean", "pos_consistency", "neighbor_count",
    "queue_delay_mean", "nb_energy_slope", "integrity_flags", "lure_flags",
]

TRUST_WEIGHTS = {
    "pfr":              0.18,
    "drop_rate":        0.18,
    "rreq_rate":        0.04,
    "ctrl_overhead":    0.06,
    "hello_dup":        0.10,
    "rssi_mean":        0.02,
    "snr_mean":         0.02,
    "pos_consistency":  0.10,
    "neighbor_count":   0.06,
    "queue_delay_mean": 0.04,
    "nb_energy_slope":  0.06,
    "integrity_flags":  0.07,
    "lure_flags":       0.07,
}


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def criterion_penalty(name: str, row: dict) -> float:
    v = float(row.get(name, 0.0) or 0.0)
    if name == "pfr":               return _clip01(1.0 - v)
    if name == "drop_rate":         return _clip01(v)
    if name == "rreq_rate":         return _clip01(v / 5.0)
    if name == "ctrl_overhead":     return _clip01(v / 12.0)
    if name == "hello_dup":         return _clip01(v / 12.0)
    if name == "rssi_mean":         return _clip01((-70.0 - v) / 25.0) if v < -70 else 0.0
    if name == "snr_mean":          return _clip01((20.0 - v) / 40.0)
    if name == "pos_consistency":   return _clip01(v / 1.5)
    if name == "neighbor_count":    return _clip01((v - 30.0) / 20.0)
    if name == "queue_delay_mean":  return _clip01(v / 1.0)
    if name == "nb_energy_slope":   return _clip01((v - 9.0) / 4.0)
    if name == "integrity_flags":   return _clip01(v / 3.0)
    if name == "lure_flags":        return _clip01(v / 3.0)
    return 0.0


def criteria_report(row: dict) -> dict:
    return {c: round(TRUST_WEIGHTS[c] * criterion_penalty(c, row), 4)
            for c in TRUST_CRITERIA}


def trust_score_from_criteria(row: dict) -> float:
    penalty = sum(TRUST_WEIGHTS[c] * criterion_penalty(c, row)
                  for c in TRUST_CRITERIA)
    return _clip01(1.0 - penalty)


# ---------------------------------------------------------------------------
# HMAC helpers — PSK supplied at runtime from config (todo §6)
# ---------------------------------------------------------------------------

def _sign_alert(reporter_id: int, target_id: int, timestamp: float,
                psk: bytes) -> bytes:
    payload = struct.pack(">IId", reporter_id, target_id, timestamp)
    return _hmac.new(psk, payload, hashlib.sha256).digest()


def _verify_alert(reporter_id: int, target_id: int, timestamp: float,
                  tag: bytes, psk: bytes) -> bool:
    return _hmac.compare_digest(_sign_alert(reporter_id, target_id,
                                            timestamp, psk), tag)


# ---------------------------------------------------------------------------
# Per-drone trust store
# ---------------------------------------------------------------------------

class NodeTrustTable:
    def __init__(self, t_init: float = 1.0):
        self._t: dict[int, float] = {}
        self._t_init = t_init

    def get(self, nid: int) -> float:
        return self._t.get(nid, self._t_init)

    def set(self, nid: int, val: float):
        self._t[nid] = _clip01(val)

    def decay_toward(self, nid: int, target: float, alpha: float):
        self._t[nid] = alpha * self.get(nid) + (1 - alpha) * target

    def __repr__(self):
        return f"NodeTrustTable({self._t})"


# ---------------------------------------------------------------------------
# Coordinator trust manager
# ---------------------------------------------------------------------------

class TrustManager:
    def __init__(self, cfg: TrustConfig, n_nodes: int,
                 psk: bytes | None = None):
        self.cfg = cfg
        self.psk = psk or cfg.hmac_psk
        self.T: list[float] = [cfg.t_init] * n_nodes
        self.blacklisted: set[int] = set()
        self.quarantine_time: dict[int, float] = {}
        self.alerts_sent = 0
        self._alert_log: list[tuple] = []

    # ------------------------------------------------------------------
    def _ensure_capacity(self, node_id: int):
        while len(self.T) <= node_id:
            self.T.append(self.cfg.t_init)

    # ------------------------------------------------------------------
    def update(self, node_id: int, p_mal: float, direct_evidence: float,
               now: float, criteria_score: float | None = None) -> float:
        """Confidence-gated EWMA trust.

        If P_mal > 0.5 (confident detection): decrement.
        Otherwise: recover toward the 13-criterion ceiling.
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

        if node_id not in self.blacklisted and self.T[node_id] < c.t_thresh:
            self.blacklisted.add(node_id)
            self.quarantine_time[node_id] = now
            self.alerts_sent += 1
        elif (node_id in self.blacklisted
              and not c.t_perm_quaran          # allow recovery if not permanent
              and self.T[node_id] >= c.t_thresh):
            self.blacklisted.discard(node_id)
        return self.T[node_id]

    # ------------------------------------------------------------------
    def issue_alert(self, reporter_id: int, target_id: int,
                    now: float, peers: "list[Node]"):
        """Sign and broadcast a Malicious Node Alert.

        reporter_id must be a *different* node from target_id — a healthy
        neighbour that witnessed the malicious behaviour (todo §6 fix).
        """
        if not self.cfg.alert_sharing:
            return
        tag = _sign_alert(reporter_id, target_id, now, self.psk)
        self._alert_log.append((reporter_id, target_id, now, tag))
        for peer in peers:
            if peer.id in (reporter_id, target_id):
                continue
            if _verify_alert(reporter_id, target_id, now, tag, self.psk):
                peer.trust_table.set(target_id,
                                     min(peer.trust_table.get(target_id), 0.1))
        self._ensure_capacity(target_id)
        self.T[target_id] = min(self.T[target_id], 0.1)

    def trust_of(self, node_id: int) -> float:
        self._ensure_capacity(node_id)
        return self.T[node_id]

    def is_quarantined(self, node_id: int) -> bool:
        return node_id in self.blacklisted

    @property
    def n_alerts_verified(self) -> int:
        return sum(
            1 for rep, tgt, ts, tag in self._alert_log
            if _verify_alert(rep, tgt, ts, tag, self.psk)
        )
