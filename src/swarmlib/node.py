"""Network nodes: aerial UAVs, HAP relays, and static ground nodes."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .config import ScenarioConfig, AttackConfig
from .trust import NodeTrustTable


def dist2d(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


@dataclass
class NeighborEntry:
    """Live neighbor-table row (what the node believes about a peer)."""
    node_id: int
    true_dist: float
    claimed_pos: np.ndarray
    rssi: float
    snr: float
    let: float          # link expiration time estimate (s)
    energy: float
    trust: float = 1.0


class Node:
    def __init__(self, nid: int, cfg: ScenarioConfig, rng, kind: str, pos: np.ndarray,
                 mobility, attack: str = "normal", atk: AttackConfig | None = None):
        self.id = nid
        self.cfg = cfg
        self.atk = atk
        self.rng = rng
        self.kind = kind                  # 'scout' | 'relay' | 'victim' | 'iot'
        self.pos = pos.astype(float)
        self.vel = np.zeros(2)
        self.mobility = mobility
        self.attack = attack             # normal | blackhole | grayhole | sybil | spoof
        self.energy = cfg.battery_j
        self.queue: list = []            # pending outbound packets
        self.pending: list = []          # DTN store-carry buffer (no route yet)
        self.neighbors: dict[int, NeighborEntry] = {}
        self.trust_table = NodeTrustTable(1.0)
        self.kind = kind   # scout | relay | victim | iot | gadget | fakebeacon
        self.device_class = None          # survivor | gadget | lure
        self.signal_profile: dict | None = None
        self.is_ground = kind in ("victim", "iot", "gadget", "fakebeacon")
        # ground-signal trust score (todo §5): suspicion of this device
        self.signal_suspicion: float = 0.0   # 0=clean, 1=fully suspicious
        # scan consensus tracking (todo §3)
        self.scan_votes: dict[str, int] = {}  # scout_id -> last_vote
        # geo history for time-consistency check
        self.geo_history: list[float] = []    # series of geo_repeat readings
        # spoofing state
        self.claimed_pos = self.pos.copy()
        self._spoof_timer = 0.0
        # sybil phantom identities handled by world
        # per-window accounting (reset each telemetry window)
        self.rx_fwd_in = 0               # packets received that we should forward
        self.fwd_out = 0                 # packets actually forwarded
        self.dropped = 0                 # malicious drops
        self.rreqs_originated = 0
        self.ctrl_pkts = 0
        self.rssi_seen: list[float] = []
        self.snr_seen: list[float] = []
        self.queue_delays: list[float] = []
        self.tx_count = 0
        # duplicate-identity HELLOs (Sybil): distinct from route-repair
        # control churn so the two cannot collide
        self.hello_dup = 0
        # cumulative run totals (immune to window straddling)
        self.total_rx = 0
        self.total_fwd = 0
        self.total_dropped = 0
        # extended evidence channels (drainer / hijacker / lure detection)
        self.total_integrity = 0          # MITM-corrupted packets traced back here
        self.total_lure = 0               # spoofed survivor lures traced back here
        self.nb_energy_slope = 0.0        # neighbour battery drain rate (J/s)

    # ------------------------------------------------------------------
    def step_kinematics(self, dt: float):
        if not self.is_ground and self.mobility is not None:
            self.pos, self.vel = self.mobility.step(self.pos, self.vel, dt)
            if self.attack == "spoof":
                self._spoof_timer -= dt
                if self._spoof_timer <= 0:
                    jump = self.rng.uniform(-1, 1, 2)
                    jump = jump / max(np.linalg.norm(jump), 1e-9) * (self.atk.spoof_jump_m if self.atk else 150.0)
                    self.claimed_pos = self.pos + jump
                    self._spoof_timer = (self.atk.spoof_jump_period_s if self.atk else 5.0)
                # claimed position drifts with the fake identity
            else:
                self.claimed_pos = self.pos.copy()

    # ------------------------------------------------------------------
    def drain_energy(self, dt: float, ai_on: bool):
        power = self.cfg.base_drain_w
        if ai_on and not self.is_ground:
            power += self.cfg.ai_drain_w
        self.energy = max(0.0, self.energy - power * dt)

    # ------------------------------------------------------------------
    def reset_window(self):
        self.rx_fwd_in = self.fwd_out = self.dropped = 0
        self.rreqs_originated = self.ctrl_pkts = self.tx_count = 0
        self.hello_dup = 0
        self.rssi_seen.clear()
        self.snr_seen.clear()
        self.queue_delays.clear()
