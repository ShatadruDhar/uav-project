"""Wireless channel model: path loss, RSSI, SNR, link existence.

Physical/link layer of the SWANET stack.  A link exists between two nodes
when the received power stays above the decodability threshold.
"""
from __future__ import annotations

import math
from .config import ScenarioConfig


class Channel:
    def __init__(self, cfg: ScenarioConfig):
        self.cfg = cfg

    def path_loss_db(self, dist_m: float) -> float:
        c = self.cfg
        d = max(dist_m, c.ref_distance_m)
        return 20.0 * math.log10(c.ref_distance_m) + 10 * c.path_loss_exp * math.log10(d / c.ref_distance_m)

    def rssi_dbm(self, dist_m: float) -> float:
        return self.cfg.tx_power_dbm - self.path_loss_db(dist_m)

    def snr_db(self, dist_m: float) -> float:
        return self.rssi_dbm(dist_m) - self.cfg.noise_floor_dbm

    def node_range_m(self, kind: str) -> float:
        """Per-tier radio cap: high-altitude relays see much further."""
        return (self.cfg.relay_range_m if kind in ("relay",)
                else self.cfg.scout_range_m)

    def link_ok(self, dist_m: float) -> bool:
        return self.rssi_dbm(dist_m) >= self.cfg.rssi_threshold_dbm
