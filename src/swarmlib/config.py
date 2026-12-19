"""Central scenario, protocol, attack, AI and trust configuration.

All tunable parameters live here so every phase of the project reads a
single source of truth (zero scattered magic numbers).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScenarioConfig:
    # ---- flood disaster zone (Phase 1) -------------------------------
    zone_radius_km: float = 2.0            # 2 km RADIUS disaster zone
    sim_time_s: float = 300.0
    dt: float = 0.5                      # simulation step (s)
    window_s: float = 2.0                # telemetry/decision window (s)
    seed: int = 7
    campaign_sim_time_s: float = 120.0   # shorter sim for multi-flight runs

    @property
    def area_km(self) -> float:
        """Width of the bounding box used by mobility models / grids."""
        return 2.0 * self.zone_radius_km

    # node populations
    n_scouts: int = 56                   # low-altitude reconnaissance UAVs
    n_relays: int = 8                    # high-altitude HAP relay UAVs
    n_victim_beacons: int = 40           # survivor communication devices
    n_iot_sensors: int = 20              # surviving water-level sensors
    n_noise_gadgets: int = 25            # one-way RF noise (smart TVs etc.)
    fake_beacon_count: int = 15          # standalone fake ground beacons

    # ---- radio / link model ------------------------------------------
    tx_power_dbm: float = 20.0
    rssi_threshold_dbm: float = -82.0   # minimum decodable signal
    noise_floor_dbm: float = -95.0
    path_loss_exp: float = 2.5
    ref_distance_m: float = 10.0
    scout_range_m: float = 500.0        # low-altitude mesh radio cap
    relay_range_m: float = 1400.0       # high-altitude LOS relay cap (covers 2km radius)
    max_pkt_per_step: int = 10          # per-node forwarding capacity

    # ---- mobility -----------------------------------------------------
    scout_speed_ms: tuple = (12.0, 20.0)
    relay_altitude_m: float = 120.0     # relays hover high -> longer range
    scout_altitude_m: float = 50.0
    waypoint_pause_s: float = 3.0
    pheromone_fraction: float = 0.5      # share of scouts using pheromone search
    pheromone_grid: int = 20             # 20x20 exploration grid
    pheromone_evap: float = 0.95

    # ---- traffic profiles (Phase 1): per source kind ------------------
    traffic_victim: tuple = (("HIGH", 0.12, 256), ("LOW", 0.08, 128))   # SOS + status
    traffic_iot: tuple = (("MED", 0.10, 512), ("LOW", 0.05, 128))       # water telemetry
    traffic_scout: tuple = (("MED", 0.15, 1024), ("LOW", 0.10, 128))     # video + battery

    # ---- SWANET multi-metric routing (Phase 2) ------------------------
    w_energy: float = 0.4                # w1 / residual energy
    w_let: float = 0.3                   # w2 / link expiration time
    w_queue: float = 0.3                  # w3 * queue delay
    hop_tiebreak: float = 0.02            # AODV coupling: mild hop preference
    link_min_let_s: float = 10.0        # LET lower clamp for cost
    trust_floor: float = 0.05            # cost penalty floor for bad trust
    route_ttl_s: float = 20.0

    # ---- signal sensing & classification -------
    sensing_range_m: float = 350.0
    scan_energy_j: float = 0.03
    repeat_scan_cost_j: float = 0.01
    recheck_scan_cost_j: float = 0.02    # cost per recheck scan
    lure_drain_w: float = 1.5
    drainer_radius_m: float = 400.0
    drainer_drain_w: float = 1.5
    hijack_corrupt_prob: float = 0.5
    # HMAC key placeholder — in production use per-pair certificates
    hmac_psk: bytes = b"swanet-flood-rescue-psk-2024"

    # ---- energy -------------------------------------------------------
    battery_j: float = 3000.0
    base_drain_w: float = 8.0            # hovering/flight electronics
    tx_drain_j_per_pkt: float = 0.02
    ai_drain_w: float = 0.35             # onboard edge-AI inference power

    # ---- multi-flight campaign (todo: inter-flight caching) -----------
    n_flights: int = 4                     # sequential sorties sharing caches


@dataclass(frozen=True)
class AttackConfig:
    """Phase 3: rogue-UAV injection parameters.

    Attack types cover the todo's threat model:
      blackhole / grayhole — packet dropping (hijack rescue traffic)
      sybil                — identity forgery
      spoof                — GPS / trajectory manipulation
      drainer              — battery-drain (control storms + lure detours)
      hijacker             — MITM telemetry tampering (false coordinates)
    """
    enabled: bool = False
    fraction: float = 0.0                # 0 / 0.10 / 0.20 / 0.25 / 0.30
    start_s: float = 50.0                 # attacks activate mid-mission
    types: tuple = ("blackhole", "grayhole", "sybil", "spoof",
                    "drainer", "hijacker")
    grayhole_drop_prob: float = 0.5
    sybil_fake_ids: int = 3
    spoof_jump_m: float = 150.0
    spoof_jump_period_s: float = 5.0
    hijack_corrupt_prob: float = 0.5     # MITM telemetry tamper probability
    fake_beacon_count: int = 0           # standalone fake ground beacons (todo §1)


@dataclass(frozen=True)
class AIConfig:
    """Phase 4: edge-AI detector."""
    model: str = "random_forest"         # or "isolation_forest"
    rf_trees: int = 80
    rf_depth: int = 8                    # shallow -> Jetson/Pi friendly
    contamination: float = 0.25           # for Isolation Forest
    smote: bool = True
    latency_target_ms: float = 5.0


@dataclass(frozen=True)
class TrustConfig:
    """Phase 5: closed-loop trust scoring, quarantine, HMAC alerts."""
    # ---- trust config -----------------------------------------------
    enabled: bool = False
    t_init: float = 1.0
    alpha: float = 0.92
    beta: float = 0.45
    t_thresh: float = 0.4
    t_perm_quaran: bool = True           # once quarantined, stays quarantined for the flight
    direct_evidence_beta: float = 0.02
    alert_sharing: bool = True
    signal_evidence_beta: float = 0.35
    # PSK pulled from ScenarioConfig at runtime; kept here as default fallback
    hmac_psk: bytes = b"swanet-flood-rescue-psk-2024"
