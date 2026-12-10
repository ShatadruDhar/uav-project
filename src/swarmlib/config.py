"""Central scenario, protocol, attack, AI and trust configuration.

All tunable parameters live here so every phase of the project reads a
single source of truth (zero scattered magic numbers).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScenarioConfig:
    # ---- flood disaster zone (Phase 1) -------------------------------
    area_km: float = 2.0                 # 2 km x 2 km disaster zone
    sim_time_s: float = 300.0
    dt: float = 0.5                      # simulation step (s)
    window_s: float = 2.0                # telemetry/decision window (s)
    seed: int = 7

    # node populations
    n_scouts: int = 48                   # low-altitude reconnaissance UAVs
    n_relays: int = 8                    # high-altitude HAP relay UAVs
    n_victim_beacons: int = 40           # static ground SOS beacons
    n_iot_sensors: int = 20              # surviving water-level sensors

    # ---- radio / link model ------------------------------------------
    tx_power_dbm: float = 20.0
    rssi_threshold_dbm: float = -82.0   # minimum decodable signal
    noise_floor_dbm: float = -95.0
    path_loss_exp: float = 2.5
    ref_distance_m: float = 10.0
    scout_range_m: float = 450.0        # low-altitude mesh radio cap
    relay_range_m: float = 1000.0       # high-altitude LOS relay cap
    max_pkt_per_step: int = 10          # per-node forwarding capacity

    # ---- mobility -----------------------------------------------------
    scout_speed_ms: tuple = (12.0, 20.0)
    relay_altitude_m: float = 120.0     # relays hover high -> longer range
    scout_altitude_m: float = 50.0
    waypoint_pause_s: float = 3.0
    pheromone_fraction: float = 0.5      # share of scouts using pheromone search
    pheromone_grid: int = 20             # 20x20 exploration grid
    pheromone_evap: float = 0.95

    # ---- traffic profiles (Phase 1): per source kind --------------------
    # (priority, pkt/s per source, size bytes)
    traffic_victim: tuple = (("HIGH", 0.12, 256), ("LOW", 0.08, 128))   # SOS + status
    traffic_iot: tuple = (("MED", 0.10, 512), ("LOW", 0.05, 128))       # water telemetry
    traffic_scout: tuple = (("MED", 0.15, 1024), ("LOW", 0.10, 128))     # video + battery

    # ---- SWANET multi-metric routing (Phase 2) ------------------------
    w_energy: float = 0.4                # w1 / residual energy
    w_let: float = 0.3                   # w2 / link expiration time
    w_queue: float = 0.3                  # w3 * queue delay
    link_min_let_s: float = 10.0        # LET lower clamp for cost
    trust_floor: float = 0.05            # cost penalty floor for bad trust
    route_ttl_s: float = 20.0

    # ---- energy -------------------------------------------------------
    battery_j: float = 3000.0
    base_drain_w: float = 8.0            # hovering/flight electronics
    tx_drain_j_per_pkt: float = 0.02
    ai_drain_w: float = 0.35             # onboard edge-AI inference power


@dataclass(frozen=True)
class AttackConfig:
    """Phase 3: rogue-UAV injection parameters."""
    enabled: bool = False
    fraction: float = 0.0                # 0 / 0.10 / 0.20 / 0.25 / 0.30
    start_s: float = 50.0                 # attacks activate mid-mission
    types: tuple = ("blackhole", "grayhole", "sybil", "spoof")
    grayhole_drop_prob: float = 0.5
    sybil_fake_ids: int = 3
    spoof_jump_m: float = 150.0          # claimed-position jump magnitude
    spoof_jump_period_s: float = 5.0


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
    """Phase 5: closed-loop trust scoring and quarantine."""
    enabled: bool = False
    t_init: float = 1.0
    alpha: float = 0.92                  # T(t) = a*T(t-1) - b*P_mal
    beta: float = 0.45
    t_thresh: float = 0.4                # quarantine threshold
    direct_evidence_beta: float = 0.02   # per observed malicious packet ratio
    alert_sharing: bool = True           # signed alert propagation
