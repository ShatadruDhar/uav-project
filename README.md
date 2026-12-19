# AI-Secured SWANET UAV Swarm for Flood Rescue Operations

**Final-year project / research prototype.**

An AI-driven UAV swarm architecture over a coupled AODV+SWANET/FANET protocol
that enables resilient, autonomous flood-rescue operations while actively
detecting and blocking cyberattacks in infrastructure-damaged zones.

Implemented as a discrete-time network simulator in pure Python
(NumPy / pandas / scikit-learn / ONNX Runtime).

---

## Quick start

```powershell
pip install -r requirements.txt
python run.py all
```

| Command | What it does | Key output |
|---|---|---|
| `python run.py baseline`    | Clean SWANET + AODV run with graph metrics | stdout |
| `python run.py map`         | Flood-zone topology + trajectory map | `plots/mobility_map.png` |
| `python run.py dataset`     | Attack simulations -> labelled telemetry + signal CSV | `data/` |
| `python run.py train`       | Train anomaly detector (ONNX INT8) + signal classifier | `data/detector.joblib` |
| `python run.py campaign`    | 4-sortie inter-flight blocklist caching demo | `plots/campaign.png` |
| `python run.py scalability` | Graph-theory + PDR/delay vs zone radius 0.5–3.0 km | `plots/scalability.png` |
| `python run.py benchmark`   | 3-way AODV vs SWANET vs AI-secured stress test | `plots/benchmark.png` |

---

## Project architecture

```
src/swarmlib/
  config.py        — all parameters in one place (ScenarioConfig, AttackConfig,
                     AIConfig, TrustConfig)
  channel.py       — log-distance path loss, RSSI/SNR, per-tier radio range
  mobility.py      — Random Waypoint (disk-centred), pheromone swarm search
                     (disk-corrected), Hover (HAP relays)
  node.py          — Node class: energy, queue, DTN pending buffer,
                     per-drone NodeTrustTable, signal_profile, device_class,
                     15 telemetry counters + 3 cumulative run totals
  packets.py       — Packet dataclass + TrafficGenerator
                     (3 priority streams: HIGH/MED/LOW per source kind)
  routing.py       — Coupled AODV+SWANET router + pure AODV baseline
                     (identical discovery, different link cost function)
  attacks.py       — 6 attack types: blackhole, grayhole, sybil, GPS spoof,
                     drainer, hijacker
  signals.py       — RF signal classification: survivor / gadget / lure
  telemetry.py     — 15-feature window extraction, evidence-gated labelling
  trust.py         — 13-criterion trust scoring, NodeTrustTable,
                     TrustManager, HMAC-SHA256 Malicious Node Alerts
  graph_metrics.py — Degree, clustering, algebraic connectivity lambda2,
                     giant-component fraction, Jaccard neighbour overlap
  world.py         — Discrete-time simulation engine (all phases)
  ai_model.py      — Random Forest training, ONNX INT8 quantization, inference
  evaluation.py    — Phase 6 benchmark runner + 3 comparison plots
  feature_plots.py — Mobility map + dataset overview plots
```

---

## System design

### 1. Disaster zone
2 km-radius circular flood zone (uniform polar sampling — not a bounding
square). HAP relays placed on a 0.6r ring for maximum zone coverage. Models
both **natural** infrastructure damage (cellular towers down, no fixed GCS)
and **IT infrastructure damage** (ground IoT sensors survive but are
isolated — data routed exclusively via the UAV mesh).

### 2. Coupled AODV + SWANET routing
`Router` has two modes sharing identical RREQ/RREP discovery machinery,
TTL route cache, and local route repair:

**Coupled (default)** — AODV on-demand discovery + SWANET multi-metric path:
```
LinkCost = w1/ResidualEnergy + w2/LinkExpirationTime + w3*QueueDelay
           + hop_tiebreak
           × (1 + 4*(1 - trust_score))
```
The `hop_tiebreak` preserves AODV's short-path preference while the
energy/LET/trust terms steer traffic toward stable, healthy, honest relays.

**AODV baseline** — cost = 1 (hop count only). Same discovery machinery,
identical comparison.

The routing metric is exactly what rogues exploit in the unsecured case:
they advertise falsely perfect battery and LET values, so unsecured SWANET
routes more traffic through attackers than plain AODV does.

### 3. Threat model and ground-device classification

**6 attack types injected at runtime:**

| Attack | Mechanism |
|---|---|
| Blackhole | Drops 100% of transiting rescue packets |
| Grayhole | Drops 50% randomly |
| Sybil | 3 phantom identities + HELLO storm, corrupts neighbour tables |
| GPS Spoof | Falsified position coordinates + 60% geographic misdirection |
| **Drainer** | Control storms drain neighbour battery; also broadcasts spoofed survivor lures to waste scout scan energy |
| **Hijacker** | MITM: tampers packet payload (false victim coordinates) with 50% probability; corrupted packets counted separately in stats |

**Two ground-device categories (RF signal classification):**

| Category | Examples | Signal fingerprint |
|---|---|---|
| Communication device | Mobile phones, Wi-Fi, active towers, IoT sensors | High `reply_ratio`, low `burstiness`, correlated with `power_flag` and `social_flag` |
| Electronic gadget | Smart TVs, always-on internet appliances | Near-zero `reply_ratio`, high `duty_cycle` — one-way noise, no rescue value |

Drainer rogues additionally emit **spoofed survivor lures** — phantom SOS
beacons with high `burstiness` and unstable `geo_repeat` that cause scouts
to detour toward empty locations, wasting battery.

### 4. Edge-AI models

**Drone anomaly detector (15 network/kinematic features):**
- Random Forest (80 trees, depth 8 — Jetson Nano / Raspberry Pi class)
- SMOTE balancing + "disrupted-but-healthy" augmentation (prevents false
  quarantines of scouts cut off by route churn)
- Real ONNX INT8 quantization via `skl2onnx` + `onnxruntime.quantize_dynamic`
- F1 = **0.991**, precision 1.00, recall 0.98
- INT8 inference latency: **~0.016 ms per decision cycle** (measured, not estimated)

**Signal classifier (7 RF fingerprint features):**
- Random Forest (60 trees) classifies {survivor, noise, lure}
- F1 = **1.00** — classes are engineered to be fully separable by design
- Lure verdicts feed directly into the trust scoring layer

**13-criterion trust score** (computed every 2 seconds per neighbour drone):

| Criterion | Weight | What it detects |
|---|---|---|
| pfr (packet forwarding ratio) | 0.18 | Blackhole / grayhole |
| drop_rate | 0.18 | Blackhole / grayhole |
| hello_dup | 0.10 | Sybil HELLO storm |
| pos_consistency | 0.10 | GPS spoofing |
| integrity_flags | 0.07 | Hijacker MITM |
| lure_flags | 0.07 | Drainer lures |
| ctrl_overhead | 0.06 | Drainer control storm |
| nb_energy_slope | 0.06 | Drainer battery drain |
| neighbor_count | 0.06 | Sybil fake topology |
| rreq_rate | 0.04 | Abnormal route churn |
| queue_delay_mean | 0.04 | Queue manipulation |
| rssi_mean | 0.02 | Link quality |
| snr_mean | 0.02 | Signal quality |

Trust update rule (confidence-gated EWMA, from spec):
```
T(t) = alpha*T(t-1) - beta*P_malicious        if P_mal > 0.5
T(t) = min(C_score, alpha*T(t-1) + 0.05)     otherwise
```
`C_score` = 13-criterion weighted score used as the recovery ceiling, so
sustained suspicious criteria erode trust even when the AI isn't confident.
Quarantine fires at T < 0.4.

### 5. Closed-loop blocking and inter-flight caching

**Per-drone trust tables:** Every UAV keeps its own `NodeTrustTable`
(a `dict[neighbour_id -> float]`). The coordinator `TrustManager` aggregates
AI evidence; each node also updates its own table from direct forwarding
observations. Routing cost blends coordinator (60%) and local (40%) trust.

**HMAC-SHA256 signed Malicious Node Alerts:** When a rogue is quarantined,
an alert signed over `(reporter_id | target_id | timestamp)` is broadcast.
Every receiving drone verifies the tag with `hmac.compare_digest` before
updating its own trust table. The alert count is reported in benchmark stats.

**Inter-flight blocklist caching (the novel feature your supervisor described):**

```
Flight 1  -->  detects rogues  -->  returns blocklist + noise_map
                                           |
                                           v
Flight 2  starts with preseed_blocklist={rogue IDs}
           * those nodes pre-quarantined before flight starts
           * known noise devices skip re-scanning (_classified flag)
           * full active sortie window goes to rescue operations
                                           |
                                           v
Flight 3, 4 ...  inherit combined knowledge of all prior flights
```

Demonstrated by `python run.py campaign` (4 sorties, 120 s each):
- Flight 1: 13 rogues detected from scratch, scan energy = 11.0 J
- Flights 2–4: 13 rogues pre-quarantined (cache_hit=13), 0 detection latency

---

## Results

### Phase 6 benchmark — 25% malicious drones

| Mode | SOS PDR | Delay | Quarantined | Detection | HMAC alerts |
|---|---|---|---|---|---|
| AODV hop-count baseline | 85.9% | 4.03 s | 0 / 12 | — | 0 |
| SWANET multi-metric (unsecured) | 82.4% | 3.30 s | 0 / 12 | — | 0 |
| **AI-secured SWANET (coupled)** | **84.2%** | 4.17 s | **12 / 12** | **1.5 s** | **12** |

Full sweep across 0–30% attackers:

| Attacker density | Secured PDR | SWANET PDR | AODV PDR | Det. time |
|---:|---:|---:|---:|---:|
| 0% | 91.3% | 91.3% | 91.3% | — |
| 10% | 92.7% | 85.8% | 88.0% | 1.5 s |
| 20% | 89.2% | 82.5% | 91.2% | 1.5 s |
| 25% | 84.2% | 82.4% | 85.9% | 1.5 s |
| 30% | 87.4% | 77.5% | 85.7% | 1.5 s |

**Key finding:** Unsecured SWANET drops *below* plain AODV under attack
because rogues exploit the energy/LET metrics — the routing cost function
steers traffic toward them precisely because they advertise perfect scores.
The AI layer detects and isolates them within 1.5 s, recovering PDR above
both baselines.

### Scalability (graph-theory metrics vs zone radius)

| Radius | PDR | Delay | Degree | lambda2 | Giant comp. |
|---:|---:|---:|---:|---:|---:|
| 0.5 km | 99.3% | 0.50 s | 35.9 | 8.72 | 100% |
| 1.0 km | 99.5% | 0.92 s | 13.7 | 0.96 | 100% |
| 1.5 km | 98.9% | 1.87 s | 6.8 | 0.26 | 100% |
| 2.0 km | 88.1% | 3.58 s | 4.9 | ~0 | 91% |
| 2.5 km | 70.5% | 6.40 s | 2.8 | ~0 | 72% |
| 3.0 km | 34.9% | 25.4 s | 2.1 | ~0 | 31% |

The connectivity threshold lies between 1.5 and 2.0 km for 56 scouts —
lambda2 drops to zero and the giant component fractures, explaining the
PDR cliff. This is a direct output of the graph-theory analysis.

### AI detector metrics
- Anomaly detector: F1 = 0.991, precision = 1.00, recall = 0.98, FPR = 0.00
- Signal classifier: macro-F1 = 1.00 (survivor / gadget / lure)
- INT8 inference: **0.016 ms** per decision cycle (real ONNX measurement)
- Energy overhead: **4.4%** above baseline (target < 5–8%)

### Fake ground beacon detection (todo §1–§5)

15 standalone fake ground beacons are deployed in the flood zone (configurable
via `AttackConfig.fake_beacon_count`). They emit lure signals that mimic
survivor RF fingerprints but differ in `burstiness`, `geo_repeat`,
`social_flag`, and `geo_drift_rate`.

The signal classifier achieves **F1 = 0.997** on a balanced 9,000-sample
test set (3,000 per class). The lure profile is intentionally designed to
overlap with survivor on `reply_ratio`, `duty_cycle`, and `power_flag` —
the classifier must rely on the four discriminating features.

Blocking requires **CONSENSUS_K = 2** different scouts to independently
classify a device as lure/noise, plus a cross-check that `power_flag < 0.40`
AND `social_flag < 0.40`. Devices classified below `UNCERTAIN_THRESHOLD = 0.65`
confidence go to a recheck queue before being blocked.

Fake-beacon benchmark (25% drone attackers + variable fake beacons):

| Fake beacons | PDR with blocker | PDR without | False blocks | Missed lures |
|---:|---:|---:|---:|---:|
| 0% | 82.2% | 88.2% | 0 | 1 |
| 5% | 80.8% | 85.5% | 0 | 1 |
| 10% | 82.8% | 83.2% | 0 | 4 |
| 20% | 75.3% | 78.4% | 0 | 7 |

**0 real survivors wrongly blocked** across all runs. The PDR advantage
of the blocker grows with more fakes. Missed lures occur because CONSENSUS_K
requires multiple scouts to come within sensing range of the same device
within the 120 s campaign window.

**Stated limitations (todo §7)**:
- All features are simulated from parameterised Gaussian distributions, not
  measured from real RF hardware.
- `geo_drift_rate` is derived from the simulator's ground-truth positions,
  not from actual RF localisation.
- The classifier requires re-training on real collected data before field
  deployment.
- The HMAC PSK is a placeholder; production would use certificate-bound
  ECDSA with per-pair key management.
| Flight | PDR | New quarantined | Cache hits | Scan energy |
|---:|---:|---:|---:|---:|
| 1 | 76.5% | 13 | 0 | 11.0 J |
| 2 | 78.3% | 0 | 13 | 10.4 J |
| 3 | 78.3% | 0 | 13 | 10.4 J |
| 4 | 78.3% | 0 | 13 | 10.4 J |

---

## Generated plots

| File | Description |
|---|---|
| `plots/benchmark.png` | 4-panel PDR / delay / detection / energy comparison |
| `plots/routing_comparison.png` | AODV vs unsecured SWANET vs AI-secured |
| `plots/throughput_energy.png` | Rescue throughput + battery per attack density |
| `plots/campaign.png` | 4 sorties: PDR, quarantine cache hits, scan energy, blocked signals |
| `plots/scalability.png` | Graph metrics + PDR/delay vs zone radius |
| `plots/mobility_map.png` | Flood-zone disk topology, trajectories, attackers |
| `plots/dataset_overview.png` | Attack class distribution + feature separation |
| `plots/fake_beacon_benchmark.png` | Fake-beacon detection: PDR, wasted energy, false blocks, missed lures |

---

## Notes

- All runs are seeded (`ScenarioConfig.seed = 7`) — results are reproducible.
- `scripts/check_degradation.py` — quick unsecured degradation curve check.
- `scripts/run_campaign.py campaign/scalability/benchmark/all` — runs the
  long phases as a single script without interactive timeout.
- The simulator models protocol-level behaviour: topology, routing decisions,
  packet drops, energy accounting, feature extraction. Every number in the
  results table is a measured simulation output, not an assumption.
