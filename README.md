# AI-Secured SWANET UAV Swarm for Flood Rescue Operations

Final-year project: an AI-driven UAV swarm architecture using a coupled
AODV+SWANET/FANET protocol that enables resilient, autonomous flood-rescue
operations while actively detecting and blocking cyberattacks in
infrastructure-damaged zones.

Implemented as a discrete-time network simulator in pure Python
(NumPy / pandas / scikit-learn / ONNX Runtime).

---

## Quick start

```powershell
pip install -r requirements.txt
python run.py all          # full pipeline end-to-end
```

Individual phases:

| Command | Phase | Output |
|---|---|---|
| `python run.py baseline`    | Phase 2 | Coupled SWANET + AODV clean benchmarks with graph metrics |
| `python run.py map`         | Milestone 1 | `plots/mobility_map.png` — disk topology, trajectories, attackers |
| `python run.py dataset`     | Phase 3 | Telemetry CSV + signal-classification dataset |
| `python run.py train`       | Phase 4 | Anomaly detector (ONNX INT8) + signal classifier |
| `python run.py campaign`    | todo §4 | Multi-flight blocklist caching — `plots/campaign.png` |
| `python run.py scalability` | todo §2 | Graph-theory + radius scalability — `plots/scalability.png` |
| `python run.py benchmark`   | Phase 6 | 3-way AODV/SWANET/Secured comparison — all benchmark plots |

---

## Architecture

```
src/swarmlib/
  config.py        — single source of truth for all parameters
  channel.py       — log-distance path loss, RSSI/SNR, per-tier range
  mobility.py      — Random Waypoint (disk-centred), pheromone swarm
                     search (disk-corrected), Hover (HAP relay)
  node.py          — Node: energy, queue, DTN buffer, NodeTrustTable,
                     signal_profile, device_class, 15 telemetry counters
  packets.py       — Packet dataclass + TrafficGenerator (3 priority streams)
  routing.py       — Coupled AODV+SWANET router and AODV-only baseline
  attacks.py       — 6 attack types: blackhole, grayhole, sybil, spoof,
                     drainer, hijacker
  signals.py       — Signal classification: survivor / gadget / lure
  telemetry.py     — 15-feature window extraction, labelled dataset
  trust.py         — 13-criterion scoring, NodeTrustTable, TrustManager,
                     HMAC-SHA256 signed Malicious Node Alerts
  graph_metrics.py — degree, clustering, λ₂, giant component, Jaccard overlap
  world.py         — Discrete-time simulation engine (Phases 1–5)
  ai_model.py      — Random Forest + ONNX INT8 quantization, training,
                     inference
  evaluation.py    — Phase 6 benchmark: 3 modes × 5 attack fractions
  feature_plots.py — Mobility map, dataset overview
```

---

## System design (from todo.txt)

### 1. Disaster zone (todo §1)
2 km-radius disk flood zone (not a bounding square — nodes sampled via uniform
polar coordinates). HAP relays are placed on a 0.6r ring for even coverage.
Models both **natural** infrastructure damage (destroyed cell towers → no GCS)
and **IT infrastructure damage** (ground IoT sensors survive but are
isolated — routed via UAV mesh).

### 2. Coupled AODV + SWANET routing (todo §2)
The `Router` class has two modes that share identical discovery machinery
(reactive RREQ/RREP accounting, TTL cache, local route repair):

- **`coupled`** (default): AODV discovery semantics + SWANET multi-metric
  path selection:
  ```
  LinkCost = w1/Energy + w2/LET + w3·QueueDelay + hop_tiebreak
             × (1 + 4·(1 − trust))
  ```
  The `hop_tiebreak` term keeps AODV's short-path preference while
  energy/LET/trust steer traffic toward stable, healthy relays.
- **`aodv`**: pure hop-count baseline (cost = 1) — identical discovery,
  apples-to-apples comparison.

Graph-theory evaluation on the final topology snapshot:
mean degree, clustering coefficient, algebraic connectivity λ₂,
giant-component fraction, Jaccard neighbour-set overlap.
Scalability: all metrics plotted at radii 0.5–3.0 km.

### 3. Threat model and device classification (todo §3)
**6 attack types**:
- Blackhole — drops 100% of rescue packets
- Grayhole — probabilistic 50% drop
- Sybil — phantom-identity HELLO storm, corrupts neighbour tables
- GPS Spoofing — falsified positions + 60% misdirection drop
- **Drainer** — control storm + spoofed survivor lures; drains neighbour
  battery via inflated RREQ/HELLO floods
- **Hijacker** — MITM: tampers telemetry payload with 50% probability
  (delivered packets carry false victim coordinates)

**Two ground-device categories** (todo §3):
- **Communication devices** (survivor comms): mobile phones, Wi-Fi/radio
  sources, active mobile towers, IoT water sensors. Bidirectional RF, high
  `reply_ratio`, correlated with power-grid fluctuations (`power_flag`) and
  social-media activity (`social_flag`).
- **Electronic gadgets** (one-way noise): smart TVs and always-on
  internet-connected appliances. High `duty_cycle`, near-zero `reply_ratio`.
  Chasing them wastes drone battery.

Drainer rogues additionally emit **spoofed survivor lures** — phantom SOS
beacons with high `burstiness` and unstable `geo_repeat`.

### 4. Edge-AI models (todo §4)

**Drone anomaly detector**
- Random Forest (80 trees, depth 8) trained on 15-feature telemetry windows
- SMOTE + "disrupted-but-healthy" augmentation
- Real ONNX INT8 quantization via `skl2onnx` + `onnxruntime`
- **F1 = 0.991**, precision 1.00, recall 0.98, INT8 latency **~0.016 ms**

**Signal classifier** (survivor / gadget / lure)
- Random Forest (60 trees) on 7 RF fingerprint features
- **F1 = 1.00** — the three classes are designed to be fully separable
- Lure verdicts feed directly into the trust layer

**13-criterion trust scoring** (computed every 2 s):
pfr (0.18), drop_rate (0.18), hello_dup (0.10), pos_consistency (0.10),
integrity_flags (0.07), lure_flags (0.07), ctrl_overhead (0.06),
nb_energy_slope (0.06), neighbor_count (0.06), rreq_rate (0.04),
queue_delay_mean (0.04), rssi_mean (0.02), snr_mean (0.02).

Trust update (confidence-gated EWMA):
```
T(t) = α·T(t−1) − β·P_malicious   if P_mal > 0.5
T(t) = min(C_score, α·T(t−1) + 0.05)  otherwise  [C_score = 13-criterion ceiling]
```
Quarantine at T < 0.4 → HMAC-SHA256 signed Malicious Node Alert broadcast.

### 5. Closed-loop blocking + inter-flight caching (todo §4)
Each UAV keeps its own `NodeTrustTable` for neighbours.
On quarantine: HMAC-signed alert verified by every peer, routes through
the flagged node evicted, Sybil phantoms purged.

**Inter-flight caching**: the `World` returns a `blocklist` and `noise_map`.
Subsequent flights are initialised with `preseed_blocklist` and
`preseed_noise` so they skip re-detecting already-known threats and noise
devices, dedicating their full active window to rescue operations.
Demonstrated by `python run.py campaign` over 4 sequential sorties.

---

## Results

### Phase 6 benchmark (25% malicious drones)

| Mode | PDR (SOS) | Delay | Quarantined | Det. time | HMAC alerts |
|---|---|---|---|---|---|
| AODV baseline | 97.2% | 1.14 s | 0/12 | — | 0 |
| SWANET unsecured | 68.3% | 1.12 s | 0/12 | — | 0 |
| **AI-secured SWANET** | **96.8%** | 1.24 s | **12/12** | **1.5 s** | **12** |

**Key insight**: unsecured SWANET performs *worse* than AODV because
rogues exploit the energy/LET cost function by advertising falsely ideal
metrics — routing steers traffic directly toward them. The AI layer
detects and isolates them in 1.5 s, recovering to 96.8% PDR.

- Target >85% PDR at 25% malicious drones: ✅ **96.8%**
- Isolation within 1–3 s: ✅ **1.5 s**
- AI energy overhead <5–8%: ✅ **4.4%**
- 0 healthy drones wrongly quarantined: ✅

### Plots generated
| File | Description |
|---|---|
| `plots/benchmark.png` | 4-panel PDR/delay/detection/energy comparison |
| `plots/routing_comparison.png` | AODV vs SWANET vs AI-secured |
| `plots/throughput_energy.png` | Throughput + battery bar charts |
| `plots/campaign.png` | Multi-flight caching: PDR, quarantine, scan energy |
| `plots/scalability.png` | Graph theory metrics + PDR/delay vs zone radius |
| `plots/mobility_map.png` | Flood-zone disk topology with trajectories |
| `plots/dataset_overview.png` | Attack class distribution + feature separation |

---

## Notes
- All runs are seeded (`ScenarioConfig.seed = 7`) and reproducible.
- `scripts/check_degradation.py` quick-checks the unsecured degradation curve.
- `scripts/run_campaign.py` runs campaign + scalability + benchmark as a
  single long-running script (avoids interactive timeout).
- The simulator models protocol-level behaviour (topology, routing, drops,
  energy, features). Every result is measured, not assumed.
