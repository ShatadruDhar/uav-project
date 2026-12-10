# AI-Secured SWANET UAV Swarm for Flood Rescue Operations

Final-year project: an AI-driven UAV swarm architecture using a Swarm
Ad-Hoc Network (SWANET/FANET) protocol that enables resilient, autonomous
flood-rescue operations while actively detecting and blocking cyber
attacks in infrastructure-damaged zones.

Implemented as a discrete-time network simulator in pure Python (NumPy /
pandas / scikit-learn), covering the full pipeline: mission modeling,
multi-metric swarm routing, cyber-attack injection, telemetry dataset
generation, edge-AI detection, and closed-loop trust-based threat
blocking.

## Quick start

```powershell
pip install -r requirements.txt
python run.py all          # full pipeline: baseline -> dataset -> train -> benchmark
```

Individual phases:

| Command | Phase | Output |
|---|---|---|
| `python run.py baseline` | Phase 2 | clean benchmark metrics (no attackers) |
| `python run.py dataset`  | Phase 3 | `data/swanet_telemetry.csv` + `plots/dataset_overview.png` |
| `python run.py train`    | Phase 4 | `data/detector.joblib` + `data/model_metrics.txt` |
| `python run.py benchmark`| Phase 6 | `plots/benchmark.png`, `plots/throughput_energy.png` |

## Architecture

```
src/swarmlib/
  config.py       every tunable (scenario, radio, routing, attacks, AI, trust)
  channel.py      path-loss / RSSI / SNR link model, per-tier radio ranges
  mobility.py     Random Waypoint, pheromone swarm search, relay hover
  node.py         UAV / HAP relay / ground node, neighbor tables, energy
  packets.py      priority traffic generation (SOS HIGH, video MED, telemetry LOW)
  routing.py      multi-metric on-demand SWANET routing
                   LinkCost = w1/Energy + w2/LET + w3*QueueDelay (+ trust penalty)
                   with RREQ/RREP accounting, TTL route cache, local repair
  attacks.py      blackhole, grayhole, Sybil (phantom identities + HELLO
                   storm), GPS spoofing (falsified positions + misdirection)
  world.py        the simulation engine (Phases 1-5 orchestration)
  telemetry.py    sliding-window feature extraction + labeled dataset
  ai_model.py     Random Forest / Isolation Forest, SMOTE, augmentation,
                   INT8-equivalent latency measurement
  trust.py        T(t) = alpha*T(t-1) - beta*P_malicious, quarantine,
                   signed alerts
  evaluation.py   Phase-6 stress test and plots
  feature_plots.py dataset overview figures
```

### Scenario (Phase 1)
2 km x 2 km flood zone with destroyed cellular infrastructure. 48
low-altitude scout UAVs (Random Waypoint or pheromone coverage search),
8 high-altitude HAP relays (one GCS-linked), 40 static victim beacons
and 20 surviving water-level IoT sensors. Traffic: HIGH = victim SOS
coordinates (0.12 pkt/s), MED = optical/thermal video, LOW = battery
telemetry, with priority queuing at every hop.

### Routing (Phase 2)
On-demand route discovery (RREQ/RREP) over the live neighbor graph with
Dijkstra using the multi-metric link cost from the spec — residual
energy, link expiration time, queue delay — plus a trust multiplier.
Routes are cached with a TTL and repaired locally on link breakage
(AODV-style). Sources without a route use DTN store-carry buffering.

### Attacks (Phase 3)
10-30% of scouts turn rogue at t=50 s, cycling four attack types.
Rogues falsify HELLO advertisements (impossible battery, rock-stable
link) to attract traffic onto their routes.

- **Blackhole** — drops 100% of transiting rescue packets
- **Grayhole** — drops a random 50% fraction
- **Sybil** — 3 phantom identities shadowing the attacker, advertised
  via a duplicate-identity HELLO storm
- **GPS spoofing** — broadcasts falsified coordinates and misdirects
  60% of geographic forwarding

### Telemetry features (every 2 s window per node)
packet forwarding ratio (cumulative, straddle-proof), drop rate, RREQ
rate, control overhead, duplicate-identity HELLO rate, RSSI/SNR means,
claimed-vs-kinematic position consistency, neighbor count, queue delay,
residual energy, TX rate. Windows are labeled by attack type only when
the attack actually manifests.

### Edge-AI detector (Phase 4)
Random Forest (80 trees, depth 8 — Jetson Nano / Raspberry Pi class)
plus an Isolation Forest fallback, trained on SMOTE-balanced data and
augmented with "disrupted-but-healthy" samples (healthy nodes cut off by
route churn show depressed forwarding ratios without drops) so the
defense never quarantines a rescue drone for being disconnected.

**Real ONNX INT8 quantization**: the model is converted via `skl2onnx`
and quantized with `onnxruntime.quantization.quantize_dynamic`.
Measured true INT8 inference latency: **~0.016 ms per decision cycle**
(FP32: ~17 ms), far inside the 5 ms target.

### Trust & quarantine — per-drone tables (Phase 5)
Each UAV owns a `NodeTrustTable` mapping neighbour IDs to trust scores.
A `TrustManager` coordinator aggregates AI evidence and direct
observations, then issues **HMAC-SHA256-signed Malicious Node Alerts**.
Every receiving drone verifies the tag with `hmac.compare_digest` before
accepting the alert and updating its own table. Only confident AI
verdicts (P_malicious > 0.5) decrement trust; without confident evidence
trust recovers toward 1.0, so the ~1% benign false-positive rate can
never accumulate. Below T=0.4: quarantine, route repair, phantom purge.

## Results (Phase 6)

Three-way comparison — AODV hop-count baseline vs unsecured SWANET vs
AI-secured SWANET — under identical flood-attack scenarios:

| Malicious UAVs | AI-secured PDR (SOS) | AODV PDR (SOS) | SWANET (unsecured) | Det. time |
|---:|---:|---:|---:|---:|
| 0%  | 98.9% | 98.9% | 98.9% | — |
| 10% | 96.5% | 97.8% | 83.9% | 1.5 s |
| 20% | 97.3% | 97.5% | 80.6% | 1.5 s |
| 25% | 96.8% | 97.2% | 68.3% | 1.5 s |
| 30% | 95.8% | 97.0% | 70.0% | 1.5 s |

**Key finding**: unsecured SWANET performs *worse* than AODV under
attack because rogues exploit the energy/LET cost function by
advertising falsely ideal metrics — routing steers traffic toward them.
AI-secured SWANET closes the gap by detecting and isolating those rogues
within 1.5 s, recovering to >96% PDR even at 30% attacker density.

- **12/12 rogues quarantined, 0 healthy nodes wrongly isolated** (25% case)
- All 12 HMAC-signed Malicious Node Alerts independently verified
- Detector: **F1 0.994**, precision 1.00, recall 0.99
- Real ONNX INT8 latency: **~0.016 ms** per decision cycle
- AI energy overhead: **4.4%** (target <5–8%)
- End-to-end SOS delay: ~1.2–1.3 s throughout

Plots: `plots/benchmark.png`, `plots/routing_comparison.png`,
`plots/throughput_energy.png`, `plots/mobility_map.png`,
`plots/dataset_overview.png`.

## Notes

- All runs are seeded (`ScenarioConfig.seed`) and reproducible.
- `scripts/check_degradation.py` re-verifies the unsecured degradation
  curve for any configuration.
- The simulator intentionally models the network/protocol behavior
  (topology, routing, drops, energy, features) rather than
  bit-level PHY; NS-3-class fidelity can be layered on later if a
  committee demands it, but every protocol-level result here is
  measured, not assumed.
