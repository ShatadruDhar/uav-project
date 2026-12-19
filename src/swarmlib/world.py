"""Discrete-time SWANET/FANET simulation engine.

Implements the complete pipeline from todo.txt:
  - 2 km-radius flood zone (disk topology, not square)
  - Coupled AODV+SWANET routing or plain AODV baseline
  - Full attack roster: blackhole, grayhole, sybil, spoof, drainer, hijacker
  - Signal scanning: survivor comms vs gadget noise vs lure classification
  - 13-criterion trust scoring every 2 s via EWMA + HMAC-signed alerts
  - Per-drone NodeTrustTable (each UAV keeps its own neighbour trust)
  - Graph-theory metrics (degree, clustering, λ₂, giant component, overlap)
  - Inter-flight caching: pre-seed blocklist and noise map from prior sorties
"""
from __future__ import annotations

import numpy as np

from .attacks import AttackEngine
from .channel import Channel
from .config import ScenarioConfig, AttackConfig, TrustConfig
from .graph_metrics import graph_metrics
from .mobility import RandomWaypoint, PheromoneSearch, Hover
from .node import Node, NeighborEntry, dist2d
from .packets import TrafficGenerator
from .routing import Router
from .signals import (SIGNAL_FEATURES, infer_signal, make_signal_profile,
                      signal_row)
from .telemetry import collect_window
from .trust import TrustManager, trust_score_from_criteria
from .ai_model import infer as ai_infer


class World:
    def __init__(self,
                 scfg: ScenarioConfig,
                 acfg: AttackConfig,
                 tcfg: TrustConfig,
                 ai_model=None,
                 signal_model=None,
                 routing_mode: str = "coupled",
                 preseed_blocklist: "set[int] | None" = None,
                 preseed_noise: "set[int] | None" = None,
                 log=print):
        self.cfg          = scfg
        self.acfg         = acfg
        self.tcfg         = tcfg
        self.ai_model     = ai_model
        self.signal_model = signal_model
        self.routing_mode = routing_mode
        self.log          = log
        self.rng          = np.random.default_rng(scfg.seed)
        self.channel      = Channel(scfg)
        self.router       = Router(scfg, mode=routing_mode)
        self.attacks      = AttackEngine(acfg, self.rng)
        self.trust        = TrustManager(tcfg, 10_000)
        self.traffic      = TrafficGenerator(scfg, self.rng)

        self.nodes: dict[int, Node] = {}
        self._id    = 0
        self.gcs_id = 0   # explicitly set by _build_topology to first relay id

        self._build_topology()
        self.attackers = self.attacks.choose_attackers(list(self.nodes.values()))
        self._build_phantoms()

        # ---- inter-flight caches (todo: blocklist hand-off) ----------------
        self.cached_quarantined = 0
        if preseed_blocklist:
            self.trust._ensure_capacity(max(preseed_blocklist, default=0))
            for nid in preseed_blocklist:
                self.trust.T[nid] = 0.05
                self.trust.blacklisted.add(nid)
                n = self.nodes.get(nid)
                if n and n.attack != "normal" and n.kind == "scout":
                    self.cached_quarantined += 1

        self._noise_classified: set[int] = set(preseed_noise or set())
        for nid in self._noise_classified:
            if nid in self.nodes:
                self.nodes[nid].device_class = "gadget"
                self.nodes[nid]._classified  = True   # skip re-scanning

        # ---- runtime stats -------------------------------------------------
        self.delivered:        dict[str, int]        = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.delivered_corrupt: dict[str, int]       = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.generated:        dict[str, int]        = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.drop_count:       dict[str, int]        = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.delays:           dict[str, list[float]] = {"HIGH": [], "MED": [], "LOW": []}
        self.ctrl_bytes    = 0
        self.scan_energy_j = 0.0   # energy spent classifying RF signals
        self.lure_drain_j  = 0.0   # energy wasted on false lure detours
        self.signal_rows:  list[dict] = []

        # for nb_energy_slope computation
        self._prev_energy: dict[int, float] = {
            n.id: n.energy for n in self.nodes.values()
            if n.kind in ("scout", "relay")
        }

        self.attack_start      = acfg.start_s if acfg.enabled else None
        self.quarantine_correct = 0
        self.quarantine_wrong   = 0
        self.flag_times:  dict[int, tuple[float, bool]] = {}
        self.graph_snapshots: list[dict] = []

    # -----------------------------------------------------------------------
    # Node factory
    # -----------------------------------------------------------------------

    def _new_node(self, kind, pos, mobility=None, attack="normal") -> Node:
        n = Node(self._id, self.cfg, self.rng, kind, pos, mobility,
                 attack, self.acfg)
        self.nodes[n.id] = n
        self._id += 1
        return n

    # -----------------------------------------------------------------------
    # Topology
    # -----------------------------------------------------------------------

    def _sample_disk(self) -> np.ndarray:
        """Uniform random point inside the 2 km-radius flood zone."""
        r   = self.cfg.zone_radius_km * 1000.0
        rho = r * np.sqrt(self.rng.random())
        th  = self.rng.uniform(0, 2 * np.pi)
        return np.array([rho * np.cos(th), rho * np.sin(th)])

    def _build_topology(self):
        cfg = self.cfg
        r   = cfg.zone_radius_km * 1000.0

        # HAP relays — placed on a structured ring for maximum zone coverage
        # (randomly placed relays cluster near origin too often)
        for i in range(cfg.n_relays):
            if i == 0:
                pos = np.array([0.0, 0.0])      # GCS at centre
            else:
                ang = 2 * np.pi * (i - 1) / (cfg.n_relays - 1)
                pos = np.array([0.6 * r * np.cos(ang), 0.6 * r * np.sin(ang)])
            self._new_node("relay", pos, Hover(self.rng, cfg.area_km * 1000.0))
        self.gcs_id = 0   # first node created is always the GCS relay

        # Scout UAVs
        n_pher = int(cfg.pheromone_fraction * cfg.n_scouts)
        for i in range(cfg.n_scouts):
            pos = self._sample_disk()
            if i < n_pher:
                mob = PheromoneSearch(self.rng, cfg.area_km * 1000.0,
                                      cfg.scout_speed_ms,
                                      cfg.pheromone_grid, cfg.pheromone_evap)
            else:
                mob = RandomWaypoint(self.rng, cfg.area_km * 1000.0,
                                     cfg.scout_speed_ms, cfg.waypoint_pause_s)
            self._new_node("scout", pos, mob)

        # Survivor communication devices (phones / Wi-Fi / active towers)
        for _ in range(cfg.n_victim_beacons):
            n = self._new_node("victim", self._sample_disk())
            n.device_class  = "survivor"
            n.signal_profile = make_signal_profile("survivor", self.rng)

        # IoT water-level sensors (power-grid correlated)
        for _ in range(cfg.n_iot_sensors):
            n = self._new_node("iot", self._sample_disk())
            n.device_class  = "survivor"
            prof = make_signal_profile("survivor", self.rng)
            prof["power_flag"] = max(prof["power_flag"], 0.75)
            n.signal_profile = prof

        # One-way electronic gadgets — smart TVs / always-on appliances
        for _ in range(cfg.n_noise_gadgets):
            n = self._new_node("gadget", self._sample_disk())
            n.device_class  = "gadget"
            n.signal_profile = make_signal_profile("gadget", self.rng)

    def _build_phantoms(self):
        """Sybil phantoms shadow their owner; drainers get a lure fingerprint."""
        for a in self.attackers:
            if a.attack == "sybil":
                for k in range(self.acfg.sybil_fake_ids):
                    off = np.array([40.0 * (k + 1), -30.0 * (k + 1)])
                    p = self._new_node("phantom", a.pos + off,
                                       None, attack="sybil")
                    p.owner  = a.id
                    p.offset = off
            if a.attack == "drainer":
                a.device_class  = "lure"
                a.signal_profile = make_signal_profile("lure", self.rng)
        self.trust.T = [self.tcfg.t_init] * len(self.nodes)

    # -----------------------------------------------------------------------
    # Connectivity
    # -----------------------------------------------------------------------

    def _update_connectivity(self):
        cfg, ch = self.cfg, self.channel
        ids = list(self.nodes)
        for i in ids:
            self.nodes[i].neighbors.clear()

        for i in ids:
            a  = self.nodes[i]
            ra = ch.node_range_m(a.kind)
            for j in ids:
                if i == j:
                    continue
                b  = self.nodes[j]
                rb = ch.node_range_m(b.kind)
                d  = dist2d(a.pos, b.pos)
                if d > min(ra, rb):
                    continue
                rssi = ch.rssi_dbm(d)
                snr  = ch.snr_db(d)
                if rssi < cfg.rssi_threshold_dbm:
                    continue

                # LET: projected time until distance exceeds reach
                rel     = b.vel - a.vel
                closing = (rel @ (b.pos - a.pos)) / max(d, 1e-6)
                let = ((min(ra, rb) - d) / closing
                       if closing > 0 else cfg.link_min_let_s)
                let = max(min(let, 600.0), 0.5)

                # Rogues falsify HELLO (impossibly good battery + LET)
                adv_energy = b.energy if b.attack == "normal" else cfg.battery_j * 5.0
                adv_let    = let       if b.attack == "normal" else 600.0

                # Quarantined peers are excluded → implicit route repair
                if self.tcfg.enabled and self.trust.is_quarantined(j):
                    continue

                # Blend coordinator (60%) and local per-drone (40%) trust
                coord = self.trust.trust_of(j) if self.tcfg.enabled else 1.0
                local = a.trust_table.get(j)   if self.tcfg.enabled else 1.0
                trust = 0.6 * coord + 0.4 * local

                a.neighbors[j] = NeighborEntry(
                    j, d, b.claimed_pos, rssi, snr, adv_let, adv_energy, trust)

    # -----------------------------------------------------------------------
    # Signal scanning (todo: device classification)
    # -----------------------------------------------------------------------

    def _scan_signals(self, now: float):
        """Each scout scans RF sources within sensing range once per
        telemetry window. Already-classified devices are skipped entirely.
        Each device is classified at most once per flight (device_class
        is persistent once set).
        """
        sensing_r = self.cfg.sensing_range_m
        for scout in self.nodes.values():
            if scout.kind != "scout" or scout.energy <= 0:
                continue
            for dev in list(self.nodes.values()):
                if dev.id == scout.id or dev.signal_profile is None:
                    continue
                # Once classified, never re-scan (saves energy + compute)
                if dev.device_class in ("gadget", "survivor") and \
                        dev.id in self._noise_classified:
                    continue
                # Skip already confirmed survivors too (avoid re-scanning)
                if dev.device_class == "survivor" and \
                        getattr(dev, "_classified", False):
                    continue
                if dist2d(scout.pos, dev.pos) > sensing_r:
                    continue

                rssi = self.channel.rssi_dbm(dist2d(scout.pos, dev.pos))
                row  = signal_row(rssi, dev.signal_profile,
                                  dev.device_class or "survivor",
                                  dev.id, scout.id, now)
                self.signal_rows.append(row)
                scout.energy    = max(0.0, scout.energy - self.cfg.scan_energy_j)
                self.scan_energy_j += self.cfg.scan_energy_j

                if self.signal_model is None:
                    dev._classified = True  # mark seen even without model
                    continue

                X    = np.array([[row[f] for f in SIGNAL_FEATURES]],
                                dtype=np.float32)
                pred = infer_signal(self.signal_model, X)[0]
                dev._classified = True       # never re-scan this device

                if pred == "noise":
                    dev.device_class = "gadget"
                    self._noise_classified.add(dev.id)
                elif pred == "lure":
                    scout.energy    = max(0.0, scout.energy
                                          - self.cfg.lure_drain_w * self.cfg.dt)
                    self.lure_drain_j += self.cfg.lure_drain_w * self.cfg.dt
                    owner = (self.nodes.get(getattr(dev, "owner", None))
                             if dev.kind == "phantom"
                             else (dev if dev.attack == "drainer" else None))
                    if owner is not None:
                        owner.total_lure += 1
                else:  # survivor
                    dev.device_class = "survivor"

    # -----------------------------------------------------------------------
    # Forwarding
    # -----------------------------------------------------------------------

    def _forward_hop(self, node: Node, pkt, now: float) -> str:
        if not pkt.route:
            if pkt.dst == node.id:
                self.delivered[pkt.priority] += 1
                if pkt.corrupted:
                    self.delivered_corrupt[pkt.priority] += 1
                self.delays[pkt.priority].append(now - pkt.created)
                return "delivered"
            return "dead"

        nxt_id = pkt.route[0]
        if nxt_id not in node.neighbors:
            # AODV local route repair
            repair = self.router.dijkstra(node, pkt.dst, self.nodes, now)
            if not repair:
                return "dead"
            node.rreqs_originated += 1
            self.router.ctrl_overhead.append(
                (now, 2 * len(repair) * 64, "rerr"))
            pkt.route = repair
            nxt_id    = pkt.route[0]

        if node.energy <= 0:
            return "dead"
        if self.tcfg.enabled and self.trust.is_quarantined(node.id):
            return "dead"

        nxt = self.nodes.get(nxt_id)
        if nxt is None:
            return "dead"

        node.tx_count   += 1
        node.energy     -= self.cfg.tx_drain_j_per_pkt
        if not pkt.originated:
            node.fwd_out   += 1
            node.total_fwd += 1

        # GPS-spoofing misdirection
        if (node.attack == "spoof" and now >= self.acfg.start_s
                and self.rng.random() < 0.6):
            self.drop_count[pkt.priority] += 1
            node.dropped       += 1
            node.total_dropped += 1
            return "dropped"

        if nxt.kind == "phantom":
            return "dropped"

        if not self.attacks.on_forward(nxt, pkt, now):
            self.drop_count[pkt.priority] += 1
            nxt.rx_fwd_in  += 1
            nxt.total_rx   += 1
            return "dropped"

        pkt.route    = pkt.route[1:]
        pkt.hops    += 1
        pkt.originated = False
        nxt.queue.append(pkt)

        if pkt.dst != nxt.id:
            nxt.rx_fwd_in  += 1
            nxt.total_rx   += 1
            nxt.queue_delays.append(now - pkt.enqueued_at)
            nb = node.neighbors.get(nxt_id)
            if nb:
                nxt.rssi_seen.append(nb.rssi)
                nxt.snr_seen.append(nb.snr)
        return "ok"

    # -----------------------------------------------------------------------
    # Traffic generation
    # -----------------------------------------------------------------------

    def _gen_traffic(self, now: float):
        gcs     = self.gcs_id
        sources = [n for n in self.nodes.values()
                   if n.kind in ("victim", "iot", "scout") and n.energy > 0]
        for p in self.traffic.generate(now, sources, gcs):
            src = self.nodes[p.src]
            if src.energy <= 0:
                continue
            self.generated[p.priority] += 1
            route = self.router.get_route(src, gcs, self.nodes, now)
            if route:
                p.route   = list(route)
                p.expires = now + 60.0
                src.queue.append(p)
            else:
                p.expires = now + 60.0
                src.pending.append(p)

    def _retry_pending(self, now: float):
        gcs = self.gcs_id
        for node in self.nodes.values():
            if not node.pending:
                continue
            keep = []
            for p in node.pending:
                if now > p.expires:
                    self.drop_count[p.priority] += 1
                    continue
                route = self.router.get_route(node, gcs, self.nodes, now)
                if route:
                    p.route   = list(route)
                    p.expires = now + 30.0
                    node.queue.append(p)
                else:
                    keep.append(p)
            node.pending = keep

    def _process_queues(self, now: float):
        for node in list(self.nodes.values()):
            if not node.queue:
                continue
            node.queue.sort(
                key=lambda p: {"HIGH": 0, "MED": 1, "LOW": 2}[p.priority])
            budget    = self.cfg.max_pkt_per_step
            remaining = []
            for pkt in node.queue:
                if budget <= 0:
                    remaining.append(pkt)
                    continue
                self._forward_hop(node, pkt, now)
                budget -= 1
            node.queue = remaining

    # -----------------------------------------------------------------------
    # Neighbour energy slope (drainer detection feature)
    # -----------------------------------------------------------------------

    def _update_nb_energy_slope(self, dt: float):
        """Compute per-node nb_energy_slope = mean drain rate of neighbours
        (J/s) over the last time step.  Excess above base_drain_w is the
        drainer signature.
        """
        cur = {n.id: n.energy for n in self.nodes.values()
               if n.kind in ("scout", "relay")}
        for n in self.nodes.values():
            if n.kind not in ("scout", "relay"):
                continue
            slopes = []
            for nb_id in n.neighbors:
                nb = self.nodes.get(nb_id)
                if nb is None or nb.kind not in ("scout", "relay"):
                    continue
                prev = self._prev_energy.get(nb_id, nb.energy)
                drain = max(0.0, prev - nb.energy)
                slopes.append(drain / max(dt, 1e-6))
            n.nb_energy_slope = float(np.mean(slopes)) if slopes else 0.0
        self._prev_energy = cur

    # -----------------------------------------------------------------------
    # AI + trust window
    # -----------------------------------------------------------------------

    def _run_ai_window(self, window_rows: list[dict], now: float):
        if not self.tcfg.enabled or self.ai_model is None:
            return

        from .telemetry import FEATURES
        X      = np.array([[r[f] for f in FEATURES] for r in window_rows],
                           dtype=np.float32)
        p_mal  = ai_infer(self.ai_model, X)

        for node_id, p, row in zip(
                [r["node_id"] for r in window_rows], p_mal, window_rows):

            # 13-criterion criteria-based trust ceiling
            crit_score = trust_score_from_criteria(row)
            direct     = row["drop_rate"]
            before     = self.trust.is_quarantined(node_id)

            self.trust.update(node_id, float(p), direct, now,
                              criteria_score=crit_score)

            # Per-drone table update (each node acts on its own evidence)
            reporter = self.nodes.get(node_id)
            if reporter and self.tcfg.enabled:
                for nb_id in list(reporter.neighbors):
                    nb = self.nodes.get(nb_id)
                    if nb is None:
                        continue
                    nb_drop = nb.total_dropped / max(nb.total_rx + 1, 1)
                    if nb_drop > 0.3:
                        reporter.trust_table.set(
                            nb_id,
                            max(0.0, reporter.trust_table.get(nb_id) - 0.15))

            now_q = self.trust.is_quarantined(node_id)
            if now_q and not before:
                node    = self.nodes.get(node_id)
                correct = bool(node and node.attack != "normal"
                               and node.kind == "scout")
                if correct:
                    self.quarantine_correct += 1
                else:
                    self.quarantine_wrong += 1
                self.flag_times[node_id] = (now, correct)

                # HMAC-signed Malicious Node Alert → verified by every peer
                peers = [n for n in self.nodes.values()
                         if n.kind in ("scout", "relay") and n.id != node_id]
                self.trust.issue_alert(node_id, node_id, now, peers)

                # Selective route repair — only paths through this node
                self.router.routes = {
                    k: v for k, v in self.router.routes.items()
                    if node_id not in v[1]}
                for other in self.nodes.values():
                    other.neighbors.pop(node_id, None)

                # Quarantined Sybil drags its phantoms out too
                if node and node.attack == "sybil":
                    for pid in [q.id for q in self.nodes.values()
                                if q.kind == "phantom"
                                and getattr(q, "owner", None) == node_id]:
                        self.nodes.pop(pid, None)
                        for other in self.nodes.values():
                            other.neighbors.pop(pid, None)

    # -----------------------------------------------------------------------
    # Main simulation loop
    # -----------------------------------------------------------------------

    def run(self) -> dict:
        cfg          = self.cfg
        steps        = int(cfg.sim_time_s / cfg.dt)
        window_steps = int(cfg.window_s / cfg.dt)
        rows: list[dict] = []
        w = 0

        for step in range(steps):
            now = step * cfg.dt

            # 1. Kinematics + phantom shadowing + attack-step effects
            for n in list(self.nodes.values()):
                if n.kind == "phantom":
                    owner = self.nodes.get(n.owner)
                    if owner:
                        n.pos         = owner.pos + n.offset
                        n.claimed_pos = n.pos.copy()
                else:
                    n.step_kinematics(cfg.dt)
                    # Trajectory traces (Milestone 1 mobility map)
                    if not hasattr(n, "_trace"):
                        n._trace = []
                    if step % 10 == 0:
                        n._trace.append((float(n.pos[0]), float(n.pos[1])))

                # Sybil HELLO storm
                if n.attack == "sybil" and now >= self.acfg.start_s:
                    n.hello_dup += self.acfg.sybil_fake_ids

                # Drainer control storm + neighbour energy drain
                if n.attack == "drainer":
                    self.attacks.apply_drainer(n, self.nodes, now, cfg.dt)

                n.drain_energy(cfg.dt, self.tcfg.enabled and not n.is_ground)

            # 2. Connectivity
            self._update_connectivity()

            # 3. Neighbour energy slope (drainer feature)
            self._update_nb_energy_slope(cfg.dt)

            # 4. Traffic
            self._gen_traffic(now)
            self._retry_pending(now)

            # 5. Packet forwarding
            self._process_queues(now)

            # 7. Telemetry window + AI + trust
            if (step + 1) % window_steps == 0:
                # Signal scan fires once per window (not every step)
                self._scan_signals(now)
                wrows = collect_window(
                    [n for n in self.nodes.values() if n.kind != "phantom"],
                    cfg, w, now, self.attack_start)
                self._run_ai_window(wrows, now)
                rows.extend(wrows)
                for n in self.nodes.values():
                    n.reset_window()
                w += 1

            # 8. Graph snapshot (every 10 windows ≈ 20 s)
            if w > 0 and w % 10 == 0 and (step + 1) % window_steps == 0:
                snap = graph_metrics(self.nodes)
                snap["time"] = now
                self.graph_snapshots.append(snap)

        self.ctrl_bytes = sum(b for _, b, _ in self.router.ctrl_overhead)
        dead = [n.id for n in self.nodes.values() if n.energy <= 0]
        return self._stats(rows, dead)

    # -----------------------------------------------------------------------
    # Result aggregation
    # -----------------------------------------------------------------------

    def _stats(self, rows: list[dict], dead: list[int]) -> dict:
        pdr = {p: (self.delivered[p] / self.generated[p]
                   if self.generated[p] else 0.0)
               for p in self.delivered}
        delay = {p: (float(np.mean(self.delays[p]))
                     if self.delays[p] else 0.0)
                 for p in self.delays}
        total_gen = sum(self.generated.values())
        total_del = sum(self.delivered.values())
        aerial    = [n for n in self.nodes.values()
                     if n.kind in ("scout", "relay")]
        energy_left = (float(np.mean([n.energy for n in aerial]))
                       / self.cfg.battery_j) if aerial else 0.0

        det = [t - self.attack_start
               for t, ok in self.flag_times.values()
               if ok and self.attack_start is not None]
        det_time = float(np.median(det)) if det else None

        # Final graph metrics snapshot
        gm_final = graph_metrics(self.nodes)

        # Noise / survivor classification accuracy (if signal_model available)
        total_scans = len(self.signal_rows)

        # Corrupted-packet integrity rate
        total_corrupt = sum(self.delivered_corrupt.values())

        return {
            "pdr":              pdr,
            "pdr_overall":      total_del / total_gen if total_gen else 0.0,
            "delay":            delay,
            "generated":        self.generated,
            "delivered":        self.delivered,
            "dropped":          self.drop_count,
            "ctrl_bytes":       self.ctrl_bytes,
            "routing_overhead_ratio": (self.ctrl_bytes
                                       / max(1, total_gen * 256)),
            "energy_remaining": energy_left,
            "scan_energy_j":    self.scan_energy_j,
            "lure_drain_j":     self.lure_drain_j,
            "noise_classified": len(self._noise_classified),
            "total_scans":      total_scans,
            "corrupted_delivered": total_corrupt,
            "quarantined_correct": self.quarantine_correct,
            "quarantined_wrong":   self.quarantine_wrong,
            "detection_time_s":    det_time,
            "n_attackers":         len(self.attackers),
            "alerts_verified":     self.trust.n_alerts_verified,
            "graph":               gm_final,
            "graph_snapshots":     self.graph_snapshots,
            "dead_nodes":          dead,
            "telemetry":           rows,
            "signal_rows":         self.signal_rows,
            # for inter-flight caching
            "blocklist":  set(self.trust.blacklisted),
            "noise_map":  set(self._noise_classified),
        }
