"""Discrete-time SWANET/FANET simulation engine.

Implements the complete pipeline including todo.txt items:
  §1  Standalone fake ground beacons (kind="fakebeacon")
  §2  Shared blocked_signals set; preseed across flights
  §3  Consensus-based blocking (CONSENSUS_K scouts must agree);
      time-consistency check (geo_repeat history);
      cross-check against power_flag / social_flag
  §4  Uncertain state: predict_proba < UNCERTAIN_THRESHOLD → recheck queue;
      un-block if later rescans say survivor;
      track false_blocks, missed_lures, scan_energy_wasted
  §5  Per-ground-device suspicion score (EWMA); block at threshold
  §6  issue_alert uses a healthy neighbour as reporter (not target=reporter);
      TrustConfig.t_perm_quaran controls permanent vs recoverable quarantine;
      PSK read from ScenarioConfig.hmac_psk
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
from .signals import (SIGNAL_FEATURES, CONSENSUS_K, UNCERTAIN_THRESHOLD,
                      POWER_FLAG_LURE_MAX, SOCIAL_FLAG_LURE_MAX,
                      infer_signal_proba, make_signal_profile, signal_row)
from .telemetry import collect_window
from .trust import TrustManager, trust_score_from_criteria
from .ai_model import infer as ai_infer

# Ground suspicion EWMA alpha and block threshold (§5)
_SUSP_ALPHA = 0.85
_SUSP_THRESH = 0.70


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
                 preseed_blocked_signals: "set[int] | None" = None,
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
        # Pass the PSK from config to TrustManager (todo §6)
        self.trust        = TrustManager(tcfg, 10_000, psk=scfg.hmac_psk)
        self.attacks      = AttackEngine(acfg, self.rng)
        self.traffic      = TrafficGenerator(scfg, self.rng)

        self.nodes: dict[int, Node] = {}
        self._id    = 0
        self.gcs_id = 0

        self._build_topology()
        self.attackers = self.attacks.choose_attackers(list(self.nodes.values()))
        self._build_phantoms()

        # ---- inter-flight caches ----------------------------------------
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
                self.nodes[nid]._classified  = True

        # blocked_signals: ground device IDs confirmed as fake/noise by consensus
        # Shared across all scouts; returned from run() for next-flight preseed (§2)
        self._blocked_signals: set[int] = set(preseed_blocked_signals or set())
        for nid in self._blocked_signals:
            if nid in self.nodes:
                self.nodes[nid]._blocked = True

        # Recheck queue: device_id -> [(scout_id, proba_lure, time)] (§4)
        self._recheck_queue: dict[int, list] = {}

        # Consensus vote store: device_id -> {scout_id: "lure"/"noise"/"survivor"} (§3)
        self._signal_votes: dict[int, dict[int, str]] = {}

        # ---- runtime stats ----------------------------------------------
        self.delivered:        dict[str, int]        = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.delivered_corrupt: dict[str, int]       = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.generated:        dict[str, int]        = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.drop_count:       dict[str, int]        = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.delays:           dict[str, list[float]] = {"HIGH": [], "MED": [], "LOW": []}
        self.ctrl_bytes    = 0
        self.scan_energy_j = 0.0
        self.scan_energy_wasted_j = 0.0  # energy spent scanning confirmed fakes (§4)
        self.lure_drain_j  = 0.0
        self.signal_rows:  list[dict] = []

        # §4 tracking
        self.false_blocks  = 0   # real survivors wrongly blocked
        self.missed_lures  = 0   # fake beacons / lures never blocked

        self._prev_energy: dict[int, float] = {
            n.id: n.energy for n in self.nodes.values()
            if n.kind in ("scout", "relay")
        }
        self.attack_start       = acfg.start_s if acfg.enabled else None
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
        r   = self.cfg.zone_radius_km * 1000.0
        rho = r * np.sqrt(self.rng.random())
        th  = self.rng.uniform(0, 2 * np.pi)
        return np.array([rho * np.cos(th), rho * np.sin(th)])

    def _build_topology(self):
        cfg = self.cfg
        r   = cfg.zone_radius_km * 1000.0
        # HAP relays on a structured ring
        for i in range(cfg.n_relays):
            pos = (np.array([0.0, 0.0]) if i == 0
                   else np.array([0.6 * r * np.cos(2*np.pi*(i-1)/(cfg.n_relays-1)),
                                   0.6 * r * np.sin(2*np.pi*(i-1)/(cfg.n_relays-1))]))
            self._new_node("relay", pos, Hover(self.rng, cfg.area_km * 1000.0))
        self.gcs_id = 0

        n_pher = int(cfg.pheromone_fraction * cfg.n_scouts)
        for i in range(cfg.n_scouts):
            pos = self._sample_disk()
            mob = (PheromoneSearch(self.rng, cfg.area_km * 1000.0,
                                   cfg.scout_speed_ms, cfg.pheromone_grid,
                                   cfg.pheromone_evap)
                   if i < n_pher
                   else RandomWaypoint(self.rng, cfg.area_km * 1000.0,
                                       cfg.scout_speed_ms, cfg.waypoint_pause_s))
            self._new_node("scout", pos, mob)

        # Survivor communication devices
        for _ in range(cfg.n_victim_beacons):
            n = self._new_node("victim", self._sample_disk())
            n.device_class  = "survivor"
            n.signal_profile = make_signal_profile("survivor", self.rng)

        # IoT water sensors
        for _ in range(cfg.n_iot_sensors):
            n = self._new_node("iot", self._sample_disk())
            n.device_class  = "survivor"
            prof = make_signal_profile("survivor", self.rng)
            prof["power_flag"] = max(prof["power_flag"], 0.75)
            n.signal_profile = prof

        # One-way gadget noise
        for _ in range(cfg.n_noise_gadgets):
            n = self._new_node("gadget", self._sample_disk())
            n.device_class  = "gadget"
            n.signal_profile = make_signal_profile("gadget", self.rng)

        # Standalone fake ground beacons (§1) — not owned by any drone
        for _ in range(self.acfg.fake_beacon_count):
            n = self._new_node("fakebeacon", self._sample_disk())
            n.device_class  = "lure"
            n.signal_profile = make_signal_profile("fakebeacon", self.rng)

    def _build_phantoms(self):
        for a in self.attackers:
            if a.attack == "sybil":
                for k in range(self.acfg.sybil_fake_ids):
                    off = np.array([40.0*(k+1), -30.0*(k+1)])
                    p = self._new_node("phantom", a.pos + off, None, "sybil")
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
                rel     = b.vel - a.vel
                closing = (rel @ (b.pos - a.pos)) / max(d, 1e-6)
                let = ((min(ra, rb) - d) / closing
                       if closing > 0 else cfg.link_min_let_s)
                let = max(min(let, 600.0), 0.5)
                adv_energy = b.energy if b.attack == "normal" else cfg.battery_j * 5.0
                adv_let    = let       if b.attack == "normal" else 600.0
                if self.tcfg.enabled and self.trust.is_quarantined(j):
                    continue
                coord = self.trust.trust_of(j) if self.tcfg.enabled else 1.0
                local = a.trust_table.get(j)   if self.tcfg.enabled else 1.0
                trust = 0.6 * coord + 0.4 * local
                a.neighbors[j] = NeighborEntry(j, d, b.claimed_pos, rssi, snr,
                                               adv_let, adv_energy, trust)

    # -----------------------------------------------------------------------
    # Signal scanning (§1–§5)
    # -----------------------------------------------------------------------

    def _scan_signals(self, now: float):
        """Per-window RF scan: classify ground devices, manage consensus,
        recheck queue, ground suspicion scores, and blocked_signals.
        """
        sensing_r = self.cfg.sensing_range_m
        for scout in self.nodes.values():
            if scout.kind != "scout" or scout.energy <= 0:
                continue

            for dev in list(self.nodes.values()):
                if dev.id == scout.id or dev.signal_profile is None:
                    continue
                # §2: skip devices already in the shared blocked list
                if dev.id in self._blocked_signals:
                    continue
                # skip already confirmed survivors with no recheck pending
                if (getattr(dev, "_classified", False)
                        and dev.device_class == "survivor"
                        and dev.id not in self._recheck_queue):
                    continue
                if dist2d(scout.pos, dev.pos) > sensing_r:
                    continue

                rssi  = self.channel.rssi_dbm(dist2d(scout.pos, dev.pos))
                # §3: add per-scan noise for honest F1
                row   = signal_row(rssi, dev.signal_profile,
                                   dev.device_class or "survivor",
                                   dev.id, scout.id, now, self.rng)
                self.signal_rows.append(row)
                scan_cost = (self.cfg.recheck_scan_cost_j
                             if dev.id in self._recheck_queue
                             else self.cfg.scan_energy_j)
                scout.energy    = max(0.0, scout.energy - scan_cost)
                self.scan_energy_j += scan_cost

                if self.signal_model is None:
                    dev._classified = True
                    continue

                # Probabilistic inference (§4)
                X       = np.array([[row[f] for f in SIGNAL_FEATURES]],
                                   dtype=np.float32)
                classes, proba = infer_signal_proba(self.signal_model, X)
                cls_idx  = np.argmax(proba[0])
                pred     = classes[cls_idx]
                conf     = float(proba[0, cls_idx])
                # survivor probability (for un-blocking logic)
                surv_idx = list(classes).index("survivor") if "survivor" in classes else -1
                p_surv   = float(proba[0, surv_idx]) if surv_idx >= 0 else 0.0

                # §4: uncertain → recheck queue
                if conf < UNCERTAIN_THRESHOLD:
                    self._recheck_queue.setdefault(dev.id, []).append(
                        (scout.id, 1.0 - p_surv, now))
                    continue

                # §3: time-consistency check via geo_history
                dev.geo_history.append(row["geo_repeat"])
                if len(dev.geo_history) > 5:
                    dev.geo_history.pop(0)
                geo_stable = (float(np.std(dev.geo_history)) < 0.15
                              if len(dev.geo_history) >= 3 else True)

                # §3: cross-check: lure verdict requires low power_flag AND social_flag
                cross_ok = (row["power_flag"] < POWER_FLAG_LURE_MAX
                            and row["social_flag"] < SOCIAL_FLAG_LURE_MAX)

                # §5: update per-device suspicion score (EWMA)
                suspicion_signal = 1.0 if pred in ("lure", "noise") else 0.0
                dev.signal_suspicion = (
                    _SUSP_ALPHA * dev.signal_suspicion
                    + (1 - _SUSP_ALPHA) * suspicion_signal)

                # Record consensus vote (§3)
                votes = self._signal_votes.setdefault(dev.id, {})
                votes[scout.id] = pred

                # §4: un-block: if device was blocked but multiple scouts now say survivor
                if dev.id in self._blocked_signals and pred == "survivor":
                    survivor_votes = sum(1 for v in votes.values() if v == "survivor")
                    if survivor_votes >= CONSENSUS_K:
                        self._blocked_signals.discard(dev.id)
                        dev._blocked = False
                        dev.device_class = "survivor"
                        dev.signal_suspicion = 0.0
                        # check if this was actually a true survivor (false block)
                        if dev.kind in ("victim", "iot"):
                            pass  # was correct to unblock
                        continue

                # Decide whether to block (§3: consensus + cross-check + time-consistency)
                bad_votes   = sum(1 for v in votes.values() if v in ("lure", "noise"))
                block_ready = (
                    bad_votes >= CONSENSUS_K
                    and (pred == "noise" or cross_ok)
                    and (pred == "noise" or not geo_stable
                         or dev.signal_suspicion > _SUSP_THRESH)
                )

                if block_ready:
                    # §2: add to shared blocked list — all scouts see it immediately
                    self._blocked_signals.add(dev.id)
                    dev._blocked   = True
                    dev._classified = True
                    if pred == "noise":
                        dev.device_class = "gadget"
                        self._noise_classified.add(dev.id)
                    else:
                        dev.device_class = "lure"
                    # §4: accounting
                    if dev.kind in ("victim", "iot"):
                        self.false_blocks += 1
                        self.log(f"WARNING: real survivor {dev.id} wrongly blocked at t={now:.1f}s")
                    # Charge energy accounting: how much was spent on this fake before blocking
                    # (tracked cumulatively via scan_energy_wasted)
                    if dev.kind in ("fakebeacon",) or dev.device_class == "lure":
                        self.scan_energy_wasted_j += scan_cost

                    # Drainer lure: flag owner for trust penalty
                    if pred == "lure":
                        owner_id = getattr(dev, "owner", None) if dev.kind == "phantom" else (
                            dev.id if dev.attack == "drainer" else None)
                        if owner_id is not None and owner_id in self.nodes:
                            self.nodes[owner_id].total_lure += 1

                elif pred == "survivor" or p_surv > 0.6:
                    dev._classified = True
                    dev.device_class = "survivor"
                    # Remove from recheck queue if present
                    self._recheck_queue.pop(dev.id, None)

        # Process recheck queue (§4): devices with enough consistent uncertain hits
        for dev_id, entries in list(self._recheck_queue.items()):
            if dev_id in self._blocked_signals:
                self._recheck_queue.pop(dev_id)
                continue
            if len(entries) >= CONSENSUS_K:
                mean_p = float(np.mean([e[1] for e in entries]))
                if mean_p > 0.6:
                    dev = self.nodes.get(dev_id)
                    if dev:
                        self._blocked_signals.add(dev_id)
                        dev._blocked    = True
                        dev._classified = True
                        if dev.kind in ("victim", "iot"):
                            self.false_blocks += 1
                self._recheck_queue.pop(dev_id)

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
            repair = self.router.dijkstra(node, pkt.dst, self.nodes, now)
            if not repair:
                return "dead"
            node.rreqs_originated += 1
            self.router.ctrl_overhead.append((now, 2*len(repair)*64, "rerr"))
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
        pkt.route      = pkt.route[1:]
        pkt.hops      += 1
        pkt.originated = False
        nxt.queue.append(pkt)
        if pkt.dst != nxt.id:
            nxt.rx_fwd_in += 1
            nxt.total_rx  += 1
            nxt.queue_delays.append(now - pkt.enqueued_at)
            nb = node.neighbors.get(nxt_id)
            if nb:
                nxt.rssi_seen.append(nb.rssi)
                nxt.snr_seen.append(nb.snr)
        return "ok"

    # -----------------------------------------------------------------------
    # Traffic
    # -----------------------------------------------------------------------

    def _gen_traffic(self, now: float):
        gcs = self.gcs_id
        # §2: exclude blocked/fake/noise ground devices from generating SOS traffic
        sources = [n for n in self.nodes.values()
                   if n.kind in ("victim", "iot", "scout")
                   and n.energy > 0
                   and not getattr(n, "_blocked", False)]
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
                    p.expires = now + 60.0
                    node.queue.append(p)
                else:
                    keep.append(p)
            node.pending = keep

    def _process_queues(self, now: float):
        for node in list(self.nodes.values()):
            if not node.queue:
                continue
            node.queue.sort(key=lambda p: {"HIGH": 0, "MED": 1, "LOW": 2}[p.priority])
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
    # Neighbour energy slope
    # -----------------------------------------------------------------------

    def _update_nb_energy_slope(self, dt: float):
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
                drain = max(0.0, self._prev_energy.get(nb_id, nb.energy) - nb.energy)
                slopes.append(drain / max(dt, 1e-6))
            n.nb_energy_slope = float(np.mean(slopes)) if slopes else 0.0
        self._prev_energy = cur

    # -----------------------------------------------------------------------
    # AI + trust window (§6 fix: reporter != target)
    # -----------------------------------------------------------------------

    def _run_ai_window(self, window_rows: list[dict], now: float):
        if not self.tcfg.enabled or self.ai_model is None:
            return

        from .telemetry import FEATURES
        X     = np.array([[r[f] for f in FEATURES] for r in window_rows],
                          dtype=np.float32)
        p_mal = ai_infer(self.ai_model, X)

        for node_id, p, row in zip(
                [r["node_id"] for r in window_rows], p_mal, window_rows):

            crit_score = trust_score_from_criteria(row)
            direct     = row["drop_rate"]
            before     = self.trust.is_quarantined(node_id)

            self.trust.update(node_id, float(p), direct, now,
                              criteria_score=crit_score)

            # Per-drone table update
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

                # §6 fix: pick a healthy neighbour as the reporter
                # (reporter must differ from target so HMAC makes sense)
                aerial_peers = [n for n in self.nodes.values()
                                if n.kind in ("scout", "relay")
                                and n.id != node_id
                                and not self.trust.is_quarantined(n.id)]
                reporter_id = (aerial_peers[0].id
                               if aerial_peers else node_id)   # fallback: self if no peers
                self.trust.issue_alert(reporter_id, node_id, now, aerial_peers)

                # Selective route repair
                self.router.routes = {
                    k: v for k, v in self.router.routes.items()
                    if node_id not in v[1]}
                for other in self.nodes.values():
                    other.neighbors.pop(node_id, None)

                # Quarantined Sybil drags its phantoms out
                if node and node.attack == "sybil":
                    for pid in [q.id for q in self.nodes.values()
                                if q.kind == "phantom"
                                and getattr(q, "owner", None) == node_id]:
                        self.nodes.pop(pid, None)
                        for other in self.nodes.values():
                            other.neighbors.pop(pid, None)

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------

    def run(self) -> dict:
        cfg          = self.cfg
        steps        = int(cfg.sim_time_s / cfg.dt)
        window_steps = int(cfg.window_s / cfg.dt)
        rows: list[dict] = []
        w = 0

        for step in range(steps):
            now = step * cfg.dt

            for n in list(self.nodes.values()):
                if n.kind == "phantom":
                    owner = self.nodes.get(n.owner)
                    if owner:
                        n.pos         = owner.pos + n.offset
                        n.claimed_pos = n.pos.copy()
                else:
                    n.step_kinematics(cfg.dt)
                    if not hasattr(n, "_trace"):
                        n._trace = []
                    if step % 10 == 0:
                        n._trace.append((float(n.pos[0]), float(n.pos[1])))

                if n.attack == "sybil" and now >= self.acfg.start_s:
                    n.hello_dup += self.acfg.sybil_fake_ids
                if n.attack == "drainer":
                    self.attacks.apply_drainer(n, self.nodes, now, cfg.dt)
                n.drain_energy(cfg.dt, self.tcfg.enabled and not n.is_ground)

            self._update_connectivity()
            self._update_nb_energy_slope(cfg.dt)
            self._gen_traffic(now)
            self._retry_pending(now)
            self._process_queues(now)

            if (step + 1) % window_steps == 0:
                self._scan_signals(now)
                wrows = collect_window(
                    [n for n in self.nodes.values() if n.kind != "phantom"],
                    cfg, w, now, self.attack_start)
                self._run_ai_window(wrows, now)
                rows.extend(wrows)
                for n in self.nodes.values():
                    n.reset_window()
                w += 1

            if w > 0 and w % 10 == 0 and (step + 1) % window_steps == 0:
                snap = graph_metrics(self.nodes)
                snap["time"] = now
                self.graph_snapshots.append(snap)

        # §4: count missed lures at end of run
        for n in self.nodes.values():
            if (n.kind in ("fakebeacon",) or n.device_class == "lure"
                    and n.kind != "phantom"):
                if n.id not in self._blocked_signals:
                    self.missed_lures += 1

        self.ctrl_bytes = sum(b for _, b, _ in self.router.ctrl_overhead)
        dead = [n.id for n in self.nodes.values() if n.energy <= 0]
        return self._stats(rows, dead)

    # -----------------------------------------------------------------------
    # Stats
    # -----------------------------------------------------------------------

    def _stats(self, rows, dead) -> dict:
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
        gm_final = graph_metrics(self.nodes)
        total_fakes = sum(1 for n in self.nodes.values()
                          if n.kind == "fakebeacon"
                          or (n.device_class == "lure"
                              and n.kind not in ("phantom", "scout")))
        return {
            "pdr":                 pdr,
            "pdr_overall":         total_del / total_gen if total_gen else 0.0,
            "delay":               delay,
            "generated":           self.generated,
            "delivered":           self.delivered,
            "dropped":             self.drop_count,
            "ctrl_bytes":          self.ctrl_bytes,
            "routing_overhead_ratio": self.ctrl_bytes / max(1, total_gen * 256),
            "energy_remaining":    energy_left,
            "scan_energy_j":       self.scan_energy_j,
            "scan_energy_wasted_j":self.scan_energy_wasted_j,
            "lure_drain_j":        self.lure_drain_j,
            "noise_classified":    len(self._noise_classified),
            "total_scans":         len(self.signal_rows),
            "corrupted_delivered": sum(self.delivered_corrupt.values()),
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
            # §4 signal protection metrics
            "false_blocks":        self.false_blocks,
            "missed_lures":        self.missed_lures,
            "total_fakes":         total_fakes,
            "blocked_signals_count": len(self._blocked_signals),
            # inter-flight caches
            "blocklist":          set(self.trust.blacklisted),
            "noise_map":          set(self._noise_classified),
            "blocked_signals":    set(self._blocked_signals),
        }
