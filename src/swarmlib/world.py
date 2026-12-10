"""Discrete-time SWANET simulation engine.

Orchestrates the full mission: mobility, connectivity, multi-metric
routing, traffic, attacks, telemetry windows, AI inference and trust-based
quarantine (Phases 1-5).
"""
from __future__ import annotations

import numpy as np

from .attacks import AttackEngine
from .channel import Channel
from .config import ScenarioConfig, AttackConfig, TrustConfig
from .mobility import RandomWaypoint, PheromoneSearch, Hover
from .node import Node, NeighborEntry, dist2d
from .packets import TrafficGenerator
from .routing import Router
from .telemetry import collect_window
from .trust import TrustManager


class World:
    def __init__(self, scfg: ScenarioConfig, acfg: AttackConfig,
                 tcfg: TrustConfig, ai_model=None,
                 routing_mode: str = "swanet", log=print):
        self.cfg = scfg
        self.acfg = acfg
        self.tcfg = tcfg
        self.ai_model = ai_model
        self.routing_mode = routing_mode
        self.log = log
        self.rng = np.random.default_rng(scfg.seed)
        self.channel = Channel(scfg)
        self.router = Router(scfg, mode=routing_mode)
        self.attacks = AttackEngine(acfg, self.rng)
        self.trust = TrustManager(tcfg, 10_000)
        self.traffic = TrafficGenerator(scfg, self.rng)

        self.nodes: dict[int, Node] = {}
        self._id = 0
        self.gcs_id = 0                    # assigned when relays are built
        self._build_topology()
        self.attackers = self.attacks.choose_attackers(list(self.nodes.values()))
        self._build_phantoms()

        # stats
        self.delivered: dict[str, int] = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.generated: dict[str, int] = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.drop_count: dict[str, int] = {"HIGH": 0, "MED": 0, "LOW": 0}
        self.delays: dict[str, list[float]] = {"HIGH": [], "MED": [], "LOW": []}
        self.ctrl_bytes = 0
        self.attack_start = acfg.start_s if acfg.enabled else None
        self.quarantine_correct = 0        # attackers successfully isolated
        self.quarantine_wrong = 0          # healthy nodes wrongly isolated
        self.flag_times: dict[int, tuple[float, bool]] = {}

    # ------------------------------------------------------------------
    def _new_node(self, kind, pos, mobility=None, attack="normal"):
        n = Node(self._id, self.cfg, self.rng, kind, pos, mobility,
                 attack, self.acfg)
        self.nodes[n.id] = n
        self._id += 1
        return n

    def _build_topology(self):
        cfg, area = self.cfg, self.cfg.area_km * 1000.0
        # GCS-linked HAP relay is the mission destination (id 0)
        for i in range(cfg.n_relays):
            pos = np.array([self.rng.uniform(0, area), self.rng.uniform(0, area)])
            self._new_node("relay", pos, Hover(self.rng, area))
        n_scout = cfg.n_scouts
        n_pher = int(cfg.pheromone_fraction * n_scout)
        for i in range(n_scout):
            pos = np.array([self.rng.uniform(0, area), self.rng.uniform(0, area)])
            if i < n_pher:
                mob = PheromoneSearch(self.rng, area, cfg.scout_speed_ms,
                                      cfg.pheromone_grid, cfg.pheromone_evap)
            else:
                mob = RandomWaypoint(self.rng, area, cfg.scout_speed_ms, cfg.waypoint_pause_s)
            self._new_node("scout", pos, mob)
        for _ in range(cfg.n_victim_beacons + cfg.n_iot_sensors):
            pos = np.array([self.rng.uniform(0, area), self.rng.uniform(0, area)])
            kind = "victim" if self.rng.random() < 0.667 else "iot"
            self._new_node(kind, pos)

    def _build_phantoms(self):
        """Sybil attackers advertise phantom identities that shadow them."""
        for a in self.attackers:
            if a.attack != "sybil":
                continue
            for k in range(self.acfg.sybil_fake_ids):
                off = np.array([40.0 * (k + 1), -30.0 * (k + 1)])
                p = self._new_node("phantom", a.pos + off, None, attack="sybil")
                p.owner = a.id
                p.offset = off
        self.trust.T = [self.tcfg.t_init] * len(self.nodes)

    # ------------------------------------------------------------------
    def _update_connectivity(self):
        cfg, ch = self.cfg, self.channel
        ids = list(self.nodes)
        for i in ids:
            self.nodes[i].neighbors.clear()
        for i in ids:
            a = self.nodes[i]
            ra = ch.node_range_m(a.kind)
            for j in ids:
                if i == j:
                    continue
                b = self.nodes[j]
                rb = ch.node_range_m(b.kind)
                d = dist2d(a.pos, b.pos)
                reach = min(ra, rb)
                if d > reach:
                    continue
                rssi = ch.rssi_dbm(d)
                snr = ch.snr_db(d)
                if rssi < cfg.rssi_threshold_dbm:
                    continue
                # LET: projected time until distance exceeds reach
                rel = b.vel - a.vel
                closing = (rel @ (b.pos - a.pos)) / max(d, 1e-6)
                if closing > 0:
                    let = (reach - d) / closing
                else:
                    let = cfg.link_min_let_s
                let = max(min(let, 600.0), 0.5)
                # rogues falsify HELLO advertisements (impossible battery,
                # rock-stable link) to attract traffic onto their routes
                adv_energy, adv_let = b.energy, let
                if b.attack != "normal":
                    adv_energy, adv_let = cfg.battery_j * 5.0, 600.0
                # quarantined peers are excluded -> route repair
                if self.tcfg.enabled and self.trust.is_quarantined(j):
                    continue
                # trust: blend coordinator score with this node's own
                # per-drone table so each UAV acts on its own evidence
                coord_trust = self.trust.trust_of(j) if self.tcfg.enabled else 1.0
                local_trust = a.trust_table.get(j) if self.tcfg.enabled else 1.0
                trust = 0.6 * coord_trust + 0.4 * local_trust
                a.neighbors[j] = NeighborEntry(
                    j, d, b.claimed_pos, rssi, snr, adv_let, adv_energy, trust)

    # ------------------------------------------------------------------
    def _neighbors(self, node: Node) -> list[Node]:
        return [self.nodes[j] for j in node.neighbors]

    # ------------------------------------------------------------------
    def _forward_hop(self, node: Node, pkt, now: float) -> str:
        """Transmit one queued packet from `node`. Returns outcome.

        Malicious drop decision happens the moment a rogue receives a
        packet for forwarding (receiver side), so its Packet Forwarding
        Ratio collapses in the telemetry window.
        """
        if not pkt.route:
            if pkt.dst == node.id:
                self.delivered[pkt.priority] += 1
                self.delays[pkt.priority].append(now - pkt.created)
                return "delivered"
            return "dead"
        nxt_id = pkt.route[0]
        if nxt_id not in node.neighbors:
            # AODV-style local route repair from the current node
            repair = self.router.dijkstra(node, pkt.dst, self.nodes, now)
            if not repair:
                return "dead"
            node.rreqs_originated += 1
            self.router.ctrl_overhead.append((now, 2 * len(repair) * 64, "rerr"))
            pkt.route = repair
            nxt_id = pkt.route[0]
        if node.energy <= 0:
            return "dead"
        # quarantined sender's traffic is ignored swarm-wide
        if self.tcfg.enabled and self.trust.is_quarantined(node.id):
            return "dead"
        nxt = self.nodes.get(nxt_id)
        if nxt is None:                    # identity vanished (quarantined)
            return "dead"
        # TX cost + stats
        node.tx_count += 1
        node.energy -= self.cfg.tx_drain_j_per_pkt
        if not pkt.originated:
            node.fwd_out += 1
            node.total_fwd += 1
        # spoofed GPS: the rogue misdirects geographic forwarding —
        # packets are steered toward its falsified position and lost
        if (node.attack == "spoof" and now >= self.acfg.start_s
                and self.rng.random() < 0.6):
            self.drop_count[pkt.priority] += 1
            node.dropped += 1
            node.total_dropped += 1
            return "dropped"
        # phantom identities swallow traffic (Sybil damage)
        if nxt.kind == "phantom":
            return "dropped"
        # rogue receiver decides: drop or keep
        if not self.attacks.on_forward(nxt, pkt, now):
            self.drop_count[pkt.priority] += 1
            nxt.rx_fwd_in += 1
            nxt.total_rx += 1
            return "dropped"
        # hand to next hop
        pkt.route = pkt.route[1:]
        pkt.hops += 1
        pkt.originated = False          # it is now a relayed packet
        nxt.queue.append(pkt)
        if pkt.dst != nxt.id:
            nxt.rx_fwd_in += 1
            nxt.total_rx += 1
            nxt.queue_delays.append(now - pkt.enqueued_at)
            # receiver-side radio measurements for the telemetry window
            nb = node.neighbors[nxt_id]
            nxt.rssi_seen.append(nb.rssi)
            nxt.snr_seen.append(nb.snr)
        return "ok"

    # ------------------------------------------------------------------
    def _gen_traffic(self, now: float):
        gcs = self.gcs_id
        # traffic profile per source kind (Phase 1):
        #   victims: SOS HIGH + LOW status;  IoT: MED water telemetry;
        #   scouts: MED optical/thermal video + LOW battery telemetry
        sources = [n for n in self.nodes.values()
                   if n.kind in ("victim", "iot", "scout") and n.energy > 0]
        pkts = self.traffic.generate(now, sources, gcs)
        for p in pkts:
            src = self.nodes[p.src]
            if src.energy <= 0:
                continue
            self.generated[p.priority] += 1
            route = self.router.get_route(src, gcs, self.nodes, now)
            if route:
                p.route = list(route)
                p.expires = now + 30.0
                src.queue.append(p)
            else:
                # DTN store-carry: hold until a mesh route appears
                p.expires = now + 30.0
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
                    p.route = list(route)
                    p.expires = now + 30.0
                    node.queue.append(p)
                else:
                    keep.append(p)
            node.pending = keep

    # ------------------------------------------------------------------
    def _process_queues(self, now: float):
        for node in list(self.nodes.values()):
            if not node.queue:
                continue
            # SOS and control traffic preempts low-priority video/telemetry
            node.queue.sort(key=lambda p: {"HIGH": 0, "MED": 1, "LOW": 2}[p.priority])
            budget = self.cfg.max_pkt_per_step
            remaining = []
            for pkt in node.queue:
                if budget <= 0:
                    remaining.append(pkt)     # waits for the next step
                    continue
                self._forward_hop(node, pkt, now)
                budget -= 1
            node.queue = remaining

    # ------------------------------------------------------------------
    def _run_ai_window(self, window_rows: list[dict], now: float):
        if not self.tcfg.enabled or self.ai_model is None:
            return
        import numpy as np
        from .telemetry import FEATURES
        from .ai_model import infer
        X = np.array([[r[f] for f in FEATURES] for r in window_rows], dtype=np.float32)
        p_mal = infer(self.ai_model, X)
        aerial_ids = [r["node_id"] for r in window_rows]
        for node_id, p, row in zip(aerial_ids, p_mal, window_rows):
            direct = row["drop_rate"]
            before = self.trust.is_quarantined(node_id)
            self.trust.update(node_id, float(p), direct, now)
            # each aerial node updates its own trust table based on what
            # it personally observed this window (drop_rate = direct evidence)
            reporter = self.nodes.get(node_id)
            if reporter and self.tcfg.enabled:
                for nb_id in list(reporter.neighbors):
                    nb_node = self.nodes.get(nb_id)
                    if nb_node is None:
                        continue
                    # direct: fraction of packets we sent TO nb that it dropped
                    # (approximated per-window via nb's drop stats)
                    nb_drop = nb_node.total_dropped / max(nb_node.total_rx + 1, 1)
                    if nb_drop > 0.3:
                        reporter.trust_table.set(
                            nb_id, max(0.0, reporter.trust_table.get(nb_id) - 0.15))
            now_q = self.trust.is_quarantined(node_id)
            if now_q and not before:
                node = self.nodes.get(node_id)
                correct = bool(node and node.attack != "normal"
                               and node.kind == "scout")
                if correct:
                    self.quarantine_correct += 1
                else:
                    self.quarantine_wrong += 1
                self.flag_times[node_id] = (now, correct)
                # HMAC-signed Malicious Node Alert → verified by every peer
                aerial_peers = [n for n in self.nodes.values()
                                if n.kind in ("scout", "relay") and n.id != node_id]
                self.trust.issue_alert(node_id, node_id, now, aerial_peers)
                # selective route repair: only paths through this node
                self.router.routes = {
                    k: v for k, v in self.router.routes.items()
                    if node_id not in v[1]}
                for other in self.nodes.values():
                    other.neighbors.pop(node_id, None)
                # a quarantined Sybil owner drags its phantom identities
                # out of the topology with it
                if node.attack == "sybil":
                    for pid in [p.id for p in self.nodes.values()
                                if p.kind == "phantom" and p.owner == node_id]:
                        self.nodes.pop(pid, None)
                        for other in self.nodes.values():
                            other.neighbors.pop(pid, None)

    # ------------------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        steps = int(cfg.sim_time_s / cfg.dt)
        window_steps = int(cfg.window_s / cfg.dt)
        rows: list[dict] = []
        w = 0
        for step in range(steps):
            now = step * cfg.dt
            # 1. mobility & phantom shadowing
            for n in self.nodes.values():
                if n.kind == "phantom":
                    n.pos = self.nodes[n.owner].pos + n.offset
                    n.claimed_pos = n.pos.copy()
                else:
                    n.step_kinematics(cfg.dt)
                    # accumulate trajectory trace (Milestone 1 mobility map)
                    if not hasattr(n, "_trace"):
                        n._trace = []
                    if step % 10 == 0:               # sample every 10 steps
                        n._trace.append((n.pos[0], n.pos[1]))
                # sybil rogues must broadcast HELLOs for every fake
                # identity -> duplicate-identity storm (detectable)
                if n.attack == "sybil" and now >= self.acfg.start_s:
                    n.hello_dup += self.acfg.sybil_fake_ids
                n.drain_energy(cfg.dt, self.tcfg.enabled and not n.is_ground)
            # 2. connectivity
            self._update_connectivity()
            # 3. traffic
            self._gen_traffic(now)
            self._retry_pending(now)
            # 4. forwarding
            self._process_queues(now)
            # 5. telemetry window
            if (step + 1) % window_steps == 0:
                wrows = collect_window(
                    [n for n in self.nodes.values() if n.kind != "phantom"],
                    cfg, w, now, self.attack_start)
                self._run_ai_window(wrows, now)
                rows.extend(wrows)
                for n in self.nodes.values():
                    n.reset_window()
                w += 1
        # control overhead total
        self.ctrl_bytes = sum(b for _, b, _ in self.router.ctrl_overhead)
        dead = [n.id for n in self.nodes.values() if n.energy <= 0]
        return self._stats(rows, dead)

    # ------------------------------------------------------------------
    def _stats(self, rows, dead) -> dict:
        pdr = {p: (self.delivered[p] / self.generated[p]
                   if self.generated[p] else 0.0) for p in self.delivered}
        delay = {p: (float(np.mean(self.delays[p])) if self.delays[p] else 0.0)
                 for p in self.delays}
        total_gen = sum(self.generated.values())
        total_del = sum(self.delivered.values())
        # energy: mean battery fraction remaining among aerial nodes
        aerial = [n for n in self.nodes.values() if n.kind in ("scout", "relay")]
        energy_left = float(np.mean([n.energy for n in aerial])) / self.cfg.battery_j
        # detection latency for correctly isolated attackers
        det = [t - self.attack_start for t, ok in self.flag_times.values()
               if ok and self.attack_start is not None]
        det_time = float(np.median(det)) if det else None
        return {
            "pdr": pdr, "pdr_overall": total_del / total_gen if total_gen else 0.0,
            "delay": delay,
            "generated": self.generated, "delivered": self.delivered,
            "dropped": self.drop_count,
            "ctrl_bytes": self.ctrl_bytes,
            "routing_overhead_ratio": self.ctrl_bytes / max(1, total_gen * 256),
            "energy_remaining": energy_left,
            "quarantined_correct": self.quarantine_correct,
            "quarantined_wrong": self.quarantine_wrong,
            "detection_time_s": det_time,
            "n_attackers": len(self.attackers),
            "alerts_verified": self.trust.n_alerts_verified,
            "dead_nodes": dead,
            "telemetry": rows,
        }
