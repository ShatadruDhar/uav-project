"""Phase 3 telemetry: flow/kinematic feature extraction over sliding
windows and labeled dataset export.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .node import Node

FEATURES = [
    "pfr",            # packet forwarding ratio (cumulative)
    "drop_rate",      # malicious-looking drop rate (cumulative)
    "rreq_rate",      # RREQs originated per window
    "ctrl_overhead",  # control packets relayed (route churn)
    "hello_dup",       # duplicate-identity HELLOs (Sybil signature)
    "rssi_mean",
    "snr_mean",
    "pos_consistency",  # |claimed motion - velocity| inconsistency
    "neighbor_count",
    "queue_delay_mean",
    "energy",
    "tx_rate",
]

LABEL = "label"          # normal | blackhole | grayhole | sybil | spoof
META = ["node_id", "window", "time", "kind"]


def node_window_features(n: Node, dt: float, window_steps: int,
                         attack_start: float | None = None,
                         t: float = 0.0) -> dict | None:
    """One feature row for one node for one telemetry window."""
    if n.is_ground:
        return None
    active = (attack_start is not None and n.attack != "normal"
              and t >= attack_start)
    # evidence gate: only windows where the attack actually manifests
    # are labeled malicious (an idle rogue is indistinguishable by design)
    if active:
        if n.attack in ("blackhole", "grayhole"):
            evidence = n.total_rx >= 2     # traffic transits the rogue
        elif n.attack == "sybil":
            evidence = True               # HELLO storm is always active
        else:                            # spoof
            motion = float(np.hypot(n.claimed_pos[0] - n.pos[0],
                                    n.claimed_pos[1] - n.pos[1]))
            evidence = motion > 10.0
    else:
        evidence = False
    label = n.attack if evidence else "normal"
    # cumulative forwarding ratios: in-flight packets straddle window
    # boundaries, so per-window ratios would smear healthy nodes into
    # apparent droppers; run-totals are straddle-proof
    pfr = (n.total_fwd + 1) / (n.total_rx + 1)
    drop_rate = n.total_dropped / (n.total_rx + 1)

    # claimed-vs-kinematic consistency: a spoofed position teleports while
    # the true velocity is bounded
    motion = np.hypot(n.claimed_pos[0] - n.pos[0], n.claimed_pos[1] - n.pos[1])
    speed = float(np.linalg.norm(n.vel))
    # real motion in one step vs claimed offset: normalize to 0..1
    pos_consistency = float(np.clip(motion / 100.0 - speed * dt / 100.0, 0, 5))

    return {
        "pfr": float(pfr),
        "drop_rate": float(drop_rate),
        "rreq_rate": float(n.rreqs_originated),
        "ctrl_overhead": float(n.ctrl_pkts),
        "hello_dup": float(n.hello_dup),
        "rssi_mean": float(np.mean(n.rssi_seen)) if n.rssi_seen else -100.0,
        "snr_mean": float(np.mean(n.snr_seen)) if n.snr_seen else 0.0,
        "pos_consistency": pos_consistency,
        "neighbor_count": float(len(n.neighbors)),
        "queue_delay_mean": float(np.mean(n.queue_delays)) if n.queue_delays else 0.0,
        "energy": n.energy / n.cfg.battery_j,
        "tx_rate": float(n.tx_count) / window_steps,
        "label": label,
        "node_id": n.id,
        "kind": n.kind,
    }


def collect_window(nodes: list[Node], cfg, window_idx: int, t: float,
                   attack_start: float | None = None) -> list[dict]:
    rows = []
    for n in nodes:
        row = node_window_features(n, cfg.dt, int(cfg.window_s / cfg.dt),
                                   attack_start, t)
        if row is not None:
            row["window"] = window_idx
            row["time"] = t
            rows.append(row)
    return rows


def to_dataframe(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    cols = (["node_id", "window", "time", "kind", "run"] + FEATURES + [LABEL]
            if "run" in df.columns
            else META + FEATURES + [LABEL])
    return df[cols].drop_duplicates(subset=["node_id", "window", "run"]
                                    if "run" in df.columns
                                    else ["node_id", "window"])
