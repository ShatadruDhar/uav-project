"""Phase 3 telemetry: flow/kinematic feature extraction over sliding
windows and labeled dataset export.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .node import Node

FEATURES = [
    "pfr",              # packet forwarding ratio (cumulative, straddle-proof)
    "drop_rate",        # malicious-looking drop rate (cumulative)
    "rreq_rate",        # RREQs originated per window
    "ctrl_overhead",    # control packets relayed (route churn)
    "hello_dup",        # duplicate-identity HELLOs (Sybil signature)
    "rssi_mean",
    "snr_mean",
    "pos_consistency",  # |claimed position - true position| inconsistency
    "neighbor_count",
    "queue_delay_mean",
    "energy",
    "tx_rate",
    "nb_energy_slope",  # neighbour battery drain rate (drainer signature)
    "integrity_flags",  # MITM-corrupted packets traced to this hop
    "lure_flags",       # spoofed survivor lures traced to this node
]

LABEL = "label"       # normal | blackhole | grayhole | sybil | spoof | drainer | hijacker
META  = ["node_id", "window", "time", "kind"]


def node_window_features(n: Node, dt: float, window_steps: int,
                         attack_start: float | None = None,
                         t: float = 0.0) -> dict | None:
    """One feature row for one node for one telemetry window."""
    if n.is_ground:
        return None

    active = (attack_start is not None
              and n.attack != "normal"
              and t >= attack_start)

    # Evidence gate: only windows where the attack actually manifests are
    # labeled malicious — an idle rogue is indistinguishable by design.
    if active:
        if n.attack in ("blackhole", "grayhole"):
            evidence = n.total_rx >= 2
        elif n.attack in ("sybil", "drainer", "hijacker"):
            evidence = True           # always active once started
        else:                         # spoof
            motion = float(np.hypot(n.claimed_pos[0] - n.pos[0],
                                    n.claimed_pos[1] - n.pos[1]))
            evidence = motion > 10.0
    else:
        evidence = False

    label = n.attack if evidence else "normal"

    # Cumulative forwarding ratios: in-flight packets straddle window
    # boundaries, so per-window ratios smear healthy nodes into apparent
    # droppers; run-totals are straddle-proof.
    pfr       = (n.total_fwd + 1) / (n.total_rx + 1)
    drop_rate = n.total_dropped / (n.total_rx + 1)

    # Claimed-vs-true position consistency (spoof signature)
    motion = float(np.hypot(n.claimed_pos[0] - n.pos[0],
                            n.claimed_pos[1] - n.pos[1]))
    speed = float(np.linalg.norm(n.vel))
    pos_consistency = float(np.clip(motion / 100.0 - speed * dt / 100.0, 0, 5))

    return {
        "pfr":               float(pfr),
        "drop_rate":         float(drop_rate),
        "rreq_rate":         float(n.rreqs_originated),
        "ctrl_overhead":     float(n.ctrl_pkts),
        "hello_dup":         float(n.hello_dup),
        "rssi_mean":         float(np.mean(n.rssi_seen)) if n.rssi_seen else -100.0,
        "snr_mean":          float(np.mean(n.snr_seen))  if n.snr_seen  else 0.0,
        "pos_consistency":   pos_consistency,
        "neighbor_count":    float(len(n.neighbors)),
        "queue_delay_mean":  float(np.mean(n.queue_delays)) if n.queue_delays else 0.0,
        "energy":            n.energy / n.cfg.battery_j,
        "tx_rate":           float(n.tx_count) / window_steps,
        "nb_energy_slope":   float(n.nb_energy_slope),
        "integrity_flags":   float(n.total_integrity),
        "lure_flags":        float(n.total_lure),
        LABEL:               label,
        "node_id":           n.id,
        "kind":              n.kind,
    }


def collect_window(nodes: list[Node], cfg, window_idx: int, t: float,
                   attack_start: float | None = None) -> list[dict]:
    rows = []
    for n in nodes:
        row = node_window_features(n, cfg.dt, int(cfg.window_s / cfg.dt),
                                   attack_start, t)
        if row is not None:
            row["window"] = window_idx
            row["time"]   = t
            rows.append(row)
    return rows


def to_dataframe(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    has_run = "run" in df.columns
    cols = (["node_id", "window", "time", "kind", "run"] + FEATURES + [LABEL]
            if has_run
            else META + FEATURES + [LABEL])
    sub = [c for c in cols if c in df.columns]
    return df[sub].drop_duplicates(
        subset=["node_id", "window", "run"] if has_run else ["node_id", "window"]
    )
