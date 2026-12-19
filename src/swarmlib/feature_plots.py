"""Visualisation helpers: dataset overview, mobility map, topology snapshot."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from .telemetry import FEATURES


# ---------------------------------------------------------------------------
# Dataset overview
# ---------------------------------------------------------------------------

def dataset_report(df: pd.DataFrame, out_dir: str = "plots") -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    counts = df["label"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    counts.plot.bar(ax=axes[0], color="tab:blue", edgecolor="white")
    axes[0].set_title("Window labels (attack classes)")
    axes[0].set_ylabel("windows")
    axes[0].tick_params(axis="x", rotation=30)

    for lab, sub in df.groupby("label"):
        axes[1].scatter(sub["pfr"], sub["drop_rate"], s=8, alpha=0.5, label=lab)
    axes[1].set_xlabel("packet forwarding ratio (cumulative)")
    axes[1].set_ylabel("drop rate (cumulative)")
    axes[1].legend(fontsize=8)
    axes[1].set_title("Feature separability: PFR vs drop rate")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dataset_overview.png"), dpi=150)
    plt.close(fig)
    return df.groupby("label")[FEATURES].mean().round(3)


# ---------------------------------------------------------------------------
# Milestone 1 — Flood mobility map
# ---------------------------------------------------------------------------

def mobility_map(world, out_dir: str = "plots", n_steps: int = 300):
    """Draw the flood-zone topology: node positions + trajectory traces.

    Call this after World.run() so the trace buffers are populated.
    """
    os.makedirs(out_dir, exist_ok=True)
    area_m = world.cfg.area_km * 1000.0

    fig, ax = plt.subplots(figsize=(8, 8))
    r = world.cfg.zone_radius_km * 1000.0
    ax.set_xlim(-r, r); ax.set_ylim(-r, r)
    ax.set_facecolor("#d0e8f0")
    ax.set_title(f"Flood-Zone Topology — {world.cfg.zone_radius_km:.0f} km radius "
                 f"disaster zone", fontsize=11)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

    # blue flood background patches
    rng_vis = np.random.default_rng(42)
    for _ in range(18):
        cx = rng_vis.uniform(0.05, 0.95) * area_m
        cy = rng_vis.uniform(0.05, 0.95) * area_m
        rx = rng_vis.uniform(50, 300)
        ry = rng_vis.uniform(40, 220)
        ellipse = mpatches.Ellipse((cx, cy), rx * 2, ry * 2,
                                   angle=rng_vis.uniform(0, 180),
                                   facecolor="#6baed6", alpha=0.35)
        ax.add_patch(ellipse)

    # trajectory traces (from trace buffer)
    for n in world.nodes.values():
        if n.kind == "phantom":
            continue
        if hasattr(n, "_trace") and len(n._trace) > 1:
            xs, ys = zip(*n._trace)
            if n.kind == "scout":
                atk = n.attack
                col = ("#e31a1c" if atk != "normal" else "#555555")
                ax.plot(xs, ys, "-", color=col, lw=0.6, alpha=0.5)
            elif n.kind == "relay":
                ax.plot(xs, ys, "^", color="#2ca02c", ms=10, zorder=5)

    # final positions
    kind_style = {
        "scout":   dict(marker="o", s=30, zorder=6),
        "relay":   dict(marker="^", s=80, zorder=7),
        "victim":  dict(marker="*", s=70, zorder=8),
        "iot":     dict(marker="s", s=35, zorder=6),
    }
    kind_color = {
        "scout":  "#555555",
        "relay":  "#2ca02c",
        "victim": "#ff7f0e",
        "iot":    "#9467bd",
    }
    attacker_ids = {n.id for n in world.attackers}

    for kind, style in kind_style.items():
        pts = [(n.pos[0], n.pos[1]) for n in world.nodes.values()
               if n.kind == kind and n.id not in attacker_ids]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, color=kind_color[kind], label=kind.capitalize(),
                       **style)
    # attackers highlighted
    atk_pts = [(n.pos[0], n.pos[1]) for n in world.nodes.values()
               if n.id in attacker_ids]
    if atk_pts:
        xs, ys = zip(*atk_pts)
        ax.scatter(xs, ys, color="#e31a1c", marker="X", s=90, zorder=9,
                   label="Attacker")

    # radio range circles for a sample relay
    relays = [n for n in world.nodes.values() if n.kind == "relay"]
    if relays:
        r0 = relays[0]
        from .channel import Channel
        ch = Channel(world.cfg)
        rng_m = ch.node_range_m("relay")
        circle = mpatches.Circle((r0.pos[0], r0.pos[1]), rng_m,
                                  fill=False, ls="--", lw=1.2,
                                  color="#2ca02c", alpha=0.5,
                                  label=f"Relay radio range ({rng_m:.0f} m)")
        ax.add_patch(circle)

    ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mobility_map.png"), dpi=150)
    plt.close(fig)
    print(f"mobility map saved → {out_dir}/mobility_map.png")
