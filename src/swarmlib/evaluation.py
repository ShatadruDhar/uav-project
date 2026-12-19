"""Phase 6: comparative evaluation and stress testing.

Three comparison modes (Phase 6 requirement):
  1. AODV-baseline   – plain hop-count routing, no AI, no trust
  2. SWANET-unsecured – multi-metric routing (energy/LET/queue), no AI
  3. SWANET-secured  – multi-metric routing + AI + per-drone trust + HMAC alerts

Plots:
  benchmark.png          – PDR, delay, detection latency, energy (4-panel)
  throughput_energy.png  – throughput & battery bar charts (Milestone 5)
  routing_comparison.png – AODV vs SWANET vs Secured (Phase 6 requirement A)
"""
from __future__ import annotations

import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ScenarioConfig, AttackConfig, TrustConfig
from .routing import Router
from .world import World

ATTACK_FRACTIONS = [0.0, 0.10, 0.20, 0.25, 0.30]


# ---------------------------------------------------------------------------
# Single-run helper
# ---------------------------------------------------------------------------

def run_experiment(scfg, acfg, tcfg, ai_model=None,
                   routing_mode: str = "coupled", log=print) -> dict:
    w = World(scfg, acfg, tcfg, ai_model=ai_model,
              routing_mode=routing_mode, log=log)
    return w.run()


# ---------------------------------------------------------------------------
# Full benchmark (Gap A: three-way comparison)
# ---------------------------------------------------------------------------

def benchmark(scfg: ScenarioConfig, model, out_dir: str = "plots",
              log=print) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    t_on  = TrustConfig(enabled=True)
    t_off = TrustConfig(enabled=False)
    results = {"secured": {}, "swanet": {}, "aodv": {}}

    for frac in ATTACK_FRACTIONS:
        atk = AttackConfig(enabled=frac > 0, fraction=frac)
        for mode_key, tcfg, mdl, rmode in (
            ("secured", t_on,  model, "coupled"),
            ("swanet",  t_off, None,  "coupled"),
            ("aodv",    t_off, None,  "aodv"),
        ):
            stats = run_experiment(copy.deepcopy(scfg), atk, tcfg,
                                   ai_model=mdl, routing_mode=rmode, log=log)
            results[mode_key][frac] = stats
            log(f"[{mode_key:8s} {rmode:6s} att={frac:.0%}] "
                f"PDR_HIGH={stats['pdr']['HIGH']:.3f} "
                f"PDR_all={stats['pdr_overall']:.3f} "
                f"delay={stats['delay']['HIGH']:.2f}s "
                f"det={stats['detection_time_s']} "
                f"E={stats['energy_remaining']:.3f}")

    # AI energy overhead (clean runs)
    clean_sec = run_experiment(copy.deepcopy(scfg), AttackConfig(enabled=False),
                               t_on,  model, "swanet", log)
    clean_uns = run_experiment(copy.deepcopy(scfg), AttackConfig(enabled=False),
                               t_off, None,  "swanet", log)
    consumed_s = 1.0 - clean_sec["energy_remaining"]
    consumed_u = 1.0 - clean_uns["energy_remaining"]
    ai_overhead_pct = max(0.0, 100.0 * (consumed_s - consumed_u)
                          / max(consumed_u, 1e-9))
    results["ai_energy_overhead_pct"] = ai_overhead_pct
    results["clean"] = clean_uns

    _plots(results, out_dir)
    return results


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plots(results: dict, out_dir: str):
    fr  = ATTACK_FRACTIONS
    x   = [f * 100 for f in fr]

    # ---- Panel 1: 4-panel benchmark --------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("AI-Secured SWANET vs Baselines — Flood-Zone Attack Stress Test")

    # PDR HIGH (SOS)
    ax = axes[0][0]
    ax.plot(x, [results["secured"][f]["pdr"]["HIGH"] for f in fr],
            "o-", label="AI-secured SWANET", color="tab:green")
    ax.plot(x, [results["swanet"][f]["pdr"]["HIGH"] for f in fr],
            "s--", label="SWANET (unsecured)", color="tab:orange")
    ax.plot(x, [results["aodv"][f]["pdr"]["HIGH"] for f in fr],
            "^:", label="AODV baseline", color="tab:red")
    ax.axhline(0.85, ls=":", color="gray", label="target >85%")
    ax.set_xlabel("malicious UAVs (%)")
    ax.set_ylabel("PDR — victim SOS stream")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    ax.set_title("SOS Packet Delivery Ratio"); ax.grid(alpha=0.3)

    # PDR overall
    ax = axes[0][1]
    ax.plot(x, [results["secured"][f]["pdr_overall"] for f in fr],
            "o-", color="tab:green", label="AI-secured")
    ax.plot(x, [results["swanet"][f]["pdr_overall"] for f in fr],
            "s--", color="tab:orange", label="SWANET")
    ax.plot(x, [results["aodv"][f]["pdr_overall"] for f in fr],
            "^:", color="tab:red", label="AODV")
    ax.set_xlabel("malicious UAVs (%)")
    ax.set_ylabel("PDR (all traffic)")
    ax.legend(fontsize=8)
    ax.set_title("Overall Packet Delivery Ratio"); ax.grid(alpha=0.3)

    # E2E delay
    ax = axes[1][0]
    ax.plot(x, [results["secured"][f]["delay"]["HIGH"] for f in fr],
            "o-", color="tab:green", label="AI-secured")
    ax.plot(x, [results["swanet"][f]["delay"]["HIGH"] for f in fr],
            "s--", color="tab:orange", label="SWANET")
    ax.plot(x, [results["aodv"][f]["delay"]["HIGH"] for f in fr],
            "^:", color="tab:red", label="AODV")
    ax.set_xlabel("malicious UAVs (%)")
    ax.set_ylabel("E2E delay (s)")
    ax.legend(fontsize=8)
    ax.set_title("End-to-End Delay — SOS stream"); ax.grid(alpha=0.3)

    # Detection + energy overhead
    ax = axes[1][1]
    det = [results["secured"][f]["detection_time_s"] for f in fr]
    ax.plot(x, det, "d-", color="tab:blue", label="detection time (s)")
    ax.set_xlabel("malicious UAVs (%)")
    ax.set_ylabel("median detection time (s)")
    ax.set_title(f"Rogue isolation latency | AI energy overhead: "
                 f"{results['ai_energy_overhead_pct']:.1f}%")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "benchmark.png"), dpi=150)
    plt.close(fig)

    # ---- Panel 2: throughput + energy ------------------------------
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4))
    sim_s = 300
    for mode, label, col in (("secured", "AI-secured", "tab:green"),
                              ("swanet",  "SWANET",     "tab:orange"),
                              ("aodv",    "AODV",       "tab:red")):
        offsets = {"secured": -3, "swanet": 0, "aodv": 3}
        thr = [sum(results[mode][f]["delivered"].values()) / sim_s for f in fr]
        enr = [results[mode][f]["energy_remaining"] for f in fr]
        xs  = [xi + offsets[mode] for xi in x]
        axes2[0].bar(xs, thr, width=3, label=label, color=col, alpha=0.85)
        axes2[1].bar(xs, enr, width=3, label=label, color=col, alpha=0.85)

    axes2[0].set_xlabel("malicious UAVs (%)")
    axes2[0].set_ylabel("throughput (pkt/s)")
    axes2[0].set_title("Rescue-mission throughput")
    axes2[0].legend(fontsize=8); axes2[0].grid(alpha=0.3, axis="y")

    axes2[1].set_xlabel("malicious UAVs (%)")
    axes2[1].set_ylabel("mean battery fraction remaining")
    axes2[1].set_title(f"Battery — AI overhead: "
                       f"{results['ai_energy_overhead_pct']:.1f}%")
    axes2[1].legend(fontsize=8); axes2[1].grid(alpha=0.3, axis="y")

    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "throughput_energy.png"), dpi=150)
    plt.close(fig2)

    # ---- Panel 3: routing comparison (Phase 6 / Gap A) -------------
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    ax3.plot(x, [results["secured"][f]["pdr"]["HIGH"] for f in fr],
             "o-", label="AI-secured SWANET", color="tab:green", lw=2)
    ax3.plot(x, [results["swanet"][f]["pdr"]["HIGH"] for f in fr],
             "s--", label="SWANET multi-metric (no AI)", color="tab:orange", lw=2)
    ax3.plot(x, [results["aodv"][f]["pdr"]["HIGH"] for f in fr],
             "^:", label="AODV hop-count baseline", color="tab:red", lw=2)
    ax3.fill_between(x,
                     [results["secured"][f]["pdr"]["HIGH"] for f in fr],
                     [results["aodv"][f]["pdr"]["HIGH"] for f in fr],
                     alpha=0.12, color="tab:green",
                     label="AI-secured gain over AODV")
    ax3.axhline(0.85, ls=":", color="gray", lw=1.2, label="target 85%")
    ax3.set_xlabel("malicious UAVs (%)")
    ax3.set_ylabel("SOS PDR")
    ax3.set_ylim(0, 1.05)
    ax3.set_title("AODV hop-count vs SWANET multi-metric vs AI-secured SWANET")
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, "routing_comparison.png"), dpi=150)
    plt.close(fig3)

    print(f"plots saved -> {out_dir}/")
