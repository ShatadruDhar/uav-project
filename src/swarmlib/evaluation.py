"""Phase 6: comparative evaluation and stress testing.

Three routing comparison modes:
  1. AODV-baseline    - plain hop-count routing, no AI, no trust
  2. SWANET-unsecured - multi-metric routing, no AI
  3. SWANET-secured   - multi-metric routing + AI + per-drone trust + HMAC alerts

Additional fake-beacon benchmark (todo §7):
  FAKE_BEACON_FRACS: [0, 5, 10, 20]% of ground devices are fake beacons,
  with and without the blocked-signals feature.
"""
from __future__ import annotations

import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ScenarioConfig, AttackConfig, TrustConfig
from .world import World

ATTACK_FRACTIONS  = [0.0, 0.10, 0.20, 0.25, 0.30]
FAKE_BEACON_FRACS = [0.0, 0.05, 0.10, 0.20]


# ---------------------------------------------------------------------------
# Single-run helper
# ---------------------------------------------------------------------------

def run_experiment(scfg, acfg, tcfg, ai_model=None, signal_model=None,
                   routing_mode: str = "coupled", log=print) -> dict:
    w = World(scfg, acfg, tcfg,
              ai_model=ai_model, signal_model=signal_model,
              routing_mode=routing_mode, log=log)
    return w.run()


def _n_ground(scfg: ScenarioConfig) -> int:
    return scfg.n_victim_beacons + scfg.n_iot_sensors + scfg.n_noise_gadgets


# ---------------------------------------------------------------------------
# Main 3-way benchmark
# ---------------------------------------------------------------------------

def benchmark(scfg: ScenarioConfig, model, signal_model=None,
              out_dir: str = "plots", log=print) -> dict:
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
                                   ai_model=mdl, signal_model=signal_model,
                                   routing_mode=rmode, log=log)
            results[mode_key][frac] = stats
            log(f"[{mode_key:8s} {rmode:6s} att={frac:.0%}] "
                f"PDR_HIGH={stats['pdr']['HIGH']:.3f} "
                f"PDR_all={stats['pdr_overall']:.3f} "
                f"delay={stats['delay']['HIGH']:.2f}s "
                f"det={stats['detection_time_s']} "
                f"E={stats['energy_remaining']:.3f}")

    clean_sec = run_experiment(copy.deepcopy(scfg), AttackConfig(enabled=False),
                               t_on,  model, signal_model, "coupled", log)
    clean_uns = run_experiment(copy.deepcopy(scfg), AttackConfig(enabled=False),
                               t_off, None,  None,         "coupled", log)
    consumed_s = 1.0 - clean_sec["energy_remaining"]
    consumed_u = 1.0 - clean_uns["energy_remaining"]
    results["ai_energy_overhead_pct"] = max(
        0.0, 100.0 * (consumed_s - consumed_u) / max(consumed_u, 1e-9))
    results["clean"] = clean_uns
    _plots(results, out_dir)
    return results


# ---------------------------------------------------------------------------
# Fake-beacon benchmark (todo §7)
# ---------------------------------------------------------------------------

def benchmark_fake_beacons(scfg: ScenarioConfig, model, signal_model,
                            out_dir: str = "plots", log=print) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    n_ground = _n_ground(scfg)
    results  = {"with_blocker": {}, "no_blocker": {}}

    for frac in FAKE_BEACON_FRACS:
        n_fakes = int(round(frac * n_ground))
        acfg    = AttackConfig(enabled=True, fraction=0.25,
                               fake_beacon_count=n_fakes)
        for mode_key, sig_mdl in (
            ("with_blocker", signal_model),
            ("no_blocker",   None),
        ):
            stats = run_experiment(
                copy.deepcopy(scfg), acfg, TrustConfig(enabled=True),
                ai_model=model, signal_model=sig_mdl,
                routing_mode="coupled", log=log)
            results[mode_key][frac] = stats
            log(f"[fake={frac:.0%} n={n_fakes} {mode_key}] "
                f"PDR_HIGH={stats['pdr']['HIGH']:.3f}  "
                f"scan_wasted={stats['scan_energy_wasted_j']:.1f}J  "
                f"false_blocks={stats['false_blocks']}  "
                f"missed={stats['missed_lures']}")

    _plot_fake_beacons(results, out_dir)
    return results


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plots(results: dict, out_dir: str):
    fr = ATTACK_FRACTIONS
    x  = [f * 100 for f in fr]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("AI-Secured SWANET vs Baselines — Flood-Zone Attack Stress Test")

    ax = axes[0][0]
    ax.plot(x, [results["secured"][f]["pdr"]["HIGH"] for f in fr],
            "o-", label="AI-secured SWANET", color="tab:green")
    ax.plot(x, [results["swanet"][f]["pdr"]["HIGH"] for f in fr],
            "s--", label="SWANET (unsecured)", color="tab:orange")
    ax.plot(x, [results["aodv"][f]["pdr"]["HIGH"] for f in fr],
            "^:", label="AODV baseline", color="tab:red")
    ax.axhline(0.85, ls=":", color="gray", label="target >85%")
    ax.set_xlabel("malicious UAVs (%)"); ax.set_ylabel("PDR — SOS stream")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    ax.set_title("SOS Packet Delivery Ratio"); ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.plot(x, [results["secured"][f]["pdr_overall"] for f in fr],
            "o-", color="tab:green", label="AI-secured")
    ax.plot(x, [results["swanet"][f]["pdr_overall"] for f in fr],
            "s--", color="tab:orange", label="SWANET")
    ax.plot(x, [results["aodv"][f]["pdr_overall"] for f in fr],
            "^:", color="tab:red", label="AODV")
    ax.set_xlabel("malicious UAVs (%)"); ax.set_ylabel("PDR (all)")
    ax.legend(fontsize=8); ax.set_title("Overall PDR"); ax.grid(alpha=0.3)

    ax = axes[1][0]
    ax.plot(x, [results["secured"][f]["delay"]["HIGH"] for f in fr],
            "o-", color="tab:green", label="AI-secured")
    ax.plot(x, [results["swanet"][f]["delay"]["HIGH"] for f in fr],
            "s--", color="tab:orange", label="SWANET")
    ax.plot(x, [results["aodv"][f]["delay"]["HIGH"] for f in fr],
            "^:", color="tab:red", label="AODV")
    ax.set_xlabel("malicious UAVs (%)"); ax.set_ylabel("E2E delay (s)")
    ax.legend(fontsize=8); ax.set_title("End-to-End Delay — SOS"); ax.grid(alpha=0.3)

    ax = axes[1][1]
    det = [results["secured"][f]["detection_time_s"] for f in fr]
    ax.plot(x, det, "d-", color="tab:blue", label="detection time (s)")
    ax.set_xlabel("malicious UAVs (%)")
    ax.set_ylabel("median detection time (s)")
    ax.set_title(f"Rogue isolation | AI overhead: "
                 f"{results['ai_energy_overhead_pct']:.1f}%")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "benchmark.png"), dpi=150)
    plt.close(fig)

    sim_s = 300
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4))
    for mode, label, col in (("secured", "AI-secured", "tab:green"),
                              ("swanet",  "SWANET",     "tab:orange"),
                              ("aodv",    "AODV",       "tab:red")):
        offsets = {"secured": -3, "swanet": 0, "aodv": 3}
        thr = [sum(results[mode][f]["delivered"].values()) / sim_s for f in fr]
        enr = [results[mode][f]["energy_remaining"] for f in fr]
        xs  = [xi + offsets[mode] for xi in x]
        axes2[0].bar(xs, thr, width=3, label=label, color=col, alpha=0.85)
        axes2[1].bar(xs, enr, width=3, label=label, color=col, alpha=0.85)
    axes2[0].set_xlabel("malicious UAVs (%)"); axes2[0].set_ylabel("throughput (pkt/s)")
    axes2[0].set_title("Rescue-mission throughput")
    axes2[0].legend(fontsize=8); axes2[0].grid(alpha=0.3, axis="y")
    axes2[1].set_xlabel("malicious UAVs (%)")
    axes2[1].set_ylabel("battery remaining")
    axes2[1].set_title(f"Battery — AI overhead: {results['ai_energy_overhead_pct']:.1f}%")
    axes2[1].legend(fontsize=8); axes2[1].grid(alpha=0.3, axis="y")
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "throughput_energy.png"), dpi=150)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(8, 4))
    ax3.plot(x, [results["secured"][f]["pdr"]["HIGH"] for f in fr],
             "o-", label="AI-secured SWANET", color="tab:green", lw=2)
    ax3.plot(x, [results["swanet"][f]["pdr"]["HIGH"] for f in fr],
             "s--", label="SWANET (no AI)", color="tab:orange", lw=2)
    ax3.plot(x, [results["aodv"][f]["pdr"]["HIGH"] for f in fr],
             "^:", label="AODV hop-count", color="tab:red", lw=2)
    ax3.fill_between(x,
                     [results["secured"][f]["pdr"]["HIGH"] for f in fr],
                     [results["aodv"][f]["pdr"]["HIGH"] for f in fr],
                     alpha=0.12, color="tab:green", label="secured gain over AODV")
    ax3.axhline(0.85, ls=":", color="gray", lw=1.2, label="target 85%")
    ax3.set_xlabel("malicious UAVs (%)"); ax3.set_ylabel("SOS PDR")
    ax3.set_ylim(0, 1.05); ax3.legend(fontsize=8)
    ax3.set_title("AODV vs SWANET vs AI-secured routing comparison")
    ax3.grid(alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, "routing_comparison.png"), dpi=150)
    plt.close(fig3)

    print(f"plots saved -> {out_dir}/")


def _plot_fake_beacons(results: dict, out_dir: str):
    fracs = FAKE_BEACON_FRACS
    x     = [f * 100 for f in fracs]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("Fake Ground Beacon Detection -- with vs without signal blocker")

    ax = axes[0][0]
    ax.plot(x, [results["with_blocker"][f]["pdr"]["HIGH"] for f in fracs],
            "o-", color="tab:green", label="with blocker")
    ax.plot(x, [results["no_blocker"][f]["pdr"]["HIGH"] for f in fracs],
            "s--", color="tab:red", label="no blocker")
    ax.set_xlabel("fake beacons (% of ground devices)")
    ax.set_ylabel("SOS PDR"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9); ax.set_title("SOS PDR"); ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.plot(x, [results["with_blocker"][f]["scan_energy_wasted_j"] for f in fracs],
            "o-", color="tab:green", label="wasted (with blocker)")
    ax.plot(x, [results["no_blocker"][f]["scan_energy_j"] for f in fracs],
            "s--", color="tab:red", label="total scan (no blocker)")
    ax.set_xlabel("fake beacons (%)"); ax.set_ylabel("energy (J)")
    ax.set_title("Scan energy wasted on fakes")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1][0]
    ax.plot(x, [results["with_blocker"][f]["false_blocks"] for f in fracs],
            "o-", color="tab:orange", label="false blocks")
    ax.plot(x, [results["with_blocker"][f]["missed_lures"] for f in fracs],
            "s--", color="tab:red", label="missed lures")
    ax.set_xlabel("fake beacons (%)"); ax.set_ylabel("count")
    ax.set_title("Signal classifier errors (honest reporting)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1][1]
    ax.plot(x, [results["with_blocker"][f]["blocked_signals_count"] for f in fracs],
            "o-", color="tab:green", label="devices blocked")
    ax.plot(x, [results["with_blocker"][f]["total_fakes"] for f in fracs],
            "s--", color="tab:gray", label="total fakes present")
    ax.set_xlabel("fake beacons (%)"); ax.set_ylabel("count")
    ax.set_title("Blocked signals vs total fakes")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(out_dir, "fake_beacon_benchmark.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"fake-beacon benchmark plot -> {out}")
