"""Phase 6: comparative evaluation and stress testing.

Benchmarks the AI-secured SWANET protocol against the unsecured baseline
under identical flood-attack scenarios and produces the deliverable plots:
PDR, end-to-end delay, detection time, and energy overhead.
"""
from __future__ import annotations

import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import ScenarioConfig, AttackConfig, TrustConfig
from .world import World

ATTACK_FRACTIONS = [0.0, 0.10, 0.20, 0.25, 0.30]


def run_experiment(scfg, acfg, tcfg, ai_model=None, log=print) -> dict:
    w = World(scfg, acfg, tcfg, ai_model=ai_model, log=log)
    return w.run()


def benchmark(scfg: ScenarioConfig, model, out_dir="plots", log=print) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    t_sec = TrustConfig(enabled=True)
    t_off = TrustConfig(enabled=False)
    results = {"secured": {}, "unsecured": {}}
    for frac in ATTACK_FRACTIONS:
        atk_on = AttackConfig(enabled=frac > 0, fraction=frac)
        atk_off = AttackConfig(enabled=False)
        # identical attack scenario for both defense modes
        for mode, tcfg, mdl, acfg in (
            ("secured", t_sec, model, atk_on),
            ("unsecured", t_off, None, atk_on),
        ):
            s = copy.deepcopy(scfg)
            stats = run_experiment(s, acfg, tcfg, ai_model=mdl, log=log)
            results[mode][frac] = stats
            log(f"[{mode:9s} attackers={frac:.0%}] PDR_HIGH="
                f"{stats['pdr']['HIGH']:.3f} PDR_all={stats['pdr_overall']:.3f} "
                f"delay_HIGH={stats['delay']['HIGH']:.2f}s "
                f"det={stats['detection_time_s']} "
                f"E_left={stats['energy_remaining']:.3f}")
    # clean-run energy overhead of the onboard AI (0% attackers)
    clean_sec = run_experiment(copy.deepcopy(scfg), AttackConfig(enabled=False),
                                t_sec, ai_model=model, log=log)
    clean_uns = run_experiment(copy.deepcopy(scfg), AttackConfig(enabled=False),
                               t_off, ai_model=None, log=log)
    # overhead relative to consumed energy (target <5-8%)
    consumed_s = 1.0 - clean_sec["energy_remaining"]
    consumed_u = 1.0 - clean_uns["energy_remaining"]
    ai_energy_overhead_pct = max(0.0, 100.0 * (consumed_s - consumed_u)
                                 / max(consumed_u, 1e-9))
    results["ai_energy_overhead_pct"] = ai_energy_overhead_pct
    results["clean"] = clean_uns
    _plots(results, out_dir)
    return results


def _plots(results: dict, out_dir: str):
    fr = ATTACK_FRACTIONS
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("AI-Secured SWANET vs. Unsecured Baseline under Flood-Zone Attacks")

    # PDR (HIGH-priority SOS packets)
    ax = axes[0][0]
    pdr_s = [results["secured"][f]["pdr"]["HIGH"] for f in fr]
    pdr_u = [results["unsecured"][f]["pdr"]["HIGH"] for f in fr]
    ax.plot([f * 100 for f in fr], pdr_s, "o-", label="AI-secured SWANET", color="tab:green")
    ax.plot([f * 100 for f in fr], pdr_u, "s--", label="Unsecured baseline", color="tab:red")
    ax.axhline(0.85, ls=":", color="gray", label="target >85%")
    ax.set_xlabel("malicious UAVs (%)"); ax.set_ylabel("PDR (SOS / HIGH)")
    ax.set_ylim(0, 1); ax.legend(); ax.set_title("Packet Delivery Ratio — victim SOS stream")
    ax.grid(alpha=0.3)

    # overall PDR
    ax = axes[0][1]
    ax.plot([f * 100 for f in fr], [results["secured"][f]["pdr_overall"] for f in fr],
            "o-", color="tab:green", label="AI-secured")
    ax.plot([f * 100 for f in fr], [results["unsecured"][f]["pdr_overall"] for f in fr],
            "s--", color="tab:red", label="Unsecured")
    ax.set_xlabel("malicious UAVs (%)"); ax.set_ylabel("PDR (all traffic)")
    ax.legend(); ax.set_title("Overall Packet Delivery Ratio"); ax.grid(alpha=0.3)

    # end-to-end delay
    ax = axes[1][0]
    ax.plot([f * 100 for f in fr], [results["secured"][f]["delay"]["HIGH"] for f in fr],
            "o-", color="tab:green", label="AI-secured")
    ax.plot([f * 100 for f in fr], [results["unsecured"][f]["delay"]["HIGH"] for f in fr],
            "s--", color="tab:red", label="Unsecured")
    ax.set_xlabel("malicious UAVs (%)"); ax.set_ylabel("E2E delay (s)")
    ax.legend(); ax.set_title("End-to-End Delay — SOS stream"); ax.grid(alpha=0.3)

    # energy + detection
    ax = axes[1][1]
    det = [results["secured"][f]["detection_time_s"] for f in fr]
    ax.plot([f * 100 for f in fr], det, "d-", color="tab:blue", label="detection time (s)")
    ax.set_xlabel("malicious UAVs (%)"); ax.set_ylabel("time to isolate rogue (s)")
    ax.set_title(f"Threat isolation latency | AI energy overhead: "
                 f"{results['ai_energy_overhead_pct']:.1f}%")
    ax.legend(); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "benchmark.png"), dpi=150)
    # per-attack-type throughput + energy comparison (Milestone 5)
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4))
    thr_s = [sum(results["secured"][f]["delivered"].values()) / 300 for f in fr]
    thr_u = [sum(results["unsecured"][f]["delivered"].values()) / 300 for f in fr]
    x = [f * 100 for f in fr]
    axes2[0].bar([i - 2 for i in x], thr_s, width=4, label="AI-secured", color="tab:green")
    axes2[0].bar([i + 2 for i in x], thr_u, width=4, label="Unsecured", color="tab:red")
    axes2[0].set_xlabel("malicious UAVs (%)"); axes2[0].set_ylabel("throughput (pkt/s)")
    axes2[0].legend(); axes2[0].set_title("Rescue-mission throughput"); axes2[0].grid(alpha=0.3, axis="y")
    ens = [results["secured"][f]["energy_remaining"] for f in fr]
    enu = [results["unsecured"][f]["energy_remaining"] for f in fr]
    axes2[1].bar([i - 2 for i in x], ens, width=4, label="AI-secured", color="tab:green")
    axes2[1].bar([i + 2 for i in x], enu, width=4, label="Unsecured", color="tab:red")
    axes2[1].set_xlabel("malicious UAVs (%)"); axes2[1].set_ylabel("mean battery remaining")
    axes2[1].set_title(f"Energy — onboard AI overhead: "
                      f"{results['ai_energy_overhead_pct']:.1f}%")
    axes2[1].legend(); axes2[1].grid(alpha=0.3, axis="y")
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, "throughput_energy.png"), dpi=150)
    # per-attack-type PDR breakdown for the 25% secured case
    print("plots saved to", out_dir)
