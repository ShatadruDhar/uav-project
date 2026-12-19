"""Project pipeline runner.

    python run.py baseline     # Phase 2: clean SWANET (coupled) + AODV baseline
    python run.py map          # Milestone 1: flood-zone mobility / topology map
    python run.py dataset      # Phase 3: attack runs -> labeled CSV dataset
    python run.py train        # Phase 4: train detector + signal classifier
    python run.py campaign     # todo: multi-flight blocklist caching demo
    python run.py scalability  # todo: graph-theory + radius scalability analysis
    python run.py benchmark    # Phase 6: AODV vs SWANET vs Secured + plots
    python run.py fake_beacons # todo §7: fake-beacon detection benchmark
    python run.py all          # full pipeline end-to-end
"""
from __future__ import annotations

import copy
import os
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from swarmlib import ai_model
from swarmlib.config import ScenarioConfig, AttackConfig, TrustConfig, AIConfig
from swarmlib.evaluation import (benchmark, benchmark_fake_beacons,
                                 run_experiment, ATTACK_FRACTIONS)
from swarmlib.feature_plots import dataset_report, mobility_map
from swarmlib.signals import (train_signal_classifier, SIGNAL_FEATURES,
                               SIGNAL_LABEL, make_signal_profile, signal_row)
from swarmlib.telemetry import to_dataframe
from swarmlib.world import World

ROOT         = os.path.dirname(os.path.abspath(__file__))
DATA         = os.path.join(ROOT, "data")
PLOTS        = os.path.join(ROOT, "plots")
MODEL_PATH   = os.path.join(DATA, "detector.joblib")
DATASET_PATH = os.path.join(DATA, "swanet_telemetry.csv")
SIGNAL_PATH  = os.path.join(DATA, "signal_dataset.csv")
SIG_MOD_PATH = os.path.join(DATA, "signal_classifier.joblib")

for d in (DATA, PLOTS):
    os.makedirs(d, exist_ok=True)


# ============================================================
# Phase helpers
# ============================================================

def phase_baseline(log):
    for rmode in ("coupled", "aodv"):
        s = run_experiment(copy.deepcopy(ScenarioConfig()),
                           AttackConfig(enabled=False),
                           TrustConfig(enabled=False),
                           routing_mode=rmode, log=log)
        log(f"CLEAN BASELINE [{rmode.upper():7s}] "
            f"PDR_HIGH={s['pdr']['HIGH']:.3f}  "
            f"PDR_all={s['pdr_overall']:.3f}  "
            f"delay={s['delay']['HIGH']:.2f}s  "
            f"ctrl={s['ctrl_bytes']}B  "
            f"graph_λ₂={s['graph'].get('algebraic_connectivity', 0):.3f}")
    return s


def phase_map(log):
    """Milestone 1 — flood-zone mobility map (disk topology, attackers marked)."""
    w = World(copy.deepcopy(ScenarioConfig()),
              AttackConfig(enabled=True, fraction=0.25),
              TrustConfig(enabled=False))
    w.run()
    mobility_map(w, out_dir=PLOTS)
    log("mobility map saved → plots/mobility_map.png")


def _collect_rows(fractions, log):
    """Collect telemetry rows across attack fractions for the drone detector."""
    rows = []
    for run_idx, frac in enumerate(fractions):
        acfg = AttackConfig(enabled=True, fraction=frac)
        s    = run_experiment(copy.deepcopy(ScenarioConfig()), acfg,
                              TrustConfig(enabled=False),
                              routing_mode="coupled", log=log)
        for r in s["telemetry"]:
            r["node_id"] += run_idx * 1000
            r["run"]      = frac
        rows.extend(s["telemetry"])
        log(f"dataset: fraction={frac:.0%}  rows+={len(s['telemetry'])}  "
            f"PDR_HIGH={s['pdr']['HIGH']:.3f}")
    return rows


def _generate_signal_dataset(n_per_class: int = 3000,
                              seed: int = 7) -> pd.DataFrame:
    """Balanced synthetic signal dataset with 3000 samples per class.

    Uses overlapping _PROFILES + Gaussian noise so F1 is honest
    (not inflated by perfectly separable synthetic data).
    """
    rng  = np.random.default_rng(seed)
    rows = []
    for label in ("survivor", "noise", "lure"):
        key = {"noise": "gadget", "lure": "lure"}.get(label, "survivor")
        for _ in range(n_per_class):
            profile = make_signal_profile(key, rng)
            rssi    = float(rng.uniform(-85, -40))
            row     = signal_row(rssi, profile, label, -1, -1, 0.0, rng)
            rows.append(row)
    return pd.DataFrame(rows)


def phase_dataset(log, fractions=ATTACK_FRACTIONS):
    # ---- drone-behaviour telemetry ----
    rows = _collect_rows([f for f in fractions if f > 0], log)
    df   = to_dataframe(rows)
    df.to_csv(DATASET_PATH, index=False)
    table = dataset_report(df, PLOTS)
    print(table)
    log(f"telemetry dataset saved: {DATASET_PATH} ({len(df)} windows)")

    # ---- signal dataset: balanced synthetic (3000 per class) ----
    sdf = _generate_signal_dataset()
    sdf.to_csv(SIGNAL_PATH, index=False)
    log(f"signal dataset saved: {SIGNAL_PATH} ({len(sdf)} rows, 3 classes x 3000)")


def phase_train(log):
    # ---- Drone anomaly detector ----
    df     = pd.read_csv(DATASET_PATH)
    report = ai_model.train(df, AIConfig(), log=log)

    bundle = {
        "model":           report["model"],
        "iso":             report["isolation_forest"],
        "onnx_bytes":      report.get("onnx_bytes"),
        "onnx_input_name": report.get("onnx_input_name"),
        "quantized":       report.get("quantized", False),
        "metrics": {k: report[k] for k in
                    ("precision", "recall", "f1",
                     "latency_ms_fp32", "latency_ms_int8", "fpr", "confusion")},
    }
    joblib.dump(bundle, MODEL_PATH)

    quant = (f"INT8 (ONNX, real)={report['latency_ms_int8']:.3f} ms"
             if report.get("quantized") and report.get("latency_ms_int8")
             else "INT8: skl2onnx not available — FP32 reported only")
    with open(os.path.join(DATA, "model_metrics.txt"), "w") as f:
        f.write(report["report"])
        f.write(f"\nF1={report['f1']:.4f}  prec={report['precision']:.4f}"
                f"  rec={report['recall']:.4f}  FPR={report['fpr']:.4f}\n"
                f"FP32={report['latency_ms_fp32']:.3f} ms  |  {quant}\n")
    log(f"anomaly model saved: {MODEL_PATH}")

    # ---- signal classifier — use the balanced synthetic dataset ----
    if os.path.exists(SIGNAL_PATH):
        sdf = pd.read_csv(SIGNAL_PATH)
        if len(sdf) >= 100 and SIGNAL_LABEL in sdf.columns:
            sig_rep = train_signal_classifier(sdf, log=log)
            joblib.dump(sig_rep["model"], SIG_MOD_PATH)
            log(f"signal classifier saved: {SIG_MOD_PATH}  "
                f"(macro-F1={sig_rep['f1']:.3f}  "
                f"precision={sig_rep['precision']:.3f}  "
                f"recall={sig_rep['recall']:.3f})")
        else:
            log("signal dataset too small to train classifier")
    else:
        log("signal dataset not found — run 'dataset' phase first")

    return report


def phase_campaign(log):
    """Inter-flight blocklist caching — passes blocklist, noise_map,
    AND blocked_signals to each subsequent sortie (todo §2).
    """
    base_cfg = copy.deepcopy(ScenarioConfig())
    import dataclasses
    cfg  = dataclasses.replace(base_cfg, sim_time_s=base_cfg.campaign_sim_time_s)
    acfg = AttackConfig(enabled=True, fraction=0.25, fake_beacon_count=15)
    tcfg = TrustConfig(enabled=True)

    bundle  = joblib.load(MODEL_PATH)
    mdl     = _build_inference_obj(bundle, log)
    sig_mdl = joblib.load(SIG_MOD_PATH) if os.path.exists(SIG_MOD_PATH) else None

    blocklist:       set = set()
    noise_map:       set = set()
    blocked_signals: set = set()
    results = []

    for flight_no in range(1, cfg.n_flights + 1):
        log(f"\n--- Flight {flight_no}/{cfg.n_flights} "
            f"(preseed: {len(blocklist)} blocked drones, "
            f"{len(blocked_signals)} blocked signals) ---")
        w = World(copy.deepcopy(cfg), acfg, tcfg,
                  ai_model=mdl, signal_model=sig_mdl,
                  routing_mode="coupled",
                  preseed_blocklist=blocklist,
                  preseed_noise=noise_map,
                  preseed_blocked_signals=blocked_signals,
                  log=lambda *a: None)
        s = w.run()
        log(f"  Flight {flight_no}: PDR_HIGH={s['pdr']['HIGH']:.3f}  "
            f"new_q={s['quarantined_correct']}  "
            f"cache_hit={w.cached_quarantined}  "
            f"blocked_signals={s['blocked_signals_count']}  "
            f"false_blocks={s['false_blocks']}  "
            f"scan_wasted={s['scan_energy_wasted_j']:.1f}J")
        results.append({
            "flight":           flight_no,
            "pdr_high":         s["pdr"]["HIGH"],
            "quarantined_new":  s["quarantined_correct"],
            "cached_hit":       w.cached_quarantined,
            "noise_classified": s["noise_classified"],
            "scan_energy_j":    s["scan_energy_j"],
            "blocked_signals":  s["blocked_signals_count"],
        })
        blocklist       |= s["blocklist"]
        noise_map       |= s["noise_map"]
        blocked_signals |= s["blocked_signals"]

    _plot_campaign(results, PLOTS)
    log("campaign done -> plots/campaign.png")
    return results


def phase_scalability(log):
    """Graph-theory + scalability analysis (todo requirement).

    Runs the coupled AODV+SWANET protocol at multiple zone radii and
    plots: mean degree, clustering, λ₂, giant-component fraction,
    neighbour overlap, PDR, and E2E delay vs radius.
    """
    import dataclasses
    radii = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]   # km
    records = []
    for r in radii:
        # Use shorter sim for scalability sweep
        base = ScenarioConfig(zone_radius_km=r)
        scfg = dataclasses.replace(base, sim_time_s=base.campaign_sim_time_s)
        s    = run_experiment(copy.deepcopy(scfg),
                              AttackConfig(enabled=False),
                              TrustConfig(enabled=False),
                              routing_mode="coupled", log=lambda *a: None)
        g    = s["graph"]
        rec  = {
            "radius_km":        r,
            "pdr_high":         s["pdr"]["HIGH"],
            "delay":            s["delay"]["HIGH"],
            "mean_degree":      g.get("mean_degree", 0),
            "clustering":       g.get("clustering", 0),
            "lambda2":          max(g.get("algebraic_connectivity", 0), 0),
            "giant_frac":       g.get("giant_frac", 0),
            "neighbor_overlap": g.get("neighbor_overlap", 0),
        }
        records.append(rec)
        log(f"radius={r}km  PDR={rec['pdr_high']:.3f}  "
            f"delay={rec['delay']:.2f}s  "
            f"deg={rec['mean_degree']:.1f}  "
            f"λ₂={rec['lambda2']:.3f}  "
            f"giant={rec['giant_frac']:.2f}  "
            f"overlap={rec['neighbor_overlap']:.2f}")

    _plot_scalability(records, PLOTS)
    log("scalability done → plots/scalability.png")
    return records


def phase_benchmark(log):
    bundle  = joblib.load(MODEL_PATH)
    mdl     = _build_inference_obj(bundle, log)
    sig_mdl = joblib.load(SIG_MOD_PATH) if os.path.exists(SIG_MOD_PATH) else None

    results = benchmark(copy.deepcopy(ScenarioConfig()), mdl, sig_mdl,
                        out_dir=PLOTS, log=log)

    print("\n=== Phase 6 summary (25% attackers) ===")
    for mode in ("aodv", "swanet", "secured"):
        s = results[mode][0.25]
        print(f"{mode:8s}  PDR_HIGH={s['pdr']['HIGH']:.3f}  "
              f"delay={s['delay']['HIGH']:.2f}s  "
              f"q={s.get('quarantined_correct',0)}/{s.get('n_attackers',0)}  "
              f"wrong={s.get('quarantined_wrong',0)}  "
              f"det={s.get('detection_time_s')}  "
              f"alerts={s.get('alerts_verified',0)}")
    print(f"AI energy overhead: {results['ai_energy_overhead_pct']:.2f}%")
    return results


def phase_fake_beacons(log):
    """Fake-beacon detection benchmark (todo §7)."""
    bundle  = joblib.load(MODEL_PATH)
    mdl     = _build_inference_obj(bundle, log)
    sig_mdl = joblib.load(SIG_MOD_PATH) if os.path.exists(SIG_MOD_PATH) else None

    if sig_mdl is None:
        log("ERROR: signal classifier not found — run train first")
        return None

    results = benchmark_fake_beacons(
        copy.deepcopy(ScenarioConfig()), mdl, sig_mdl,
        out_dir=PLOTS, log=log)

    print("\n=== Fake-beacon benchmark summary ===")
    for frac in [0.0, 0.05, 0.10, 0.20]:
        wb = results["with_blocker"].get(frac, {})
        nb = results["no_blocker"].get(frac, {})
        print(f"fakes={frac:.0%}  "
              f"PDR(with)={wb.get('pdr',{}).get('HIGH',0):.3f}  "
              f"PDR(no)={nb.get('pdr',{}).get('HIGH',0):.3f}  "
              f"false_blocks={wb.get('false_blocks',0)}  "
              f"missed={wb.get('missed_lures',0)}")
    return results


# ============================================================
# Plot helpers
# ============================================================

def _plot_campaign(records, out_dir):
    flights = [r["flight"] for r in records]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Inter-Flight Blocklist Caching — Sequential Sorties")

    axes[0].bar(flights, [r["pdr_high"] for r in records], color="tab:green")
    axes[0].set_xlabel("flight #"); axes[0].set_ylabel("SOS PDR")
    axes[0].set_title("PDR per sortie"); axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(flights, [r["quarantined_new"] for r in records],
                label="new quarantined", color="tab:red")
    axes[1].bar(flights, [r["cached_hit"] for r in records],
                bottom=[r["quarantined_new"] for r in records],
                label="cache hit (skipped)", color="tab:orange")
    axes[1].set_xlabel("flight #"); axes[1].set_ylabel("rogues handled")
    axes[1].set_title("Quarantine: new vs cache hit")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y")

    axes[2].plot(flights, [r["scan_energy_j"] for r in records], "o-",
                 color="tab:purple")
    axes[2].set_xlabel("flight #"); axes[2].set_ylabel("scan energy (J)")
    axes[2].set_title("RF scan energy (drops as noise map grows)")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "campaign.png"), dpi=150)
    plt.close(fig)
    print(f"campaign plot saved → {out_dir}/campaign.png")


def _plot_scalability(records, out_dir):
    rx  = [r["radius_km"] for r in records]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("Graph-Theory & Scalability — SWANET over varying zone radius")

    pairs = [
        ("mean_degree",    "Mean node degree",         "tab:blue"),
        ("clustering",     "Clustering coefficient",   "tab:orange"),
        ("lambda2",        "Algebraic connectivity λ₂","tab:green"),
        ("giant_frac",     "Giant component fraction", "tab:red"),
        ("neighbor_overlap","Neighbour-set overlap",   "tab:purple"),
    ]
    for ax, (key, title, col) in zip(axes.flat, pairs):
        ax.plot(rx, [r[key] for r in records], "o-", color=col)
        ax.set_xlabel("zone radius (km)"); ax.set_ylabel(title)
        ax.set_title(title); ax.grid(alpha=0.3)

    # PDR + delay on last axis
    ax = axes.flat[5]
    ax.plot(rx, [r["pdr_high"] for r in records], "o-",
            color="tab:green", label="PDR HIGH")
    ax2 = ax.twinx()
    ax2.plot(rx, [r["delay"] for r in records], "s--",
             color="tab:red", label="delay (s)")
    ax.set_xlabel("zone radius (km)"); ax.set_ylabel("PDR")
    ax2.set_ylabel("E2E delay (s)")
    ax.set_title("PDR & delay vs radius")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "scalability.png"), dpi=150)
    plt.close(fig)
    print(f"scalability plot saved → {out_dir}/scalability.png")


def _build_inference_obj(bundle, log):
    """Rebuild ONNX session from stored bytes, or fall back to sklearn."""
    if bundle.get("quantized") and bundle.get("onnx_bytes"):
        try:
            import onnxruntime as ort
            return ort.InferenceSession(bundle["onnx_bytes"],
                                        providers=["CPUExecutionProvider"])
        except Exception as e:
            log(f"ONNX rebuild failed ({e}), using sklearn fallback")
    return bundle["model"]


# ============================================================
# Main dispatcher
# ============================================================

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    dispatch = {
        "baseline":    lambda: phase_baseline(print),
        "map":         lambda: phase_map(print),
        "dataset":     lambda: phase_dataset(print),
        "train":       lambda: phase_train(print),
        "campaign":    lambda: phase_campaign(print),
        "scalability": lambda: phase_scalability(print),
        "benchmark":   lambda: phase_benchmark(print),
        "fake_beacons":lambda: phase_fake_beacons(print),
        "all": lambda: (
            phase_baseline(print),
            phase_map(print),
            phase_dataset(print),
            phase_train(print),
            phase_campaign(print),
            phase_scalability(print),
            phase_benchmark(print),
            phase_fake_beacons(print),
        ),
    }
    fn = dispatch.get(cmd)
    if fn is None:
        print(__doc__); sys.exit(1)
    fn()


if __name__ == "__main__":
    main()
