"""Run the multi-flight campaign and scalability analysis, then the benchmark.
Called as a background process to avoid tool-call timeouts.
"""
import sys, os, copy, dataclasses
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swarmlib.config import ScenarioConfig, AttackConfig, TrustConfig
from swarmlib.world import World
from swarmlib.evaluation import run_experiment, benchmark

ROOT    = os.path.dirname(os.path.abspath(__file__))
PROJ    = os.path.join(ROOT, '..')
DATA    = os.path.join(PROJ, 'data')
PLOTS   = os.path.join(PROJ, 'plots')
MODEL   = os.path.join(DATA, 'detector.joblib')
SIG_MOD = os.path.join(DATA, 'signal_classifier.joblib')

def log(msg): print(msg.encode('ascii', errors='replace').decode('ascii'), flush=True)

# ── helpers ────────────────────────────────────────────────────────────────

def build_inference_obj(bundle):
    if bundle.get("quantized") and bundle.get("onnx_bytes"):
        try:
            import onnxruntime as ort
            return ort.InferenceSession(bundle["onnx_bytes"],
                                        providers=["CPUExecutionProvider"])
        except Exception as e:
            log(f"ONNX rebuild failed ({e}), using sklearn")
    return bundle["model"]

# ── 1. Campaign ─────────────────────────────────────────────────────────────

def run_campaign():
    log("\n========== CAMPAIGN ==========")
    base    = ScenarioConfig()
    cfg     = dataclasses.replace(base, sim_time_s=base.campaign_sim_time_s)
    acfg    = AttackConfig(enabled=True, fraction=0.25)
    tcfg    = TrustConfig(enabled=True)
    bundle  = joblib.load(MODEL)
    mdl     = build_inference_obj(bundle)
    sig_mdl = joblib.load(SIG_MOD) if os.path.exists(SIG_MOD) else None

    blocklist: set = set()
    noise_map: set = set()
    records = []

    for fno in range(1, cfg.n_flights + 1):
        log(f"  Flight {fno}/{cfg.n_flights} "
            f"(preseed {len(blocklist)} blocked, {len(noise_map)} noise)")
        w = World(copy.deepcopy(cfg), acfg, tcfg,
                  ai_model=mdl, signal_model=sig_mdl,
                  routing_mode="coupled",
                  preseed_blocklist=blocklist,
                  preseed_noise=noise_map,
                  log=lambda *a: None)
        s = w.run()
        log(f"    PDR_HIGH={s['pdr']['HIGH']:.3f}  "
            f"new_q={s['quarantined_correct']}  "
            f"cache_hit={w.cached_quarantined}  "
            f"noise={s['noise_classified']}  "
            f"scan={s['scan_energy_j']:.1f}J")
        records.append({
            "flight":           fno,
            "pdr_high":         s["pdr"]["HIGH"],
            "quarantined_new":  s["quarantined_correct"],
            "cached_hit":       w.cached_quarantined,
            "noise_classified": s["noise_classified"],
            "scan_energy_j":    s["scan_energy_j"],
        })
        blocklist |= s["blocklist"]
        noise_map |= s["noise_map"]

    # Plot
    flights = [r["flight"] for r in records]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Inter-Flight Blocklist Caching — Sequential Sorties")

    axes[0].bar(flights, [r["pdr_high"] for r in records], color="tab:green")
    axes[0].set_xlabel("flight #"); axes[0].set_ylabel("SOS PDR")
    axes[0].set_ylim(0, 1); axes[0].set_title("PDR per sortie")
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(flights, [r["quarantined_new"] for r in records],
                label="new quarantined", color="tab:red")
    axes[1].bar(flights, [r["cached_hit"] for r in records],
                bottom=[r["quarantined_new"] for r in records],
                label="cache hit", color="tab:orange")
    axes[1].set_xlabel("flight #"); axes[1].set_ylabel("rogues handled")
    axes[1].set_title("Quarantine: new vs cache hit")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y")

    axes[2].plot(flights, [r["scan_energy_j"] for r in records], "o-", color="tab:purple")
    axes[2].set_xlabel("flight #"); axes[2].set_ylabel("scan energy (J)")
    axes[2].set_title("RF scan energy drops as noise map grows")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(PLOTS, "campaign.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    log(f"campaign plot → {out}")
    return records

# ── 2. Scalability ──────────────────────────────────────────────────────────

def run_scalability():
    log("\n========== SCALABILITY ==========")
    radii = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    records = []
    for r in radii:
        base = ScenarioConfig(zone_radius_km=r)
        scfg = dataclasses.replace(base, sim_time_s=base.campaign_sim_time_s)
        s    = run_experiment(copy.deepcopy(scfg),
                              AttackConfig(enabled=False),
                              TrustConfig(enabled=False),
                              routing_mode="coupled",
                              log=lambda *a: None)
        g   = s["graph"]
        rec = {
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
        log(f"  r={r}km  PDR={rec['pdr_high']:.3f}  delay={rec['delay']:.2f}s  "
            f"deg={rec['mean_degree']:.1f}  λ₂={rec['lambda2']:.3f}  "
            f"giant={rec['giant_frac']:.2f}  overlap={rec['neighbor_overlap']:.2f}")

    rx = [r["radius_km"] for r in records]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("Graph Theory & Scalability — SWANET over varying zone radius")
    pairs = [
        ("mean_degree",      "Mean node degree",          "tab:blue"),
        ("clustering",       "Clustering coefficient",    "tab:orange"),
        ("lambda2",          "Algebraic connectivity λ₂", "tab:green"),
        ("giant_frac",       "Giant component fraction",  "tab:red"),
        ("neighbor_overlap", "Neighbour-set overlap",     "tab:purple"),
    ]
    for ax, (key, title, col) in zip(axes.flat, pairs):
        ax.plot(rx, [r[key] for r in records], "o-", color=col)
        ax.set_xlabel("radius (km)"); ax.set_ylabel(title)
        ax.set_title(title); ax.grid(alpha=0.3)

    ax = axes.flat[5]
    ax.plot(rx, [r["pdr_high"] for r in records], "o-",
            color="tab:green", label="PDR HIGH")
    ax2 = ax.twinx()
    ax2.plot(rx, [r["delay"] for r in records], "s--",
             color="tab:red", label="delay (s)")
    ax.set_xlabel("radius (km)"); ax.set_ylabel("PDR"); ax2.set_ylabel("delay (s)")
    ax.set_title("PDR & delay vs radius")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(PLOTS, "scalability.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    log(f"scalability plot → {out}")
    return records

# ── 3. Benchmark ────────────────────────────────────────────────────────────

def run_benchmark():
    log("\n========== BENCHMARK ==========")
    bundle = joblib.load(MODEL)
    mdl    = build_inference_obj(bundle)
    results = benchmark(copy.deepcopy(ScenarioConfig()), mdl,
                        out_dir=PLOTS, log=log)
    log("\n=== Phase 6 summary (25% attackers) ===")
    for mode in ("aodv", "swanet", "secured"):
        s = results[mode][0.25]
        log(f"{mode:8s}  PDR_HIGH={s['pdr']['HIGH']:.3f}  "
            f"delay={s['delay']['HIGH']:.2f}s  "
            f"q={s.get('quarantined_correct',0)}/{s.get('n_attackers',0)}  "
            f"wrong={s.get('quarantined_wrong',0)}  "
            f"det={s.get('detection_time_s')}  "
            f"alerts={s.get('alerts_verified',0)}")
    log(f"AI energy overhead: {results['ai_energy_overhead_pct']:.2f}%")
    return results

# ── main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else "all"
    if task in ("campaign", "all"):  run_campaign()
    if task in ("scalability","all"): run_scalability()
    if task in ("benchmark", "all"): run_benchmark()
    log("\nALL DONE")
