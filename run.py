"""Project pipeline runner.

    python run.py baseline     # Phase 2: clean 0%-attacker benchmark run
    python run.py dataset      # Phase 3: attack runs -> labeled CSV dataset
    python run.py train        # Phase 4: train + evaluate edge-AI detector
    python run.py benchmark    # Phase 6: secured vs unsecured stress test + plots
    python run.py all          # full pipeline end-to-end
"""
from __future__ import annotations

import copy
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from swarmlib import ai_model
from swarmlib.config import ScenarioConfig, AttackConfig, TrustConfig, AIConfig
from swarmlib.evaluation import benchmark, run_experiment, ATTACK_FRACTIONS
from swarmlib.feature_plots import dataset_report
from swarmlib.telemetry import to_dataframe

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
PLOTS = os.path.join(ROOT, "plots")
MODEL_PATH = os.path.join(DATA, "detector.joblib")
DATASET_PATH = os.path.join(DATA, "swanet_telemetry.csv")

for d in (DATA, PLOTS):
    os.makedirs(d, exist_ok=True)


def _collect_rows(fractions, log):
    rows = []
    for run, frac in enumerate(fractions):
        acfg = AttackConfig(enabled=True, fraction=frac)
        # unsecured world = pure attack observation for the training data
        s = run_experiment(copy.deepcopy(ScenarioConfig()), acfg,
                           TrustConfig(enabled=False), ai_model=None, log=log)
        # tag each run so identical (node_id, window) pairs across
        # scenarios are not deduplicated away
        for r in s["telemetry"]:
            r["node_id"] += run * 1000
            r["run"] = frac
        rows.extend(s["telemetry"])
        log(f"dataset: fraction={frac:.0%} rows+={len(s['telemetry'])} "
            f"PDR_HIGH={s['pdr']['HIGH']:.3f}")
    return rows


def phase_baseline(log):
    s = run_experiment(copy.deepcopy(ScenarioConfig()),
                       AttackConfig(enabled=False), TrustConfig(enabled=False),
                       log=log)
    log(f"CLEAN BASELINE: PDR_HIGH={s['pdr']['HIGH']:.3f} "
        f"PDR_all={s['pdr_overall']:.3f} delay={s['delay']['HIGH']:.2f}s "
        f"ctrl={s['ctrl_bytes']}B")
    return s


def phase_dataset(log, fractions=ATTACK_FRACTIONS):
    rows = _collect_rows([f for f in fractions if f > 0], log)
    df = to_dataframe(rows)
    df.to_csv(DATASET_PATH, index=False)
    table = dataset_report(df, PLOTS)
    print(table)
    log(f"dataset saved: {DATASET_PATH} ({len(df)} labeled windows)")


def phase_train(log):
    df = pd.read_csv(DATASET_PATH)
    report = ai_model.train(df, AIConfig(), log=log)
    joblib.dump({"model": report["model"], "iso": report["isolation_forest"],
                "metrics": {k: report[k] for k in
                            ("precision", "recall", "f1", "latency_ms_fp32",
                             "latency_ms_int8", "fpr", "confusion")}}, MODEL_PATH)
    with open(os.path.join(DATA, "model_metrics.txt"), "w") as f:
        f.write(report["report"])
        f.write(f"\nF1={report['f1']:.4f} precision={report['precision']:.4f} "
                f"recall={report['recall']:.4f} FPR={report['fpr']:.4f}\n"
                f"latency FP32={report['latency_ms_fp32']:.3f} ms, "
                f"INT8~{report['latency_ms_int8']:.3f} ms\n")
    log(f"model saved: {MODEL_PATH}")
    return report


def phase_benchmark(log):
    bundle = joblib.load(MODEL_PATH)
    results = benchmark(copy.deepcopy(ScenarioConfig()), bundle["model"],
                        out_dir=PLOTS, log=log)
    # summary table
    print("\n=== Phase 6 summary (25% attackers) ===")
    for mode in ("unsecured", "secured"):
        s = results[mode][0.25]
        print(f"{mode:10s} PDR_HIGH={s['pdr']['HIGH']:.3f} "
              f"delay={s['delay']['HIGH']:.2f}s "
              f"quarantined={s['quarantined_correct']}/{s['n_attackers']} "
              f"wrong={s['quarantined_wrong']} det={s['detection_time_s']}")
    print(f"AI energy overhead: {results['ai_energy_overhead_pct']:.2f}%")
    return results


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "baseline":
        phase_baseline(print)
    elif cmd == "dataset":
        phase_dataset(print)
    elif cmd == "train":
        phase_train(print)
    elif cmd == "benchmark":
        phase_benchmark(print)
    elif cmd == "all":
        phase_baseline(print)
        phase_dataset(print)
        phase_train(print)
        phase_benchmark(print)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
