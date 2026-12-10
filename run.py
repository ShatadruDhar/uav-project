"""Project pipeline runner.

    python run.py baseline     # Phase 2: clean SWANET + AODV baseline run
    python run.py map          # Milestone 1: flood-zone mobility map
    python run.py dataset      # Phase 3: attack runs -> labeled CSV dataset
    python run.py train        # Phase 4: train + evaluate edge-AI detector
    python run.py benchmark    # Phase 6: AODV vs SWANET vs Secured + plots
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
from swarmlib.feature_plots import dataset_report, mobility_map
from swarmlib.telemetry import to_dataframe
from swarmlib.world import World

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
PLOTS = os.path.join(ROOT, "plots")
MODEL_PATH = os.path.join(DATA, "detector.joblib")
DATASET_PATH = os.path.join(DATA, "swanet_telemetry.csv")

for d in (DATA, PLOTS):
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Phase helpers
# ---------------------------------------------------------------------------

def phase_baseline(log):
    for rmode in ("swanet", "aodv"):
        s = run_experiment(copy.deepcopy(ScenarioConfig()),
                           AttackConfig(enabled=False),
                           TrustConfig(enabled=False),
                           routing_mode=rmode, log=log)
        log(f"CLEAN BASELINE [{rmode.upper():6s}] "
            f"PDR_HIGH={s['pdr']['HIGH']:.3f} "
            f"PDR_all={s['pdr_overall']:.3f} "
            f"delay={s['delay']['HIGH']:.2f}s "
            f"ctrl={s['ctrl_bytes']}B")
    return s


def phase_map(log):
    """Milestone 1 — generate the flood-zone mobility / topology map."""
    w = World(copy.deepcopy(ScenarioConfig()),
              AttackConfig(enabled=True, fraction=0.25),
              TrustConfig(enabled=False))
    w.run()
    mobility_map(w, out_dir=PLOTS)
    log("mobility map saved.")


def _collect_rows(fractions, log):
    rows = []
    for run_idx, frac in enumerate(fractions):
        acfg = AttackConfig(enabled=True, fraction=frac)
        s = run_experiment(copy.deepcopy(ScenarioConfig()), acfg,
                           TrustConfig(enabled=False),
                           routing_mode="swanet", log=log)
        for r in s["telemetry"]:
            r["node_id"] += run_idx * 1000
            r["run"] = frac
        rows.extend(s["telemetry"])
        log(f"dataset: fraction={frac:.0%} rows+={len(s['telemetry'])} "
            f"PDR_HIGH={s['pdr']['HIGH']:.3f}")
    return rows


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

    # Store both sklearn and ONNX model bytes (session is not picklable)
    bundle = {
        "model":    report["model"],
        "iso":      report["isolation_forest"],
        "onnx_bytes":      report.get("onnx_bytes"),
        "onnx_input_name": report.get("onnx_input_name"),
        "quantized":       report.get("quantized", False),
        "metrics": {k: report[k] for k in
                    ("precision", "recall", "f1", "latency_ms_fp32",
                     "latency_ms_int8", "fpr", "confusion")},
    }
    joblib.dump(bundle, MODEL_PATH)

    quant_note = (
        f"INT8 (ONNX, real)={report['latency_ms_int8']:.3f} ms"
        if report.get("quantized") and report.get("latency_ms_int8") is not None
        else "INT8: skl2onnx not installed — FP32 latency reported only"
    )
    with open(os.path.join(DATA, "model_metrics.txt"), "w") as f:
        f.write(report["report"])
        f.write(f"\nF1={report['f1']:.4f}  precision={report['precision']:.4f}"
                f"  recall={report['recall']:.4f}  FPR={report['fpr']:.4f}\n"
                f"latency FP32={report['latency_ms_fp32']:.3f} ms  |  {quant_note}\n")
    log(f"model saved: {MODEL_PATH}")
    return report


def phase_benchmark(log):
    bundle = joblib.load(MODEL_PATH)
    # Rebuild ONNX session from stored bytes (sessions are not picklable)
    inference_obj = bundle["model"]  # sklearn fallback
    input_name = None
    if bundle.get("quantized") and bundle.get("onnx_bytes"):
        try:
            import onnxruntime as ort
            inference_obj = ort.InferenceSession(
                bundle["onnx_bytes"], providers=["CPUExecutionProvider"])
            input_name = bundle.get("onnx_input_name")
        except Exception as e:
            log(f"Could not rebuild ONNX session ({e}), using sklearn fallback")

    results = benchmark(copy.deepcopy(ScenarioConfig()), inference_obj,
                        out_dir=PLOTS, log=log)
    print("\n=== Phase 6 summary (25% attackers) ===")
    for mode in ("aodv", "swanet", "secured"):
        s = results[mode][0.25]
        q_ok  = s.get("quarantined_correct", 0)
        q_bad = s.get("quarantined_wrong", 0)
        det   = s.get("detection_time_s")
        alerts = s.get("alerts_verified", 0)
        print(f"{mode:8s}  PDR_HIGH={s['pdr']['HIGH']:.3f}  "
              f"delay={s['delay']['HIGH']:.2f}s  "
              f"quarantined={q_ok}/{s.get('n_attackers',0)}  "
              f"wrong={q_bad}  det={det}  "
              f"alerts_verified={alerts}")
    print(f"AI energy overhead: {results['ai_energy_overhead_pct']:.2f}%")
    return results


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "baseline":
        phase_baseline(print)
    elif cmd == "map":
        phase_map(print)
    elif cmd == "dataset":
        phase_dataset(print)
    elif cmd == "train":
        phase_train(print)
    elif cmd == "benchmark":
        phase_benchmark(print)
    elif cmd == "all":
        phase_baseline(print)
        phase_map(print)
        phase_dataset(print)
        phase_train(print)
        phase_benchmark(print)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
