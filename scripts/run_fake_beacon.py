"""Run the fake-beacon benchmark and commit results."""
import sys, os, copy, dataclasses
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import joblib
import matplotlib; matplotlib.use("Agg")

PROJ    = os.path.join(os.path.dirname(__file__), '..')
DATA    = os.path.join(PROJ, 'data')
PLOTS   = os.path.join(PROJ, 'plots')
MODEL   = os.path.join(DATA, 'detector.joblib')
SIG_MOD = os.path.join(DATA, 'signal_classifier.joblib')

def log(msg):
    print(msg.encode('ascii', errors='replace').decode('ascii'), flush=True)

def build_inference_obj(bundle):
    if bundle.get("quantized") and bundle.get("onnx_bytes"):
        try:
            import onnxruntime as ort
            return ort.InferenceSession(bundle["onnx_bytes"],
                                        providers=["CPUExecutionProvider"])
        except Exception as e:
            log(f"ONNX rebuild failed ({e}), using sklearn")
    return bundle["model"]

from swarmlib.config import ScenarioConfig, AttackConfig, TrustConfig
from swarmlib.evaluation import benchmark_fake_beacons

bundle  = joblib.load(MODEL)
mdl     = build_inference_obj(bundle)
sig_mdl = joblib.load(SIG_MOD)

# Use shorter sim for each sub-run
import dataclasses
base = ScenarioConfig()
scfg = dataclasses.replace(base, sim_time_s=base.campaign_sim_time_s)

results = benchmark_fake_beacons(scfg, mdl, sig_mdl, out_dir=PLOTS, log=log)

log("\n=== Fake-beacon benchmark summary ===")
for frac in [0.0, 0.05, 0.10, 0.20]:
    wb = results["with_blocker"].get(frac, {})
    nb = results["no_blocker"].get(frac,   {})
    log(f"fakes={frac:.0%}  "
        f"PDR(with)={wb.get('pdr',{}).get('HIGH',0):.3f}  "
        f"PDR(no)={nb.get('pdr',{}).get('HIGH',0):.3f}  "
        f"false_blocks={wb.get('false_blocks',0)}  "
        f"missed={wb.get('missed_lures',0)}  "
        f"blocked={wb.get('blocked_signals_count',0)}")
log("DONE")
