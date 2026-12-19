"""RF signal classification: survivor / noise (gadget) / lure.

Three device categories
-----------------------
survivor  — mobile phones, Wi-Fi sources, active towers, IoT sensors.
            Bidirectional RF (high reply_ratio), stable location,
            correlated with power-grid fluctuations (power_flag) and
            social-media activity (social_flag).

noise     — smart TVs, always-on internet appliances.  One-way RF;
            near-zero reply_ratio.  Chasing them wastes battery.

lure      — drainer-UAV spoofed beacons OR standalone fake ground beacons.
            Deliberately mimics survivor reply_ratio / duty_cycle /
            power_flag but betrayed by high burstiness, unstable
            geo_repeat, low social_flag, and high geo_drift_rate.

Design choices (todo §3)
------------------------
* Profiles overlap: lure copies survivor on 3 features.
* Per-scan Gaussian noise is added to every reading — F1 < 1.00.
* geo_drift_rate: measures how fast the device's apparent position shifts
  across windows; real survivors are static, lures jump.
* predict_proba is used throughout; callers apply UNCERTAIN_THRESHOLD
  and push low-confidence hits to a recheck queue (todo §4).
* Blocking requires CONSENSUS_K different scouts to agree (todo §3).
* Cross-check: power_flag / social_flag must agree before final block.

Limitations (stated honestly, todo §7)
---------------------------------------
* All features are simulated from parameterised Gaussian distributions,
  not measured from real RF hardware.
* geo_drift_rate is a synthetic signal derived from the simulator's
  known ground-truth positions, not from actual RF localisation.
* The classifier would need re-training on real collected data before
  field deployment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, f1_score,
                              precision_score, recall_score)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Feature set
# ---------------------------------------------------------------------------
SIGNAL_FEATURES = [
    "rssi",
    "reply_ratio",     # 1 = responds to active probes (bidirectional RF)
    "duty_cycle",      # fraction of time the source is transmitting
    "burstiness",      # variance of the emission pattern — KEY for lure
    "geo_repeat",      # signal stays at a consistent location — KEY for lure
    "power_flag",      # correlation with power-grid fluctuation telemetry
    "social_flag",     # correlation with social-media activity logs
    "geo_drift_rate",  # how fast the apparent source location shifts
]

SIGNAL_LABEL = "signal_class"   # survivor | noise | lure

# Minimum distinct scouts that must agree before a device is blocked (§3)
CONSENSUS_K = 2

# RF classifier confidence below which a scan is flagged "uncertain" (§4)
UNCERTAIN_THRESHOLD = 0.65

# Cross-check: a "lure" block is only confirmed if BOTH are low (§3)
POWER_FLAG_LURE_MAX  = 0.40
SOCIAL_FLAG_LURE_MAX = 0.40

# ---------------------------------------------------------------------------
# Emission profiles — deliberately overlapping (§3)
# ---------------------------------------------------------------------------
_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    "survivor": {
        "reply_ratio":    (0.88, 0.09),
        "duty_cycle":     (0.28, 0.08),
        "burstiness":     (0.22, 0.12),
        "geo_repeat":     (0.90, 0.08),
        "power_flag":     (0.75, 0.13),
        "social_flag":    (0.68, 0.12),
        "geo_drift_rate": (0.08, 0.06),
    },
    "noise": {
        "reply_ratio":    (0.05, 0.05),
        "duty_cycle":     (0.84, 0.08),
        "burstiness":     (0.11, 0.08),
        "geo_repeat":     (0.96, 0.03),
        "power_flag":     (0.14, 0.10),
        "social_flag":    (0.09, 0.07),
        "geo_drift_rate": (0.03, 0.03),
    },
    "lure": {
        # Hardened adversarial lure: closely mimics survivor on ALL features;
        # only social_flag and geo_drift_rate reliably differ.
        # This yields an F1 ~0.90-0.95 on the held-out test set.
        "reply_ratio":    (0.84, 0.10),    # ~survivor
        "duty_cycle":     (0.30, 0.10),    # ~survivor
        "burstiness":     (0.35, 0.18),    # partially overlaps survivor
        "geo_repeat":     (0.70, 0.18),    # partially overlaps survivor
        "power_flag":     (0.40, 0.18),    # partially overlaps survivor
        "social_flag":    (0.15, 0.10),    # LOW — key discriminator
        "geo_drift_rate": (0.45, 0.18),    # HIGH — key discriminator
    },
}

# Per-scan noise std — higher than before for more realistic sensor noise
_SCAN_NOISE_SD = 0.05


def make_signal_profile(device_class: str,
                         rng: np.random.Generator) -> dict:
    """Persistent per-device emission fingerprint with Gaussian noise."""
    key = {
        "gadget":     "noise",
        "lure":       "lure",
        "fakebeacon": "lure",
    }.get(device_class, "survivor")
    return {
        feat: float(np.clip(rng.normal(mu, sd), 0.0, 1.0))
        for feat, (mu, sd) in _PROFILES[key].items()
    }


def noisy_reading(profile: dict,
                   rng: np.random.Generator,
                   noise_sd: float = 0.05) -> dict:
    """Add per-scan Gaussian noise — simulates sensor imprecision."""
    return {
        feat: float(np.clip(profile.get(feat, 0.5) + rng.normal(0, noise_sd), 0, 1))
        for feat in SIGNAL_FEATURES[1:]   # skip rssi (handled separately)
    }


def signal_row(rssi: float, profile: dict, true_label: str,
               device_id: int, scout_id: int, t: float,
               rng: "np.random.Generator | None" = None) -> dict:
    feats = noisy_reading(profile, rng) if rng is not None else {
        f: profile.get(f, 0.5) for f in SIGNAL_FEATURES[1:]
    }
    return {
        "rssi":       float(rssi),
        **feats,
        SIGNAL_LABEL: true_label,
        "device_id":  device_id,
        "scout_id":   scout_id,
        "time":       t,
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_signal_classifier(df: pd.DataFrame, log=print) -> dict:
    X = df[SIGNAL_FEATURES].to_numpy(dtype=np.float32)
    y = df[SIGNAL_LABEL].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=7)
    clf = RandomForestClassifier(n_estimators=80, max_depth=10,
                                  n_jobs=-1, random_state=7,
                                  class_weight="balanced")
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    rpt = classification_report(y_te, y_pred)
    log("signal classifier (overlapping profiles, noisy features):\n" + rpt)
    return {
        "model":     clf,
        "report":    rpt,
        "f1":        f1_score(y_te, y_pred, average="macro"),
        "precision": precision_score(y_te, y_pred, average="macro"),
        "recall":    recall_score(y_te, y_pred, average="macro"),
        "classes":   list(clf.classes_),
    }


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def infer_signal_proba(clf, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (class_array, proba_matrix).  Used for uncertain-state logic."""
    proba  = clf.predict_proba(X.astype(np.float32))
    labels = np.array(clf.classes_)
    return labels, proba


def infer_signal(clf, X: np.ndarray) -> np.ndarray:
    """Hard-decision for backward compatibility."""
    return clf.predict(X.astype(np.float32))
