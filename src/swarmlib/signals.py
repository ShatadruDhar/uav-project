"""Survivor-signal vs gadget-noise classification (todo: device classes).

Ground RF landscape of the flood zone, in two device categories:

  * Communication devices (live survivor detection signals): mobile
    phones, Wi-Fi/radio sources, active mobile towers, IoT water-level
    sensors tied to power-grid fluctuation telemetry.  These reply to
    probes (bidirectional RF) and carry genuine SOS content.
  * Electronic gadgets (one-way noise/distraction): smart TVs and
    similar always-on, internet-connected appliances.  They emit RF but
    never respond — chasing them wastes drone battery and scan time.

Malicious drainer UAVs additionally broadcast *spoofed survivor lures*
(phantom SOS emissions) whose signal fingerprints are subtly wrong:
intermittent probe replies, high burstiness, unstable geolocation.

Per sensed signal the world records a 7-feature window; a lightweight
Random Forest classifies {survivor, noise, lure}.  Lure verdicts feed
the trust layer as direct evidence against the emitting rogue.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

SIGNAL_FEATURES = [
    "rssi",
    "reply_ratio",     # responds to active probes? (bidirectional RF)
    "duty_cycle",      # fraction of time the source is transmitting
    "burstiness",      # variance of the emission pattern
    "geo_repeat",      # does the signal stay at a consistent location
    "power_flag",      # correlation with power-grid fluctuation telemetry
    "social_flag",     # correlation with social-media activity logs
]

SIGNAL_LABEL = "signal_class"     # survivor | noise | lure

# engineered fingerprint profiles per signal class (mean, jitter)
_PROFILES = {
    "survivor": dict(reply_ratio=(0.90, 0.05), duty_cycle=(0.30, 0.05),
                     burstiness=(0.15, 0.05), geo_repeat=(0.95, 0.03),
                     power_flag=(0.80, 0.10), social_flag=(0.70, 0.10)),
    "noise":    dict(reply_ratio=(0.05, 0.03), duty_cycle=(0.85, 0.05),
                     burstiness=(0.10, 0.05), geo_repeat=(0.95, 0.03),
                     power_flag=(0.15, 0.10), social_flag=(0.10, 0.05)),
    "lure":     dict(reply_ratio=(0.35, 0.10), duty_cycle=(0.50, 0.10),
                     burstiness=(0.80, 0.10), geo_repeat=(0.30, 0.10),
                     power_flag=(0.10, 0.10), social_flag=(0.05, 0.05)),
}


def make_signal_profile(device_class: str, rng: np.random.Generator) -> dict:
    """Persistent per-device emission fingerprint (drifts only via noise)."""
    profile = {}
    key = "noise" if device_class == "gadget" else (
        "lure" if device_class == "lure" else "survivor")
    for k, (mu, sd) in _PROFILES[key].items():
        profile[k] = float(np.clip(rng.normal(mu, sd), 0.0, 1.0))
    return profile


def signal_row(rssi: float, profile: dict, label: str,
               device_id: int, scout_id: int, time: float) -> dict:
    return {
        "rssi": float(rssi),
        "reply_ratio": profile["reply_ratio"],
        "duty_cycle": profile["duty_cycle"],
        "burstiness": profile["burstiness"],
        "geo_repeat": profile["geo_repeat"],
        "power_flag": profile["power_flag"],
        "social_flag": profile["social_flag"],
        SIGNAL_LABEL: label,
        "device_id": device_id,
        "scout_id": scout_id,
        "time": time,
    }


# ---------------------------------------------------------------------------
# Signal classifier (edge model #2)
# ---------------------------------------------------------------------------

def train_signal_classifier(df: pd.DataFrame, log=print) -> dict:
    X = df[SIGNAL_FEATURES].to_numpy(dtype=np.float32)
    y = df[SIGNAL_LABEL].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=7)
    clf = RandomForestClassifier(n_estimators=60, max_depth=8,
                                  n_jobs=-1, random_state=7)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    report = classification_report(y_te, y_pred)
    log("signal classifier:\n" + report)
    return {
        "model": clf,
        "report": report,
        "f1": f1_score(y_te, y_pred, average="macro"),
        "classes": list(clf.classes_),
    }


def infer_signal(clf, X: np.ndarray) -> np.ndarray:
    return clf.predict(X.astype(np.float32))
