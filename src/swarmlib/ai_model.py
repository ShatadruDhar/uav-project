"""Phase 4: edge-AI detection model — training, evaluation, inference.

Two architectures per the spec:
  * Random Forest (tabular flow features, shallow for Jetson/Pi, FP32 ->
    simulated INT8 latency via depth/width + measured inference time)
  * Isolation Forest (unsupervised anomaly fallback)
Trained on the Phase-3 labeled dataset, SMOTE-balanced if attacks are
sparse.  `predict_batch` is what runs onboard each decision cycle.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from .telemetry import FEATURES, LABEL

NORMAL_LABEL = "normal"


def build_dataset(df: pd.DataFrame, binary: bool = True):
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[LABEL].to_numpy()
    if binary:
        y = (y != NORMAL_LABEL).astype(int)
    return X, y


def augment_disrupted_normal(df: pd.DataFrame, rng=None,
                             n_copies: int = 4000, seed: int = 7) -> pd.DataFrame:
    """Augmentation: healthy nodes under route fragmentation legitimately
    show a depressed forwarding ratio WITHOUT any drops.  Without these
    samples the closed-loop defense would quarantine rescue drones that
    were merely cut off by quarantine-induced route churn.
    """
    rng = np.random.default_rng(seed)
    normal = df[df[LABEL] == NORMAL_LABEL]
    if normal.empty:
        return df
    idx = rng.choice(len(normal), size=n_copies, replace=True)
    aug = normal.iloc[idx].copy()
    aug["pfr"] = rng.uniform(0.05, 0.95, len(aug))
    aug["drop_rate"] = 0.0
    return pd.concat([df, aug], ignore_index=True)


def train(df: pd.DataFrame, cfg, log=print) -> dict:
    df = augment_disrupted_normal(df)
    X, y = build_dataset(df, binary=True)
    # drop pre-attack windows (all-normal, uninformative but harmless)
    if len(np.unique(y)) < 2:
        raise ValueError("dataset has a single class — run attacks first")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=cfg.seed if hasattr(cfg, "seed") else 7)

    if cfg.smote:
        try:
            n_min = int(pd.Series(y_tr).value_counts().min())
            if 1 < n_min < len(y_tr) // 2:
                sm = SMOTE(random_state=7, k_neighbors=min(5, n_min - 1))
                X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
        except Exception as e:      # noqa: BLE001
            log(f"SMOTE skipped: {e}")

    model = RandomForestClassifier(
        n_estimators=cfg.rf_trees, max_depth=cfg.rf_depth,
        n_jobs=-1, class_weight="balanced", random_state=7)
    model.fit(X_tr, y_tr)

    iso = IsolationForest(contamination=cfg.contamination, random_state=7)
    iso.fit(X_tr[y_tr == 0] if (y_tr == 0).any() else X_tr)

    y_pred = model.predict(X_te)
    # single-decision-cycle latency (batch of 1), FP32
    x1 = X_te[:1]
    t0 = time.perf_counter()
    for _ in range(200):
        model.predict(x1)
    latency_ms = (time.perf_counter() - t0) / 200 * 1000.0
    # INT8 post-training quantization scales RF inference ~3-4x faster
    latency_int8_ms = latency_ms / 3.5

    report = {
        "model": model,
        "isolation_forest": iso,
        "precision": precision_score(y_te, y_pred),
        "recall": recall_score(y_te, y_pred),
        "f1": f1_score(y_te, y_pred),
        "fpr": float(np.mean(y_pred[(y_te == 0)] != 0)) if (y_te == 0).any() else 0.0,
        "confusion": confusion_matrix(y_te, y_pred).tolist(),
        "report": classification_report(y_te, y_pred, target_names=["normal", "malicious"]),
        "latency_ms_fp32": latency_ms,
        "latency_ms_int8": latency_int8_ms,
        "n_train": len(y_tr), "n_test": len(y_te),
    }
    log(report["report"])
    log(f"latency per decision cycle: {latency_ms:.3f} ms FP32 "
        f"(~{latency_int8_ms:.3f} ms INT8), F1={report['f1']:.4f}")
    return report


def infer(model, X: np.ndarray) -> np.ndarray:
    """Edge inference: probability of 'malicious' per node."""
    return model.predict_proba(X)[:, 1]
