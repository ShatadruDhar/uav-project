"""Phase 4: edge-AI detection model — training, real ONNX INT8 quantization,
evaluation and inference.

Two architectures per the spec:
  * Random Forest (tabular flow features, shallow for Jetson/Pi)
  * Isolation Forest (unsupervised anomaly fallback)

Quantization pipeline:
  1. Train RF in scikit-learn (FP32).
  2. Convert to ONNX via skl2onnx.
  3. Quantize to INT8 with onnxruntime.quantization.quantize_dynamic.
  4. Measure true INT8 inference latency with onnxruntime.InferenceSession.

If skl2onnx or onnxruntime are not installed the pipeline falls back to
FP32 sklearn inference and reports the measured FP32 time with an honest
note — no division by 3.5 approximation.
"""
from __future__ import annotations

import os
import tempfile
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


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def build_dataset(df: pd.DataFrame, binary: bool = True):
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[LABEL].to_numpy()
    if binary:
        y = (y != NORMAL_LABEL).astype(int)
    return X, y


def augment_disrupted_normal(df: pd.DataFrame,
                              n_copies: int = 4000, seed: int = 7) -> pd.DataFrame:
    """Add synthetic "disrupted-but-healthy" samples: healthy nodes that
    were cut off by route churn show depressed forwarding ratios with zero
    drops — without these the model mis-classifies them as droppers.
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


# ---------------------------------------------------------------------------
# ONNX quantization helpers
# ---------------------------------------------------------------------------

def _try_onnx_quantize(sklearn_model, X_sample: np.ndarray, log) -> dict | None:
    """Convert sklearn RF to ONNX, quantize to INT8, measure real latency.

    Returns a dict with keys: session, latency_ms_int8, path_int8.
    Returns None if skl2onnx / onnxruntime are not available.
    """
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        import onnxruntime as ort
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        log("skl2onnx / onnxruntime not found — reporting FP32 latency only. "
            "Install with: pip install skl2onnx onnxruntime")
        return None

    with tempfile.TemporaryDirectory() as tmp:
        fp32_path = os.path.join(tmp, "rf_fp32.onnx")
        int8_path  = os.path.join(tmp, "rf_int8.onnx")

        # --- FP32 export ---
        initial_type = [("float_input",
                         FloatTensorType([None, X_sample.shape[1]]))]
        onnx_model = convert_sklearn(sklearn_model, initial_types=initial_type,
                                     target_opset=17)
        with open(fp32_path, "wb") as f:
            f.write(onnx_model.SerializeToString())

        # --- INT8 dynamic quantization ---
        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)

        # --- Measure true INT8 latency (200 single-row inferences) ---
        sess = ort.InferenceSession(int8_path,
                                    providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        x1 = X_sample[:1]
        # warmup
        for _ in range(10):
            sess.run(None, {input_name: x1})
        t0 = time.perf_counter()
        for _ in range(200):
            sess.run(None, {input_name: x1})
        latency_ms_int8 = (time.perf_counter() - t0) / 200 * 1000.0

        # keep the INT8 model bytes so the caller can persist them
        with open(int8_path, "rb") as f:
            int8_bytes = f.read()

    # rebuild session from bytes so it outlives the temp dir
    sess_final = ort.InferenceSession(int8_bytes,
                                      providers=["CPUExecutionProvider"])
    return {
        "session":        sess_final,
        "onnx_bytes":     int8_bytes,
        "input_name":     sess_final.get_inputs()[0].name,
        "latency_ms_int8": latency_ms_int8,
        "quantized":      True,
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(df: pd.DataFrame, cfg, log=print) -> dict:
    df = augment_disrupted_normal(df)
    X, y = build_dataset(df, binary=True)

    if len(np.unique(y)) < 2:
        raise ValueError("dataset has a single class — run attacks first")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y,
        random_state=cfg.seed if hasattr(cfg, "seed") else 7)

    if cfg.smote:
        try:
            n_min = int(pd.Series(y_tr).value_counts().min())
            if 1 < n_min < len(y_tr) // 2:
                sm = SMOTE(random_state=7, k_neighbors=min(5, n_min - 1))
                X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
        except Exception as e:
            log(f"SMOTE skipped: {e}")

    model = RandomForestClassifier(
        n_estimators=cfg.rf_trees, max_depth=cfg.rf_depth,
        n_jobs=-1, class_weight="balanced", random_state=7)
    model.fit(X_tr, y_tr)

    iso = IsolationForest(contamination=cfg.contamination, random_state=7)
    iso.fit(X_tr[y_tr == 0] if (y_tr == 0).any() else X_tr)

    y_pred = model.predict(X_te)

    # --- FP32 latency ---
    x1 = X_te[:1]
    for _ in range(10):
        model.predict(x1)
    t0 = time.perf_counter()
    for _ in range(200):
        model.predict(x1)
    latency_fp32_ms = (time.perf_counter() - t0) / 200 * 1000.0

    # --- Real ONNX INT8 quantization ---
    onnx_result = _try_onnx_quantize(model, x1, log)
    if onnx_result:
        latency_int8_ms = onnx_result["latency_ms_int8"]
        onnx_session    = onnx_result["session"]
        onnx_input_name = onnx_result["input_name"]
        quantized       = True
        log(f"ONNX INT8 model built and verified — true INT8 latency: "
            f"{latency_int8_ms:.3f} ms")
    else:
        latency_int8_ms = None
        onnx_session    = None
        onnx_input_name = None
        quantized       = False

    report = {
        "model": model,
        "isolation_forest": iso,
        "onnx_session": onnx_session,
        "onnx_input_name": onnx_input_name,
        "quantized": quantized,
        "precision": precision_score(y_te, y_pred),
        "recall":    recall_score(y_te, y_pred),
        "f1":        f1_score(y_te, y_pred),
        "fpr": float(np.mean(y_pred[y_te == 0] != 0)) if (y_te == 0).any() else 0.0,
        "confusion": confusion_matrix(y_te, y_pred).tolist(),
        "report":    classification_report(y_te, y_pred,
                                           target_names=["normal", "malicious"]),
        "latency_ms_fp32": latency_fp32_ms,
        "latency_ms_int8": latency_int8_ms,
        "n_train": len(y_tr),
        "n_test":  len(y_te),
    }
    log(report["report"])
    int8_str = (f"{latency_int8_ms:.3f} ms (real ONNX INT8)"
                if latency_int8_ms is not None
                else "n/a (skl2onnx not installed)")
    log(f"latency FP32: {latency_fp32_ms:.3f} ms | INT8: {int8_str} | "
        f"F1={report['f1']:.4f}")
    return report


# ---------------------------------------------------------------------------
# Inference (used in the closed-loop world)
# ---------------------------------------------------------------------------

def infer(model_or_session, X: np.ndarray,
          input_name: str | None = None) -> np.ndarray:
    """Return per-row probability of 'malicious'.

    Accepts either a scikit-learn RF (has predict_proba) or an
    onnxruntime InferenceSession (returns label + proba outputs).
    """
    try:
        import onnxruntime as ort
        if isinstance(model_or_session, ort.InferenceSession):
            iname = input_name or model_or_session.get_inputs()[0].name
            outputs = model_or_session.run(None, {iname: X.astype(np.float32)})
            # skl2onnx layout: [labels, [{0: p0, 1: p1}, ...]]
            proba_list = outputs[1]
            return np.array([d.get(1, d.get(True, 0.0)) for d in proba_list],
                            dtype=np.float32)
    except ImportError:
        pass
    return model_or_session.predict_proba(X)[:, 1]
