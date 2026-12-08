"""
Lightweight Supervised ML Training, Hyperparameter Fine-Tuning & Calibration
for CABINGUARD-ADI (TSYP14 Phase 2).

Trains strictly on `train` split, tunes hyperparameters and calibrates
probabilities on `val` split (`test` split remains completely held out):
  - Model A: Regularized Multinomial Logistic Regression
  - Model B: Histogram Gradient Boosted Trees (HistGradientBoostingClassifier)
  - Model C: Compact Multi-Layer Perceptron MLP (64, 32)

Saves:
  - models/cabinguard_logreg.joblib
  - models/cabinguard_hgb.joblib
  - models/cabinguard_mlp.joblib
  - models/cabinguard_lightweight_best.joblib
  - results/model_comparison.json & results/model_comparison.csv
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cabinguard.datasets.schema import SCENARIO_CLASSES
from cabinguard.fusion.window_features import (
    WINDOW_FEATURE_NAMES,
    extract_window_features_from_matrix,
)
from cabinguard.utils.paths import get_data_root, get_project_root
from cabinguard.utils.seed import set_all_seeds


def assert_zero_split_leakage(splits_df: pd.DataFrame) -> None:
    df = splits_df.copy()
    df["group_key"] = (
        df["source_dataset"].astype(str)
        + "|"
        + df["source_subject_id"].astype(str)
        + "|"
        + df["source_session_id"].astype(str)
    )
    leaked = df.groupby("group_key")["split"].nunique()
    leaked = leaked[leaked > 1]
    assert len(leaked) == 0, f"Leakage detected across splits: {leaked.to_dict()}"


def build_window_dataset(
    splits_df: pd.DataFrame,
    split_name: str,
    window_frames: int = 90,
    stride: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract causal 3.0 s window feature vectors (W=90 @ 30 Hz) for a given split.
    For pathological/distractor episodes (classes 1..4), sample windows from the
    active post-onset horizon (frame >= 135). For NOMINAL (class 0), sample across
    frames >= 89.
    """
    sub = splits_df[splits_df["split"] == split_name]
    X_list, y_list = [], []
    for _, row in sub.iterrows():
        npz = np.load(row["path"])
        raw = npz["raw"].astype(np.float64)
        z = npz["z"].astype(np.float64)
        lbl = int(row["scenario_class"])

        start_frame = 89 if lbl == 0 else 135
        for f_idx in range(start_frame, len(z), stride):
            w_start = max(0, f_idx - window_frames + 1)
            feat = extract_window_features_from_matrix(
                z[w_start : f_idx + 1],
                raw_current=raw[f_idx],
                fps=30.0,
            )
            X_list.append(feat)
            y_list.append(lbl)

    return np.vstack(X_list), np.asarray(y_list, dtype=np.int64)


def compute_ece_and_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Multiclass Expected Calibration Error (ECE) on max-confidence & Brier score."""
    n_classes = probs.shape[1]
    y_onehot = np.eye(n_classes)[y_true]
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece), brier


def calibrate_on_val(estimator, X_val: np.ndarray, y_val: np.ndarray):
    """Apply post-hoc probability calibration (sigmoid vs isotonic) selecting lowest val log-loss."""
    best_cal = None
    best_loss = float("inf")
    best_method = "sigmoid"

    try:
        from sklearn.frozen import FrozenEstimator
        base_wrapper = FrozenEstimator(estimator)
        cal_kwargs = {}
    except ImportError:
        base_wrapper = estimator
        cal_kwargs = {"cv": "prefit"}

    for method in ("sigmoid", "isotonic"):
        try:
            cal = CalibratedClassifierCV(base_wrapper, method=method, **cal_kwargs)
            cal.fit(X_val, y_val)
            probs = cal.predict_proba(X_val)
            ll = float(log_loss(y_val, probs, labels=list(range(5))))
            if ll < best_loss:
                best_loss = ll
                best_cal = cal
                best_method = method
        except Exception:
            continue
    return best_cal, best_method


def count_model_parameters(model_name: str, estimator) -> int:
    """Count exact trainable parameters (or tree nodes for HGB)."""
    base = estimator.estimator if hasattr(estimator, "estimator") else estimator
    if hasattr(base, "named_steps"):
        last = list(base.named_steps.values())[-1]
    else:
        last = base

    if isinstance(last, LogisticRegression):
        return int(last.coef_.size + last.intercept_.size)
    if isinstance(last, MLPClassifier):
        return int(sum(w.size for w in last.coefs_) + sum(b.size for b in last.intercepts_))
    if isinstance(last, HistGradientBoostingClassifier):
        total_nodes = 0
        for iter_trees in last._predictors:
            for tree in iter_trees:
                total_nodes += len(tree.nodes)
        return int(total_nodes)
    return 0


def measure_cpu_inference_ms(model, X_sample: np.ndarray, n_iters: int = 200) -> tuple[float, float]:
    latencies = []
    for i in range(n_iters):
        row = X_sample[i % len(X_sample) : (i % len(X_sample)) + 1]
        t0 = time.perf_counter_ns()
        _ = model.predict_proba(row)
        latencies.append((time.perf_counter_ns() - t0) / 1e6)
    arr = np.asarray(latencies, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 95))


def main() -> None:
    set_all_seeds(42)
    proj_root = get_project_root()
    data_root = get_data_root()
    models_dir = proj_root / "models"
    results_dir = proj_root / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    splits_df = pd.read_csv(data_root / "manifests" / "splits.csv")
    assert_zero_split_leakage(splits_df)

    X_train, y_train = build_window_dataset(splits_df, "train", window_frames=90, stride=6)
    X_val, y_val = build_window_dataset(splits_df, "val", window_frames=90, stride=6)
    print(f"Window datasets: X_train={X_train.shape}, X_val={X_val.shape}")

    candidates: list[dict] = []

    # 1. Model A: Regularized Multinomial Logistic Regression
    best_lr, best_lr_f1, best_lr_params = None, -1.0, {}
    for C in (0.01, 0.1, 1.0, 10.0):
        for cw in (None, "balanced"):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=C, class_weight=cw, max_iter=1000, random_state=42)),
            ])
            pipe.fit(X_train, y_train)
            f1 = float(f1_score(y_val, pipe.predict(X_val), average="macro"))
            if f1 > best_lr_f1:
                best_lr_f1 = f1
                best_lr = pipe
                best_lr_params = {"C": C, "class_weight": cw}
    cal_lr, cal_lr_method = calibrate_on_val(best_lr, X_val, y_val)
    candidates.append({
        "id": "logreg",
        "name": "Logistic Regression (Calibrated)",
        "model": cal_lr,
        "base_model": best_lr,
        "best_params": {**best_lr_params, "calibration": cal_lr_method},
        "artifact_path": models_dir / "cabinguard_logreg.joblib",
    })

    # 2. Model B: HistGradientBoostingClassifier
    best_hgb, best_hgb_f1, best_hgb_params = None, -1.0, {}
    for md in (3, 4, 6):
        for lr in (0.03, 0.05, 0.1):
            for mi in (100, 200):
                for l2 in (0.0, 1.0):
                    clf = HistGradientBoostingClassifier(
                        max_depth=md,
                        learning_rate=lr,
                        max_iter=mi,
                        l2_regularization=l2,
                        early_stopping=True,
                        random_state=42,
                    )
                    clf.fit(X_train, y_train)
                    f1 = float(f1_score(y_val, clf.predict(X_val), average="macro"))
                    if f1 > best_hgb_f1:
                        best_hgb_f1 = f1
                        best_hgb = clf
                        best_hgb_params = {"max_depth": md, "learning_rate": lr, "max_iter": mi, "l2_regularization": l2}
    cal_hgb, cal_hgb_method = calibrate_on_val(best_hgb, X_val, y_val)
    candidates.append({
        "id": "hgb",
        "name": "HistGradientBoosting (Calibrated)",
        "model": cal_hgb,
        "base_model": best_hgb,
        "best_params": {**best_hgb_params, "calibration": cal_hgb_method},
        "artifact_path": models_dir / "cabinguard_hgb.joblib",
    })

    # 3. Model C: Compact MLP (64, 32)
    best_mlp, best_mlp_f1, best_mlp_params = None, -1.0, {}
    for alpha in (1e-4, 1e-3, 1e-2):
        for lr_init in (1e-3, 3e-3):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    alpha=alpha,
                    learning_rate_init=lr_init,
                    max_iter=300,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=42,
                )),
            ])
            pipe.fit(X_train, y_train)
            f1 = float(f1_score(y_val, pipe.predict(X_val), average="macro"))
            if f1 > best_mlp_f1:
                best_mlp_f1 = f1
                best_mlp = pipe
                best_mlp_params = {"hidden_layer_sizes": [64, 32], "alpha": alpha, "learning_rate_init": lr_init}
    cal_mlp, cal_mlp_method = calibrate_on_val(best_mlp, X_val, y_val)
    candidates.append({
        "id": "mlp",
        "name": "Compact MLP (64, 32) (Calibrated)",
        "model": cal_mlp,
        "base_model": best_mlp,
        "best_params": {**best_mlp_params, "calibration": cal_mlp_method},
        "artifact_path": models_dir / "cabinguard_mlp.joblib",
    })

    summary_rows = []
    best_overall = None
    best_score = -1.0

    for c in candidates:
        payload = {
            "model_id": c["id"],
            "model_name": c["name"],
            "feature_names": WINDOW_FEATURE_NAMES,
            "scenario_classes": SCENARIO_CLASSES,
            "best_params": c["best_params"],
            "calibrated_model": c["model"],
        }
        joblib.dump(payload, c["artifact_path"], compress=3)
        size_kb = c["artifact_path"].stat().st_size / 1024.0
        n_params = count_model_parameters(c["id"], c["base_model"])

        probs_val = c["model"].predict_proba(X_val)
        preds_val = np.argmax(probs_val, axis=1)
        val_acc = float(accuracy_score(y_val, preds_val))
        val_f1 = float(f1_score(y_val, preds_val, average="macro"))
        val_ece, val_brier = compute_ece_and_brier(y_val, probs_val)
        lat_mean, lat_p95 = measure_cpu_inference_ms(c["model"], X_val)

        row = {
            "model_id": c["id"],
            "model_name": c["name"],
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "val_ece": val_ece,
            "val_brier": val_brier,
            "n_parameters_or_nodes": n_params,
            "artifact_size_kb": round(size_kb, 2),
            "cpu_latency_mean_ms": round(lat_mean, 4),
            "cpu_latency_p95_ms": round(lat_p95, 4),
            "best_params": json.dumps(c["best_params"]),
        }
        summary_rows.append(row)

        # Rank by Val Macro F1, breaking ties by lower Brier score and lower latency
        composite = val_f1 - 0.05 * val_brier
        if composite > best_score:
            best_score = composite
            best_overall = payload

    best_path = models_dir / "cabinguard_lightweight_best.joblib"
    joblib.dump(best_overall, best_path, compress=3)

    pd.DataFrame(summary_rows).to_csv(results_dir / "model_comparison.csv", index=False)
    (results_dir / "model_comparison.json").write_text(
        json.dumps({
            "best_model_id": best_overall["model_id"],
            "best_artifact_path": str(best_path),
            "best_artifact_size_kb": round(best_path.stat().st_size / 1024.0, 2),
            "n_window_features": len(WINDOW_FEATURE_NAMES),
            "models": summary_rows,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Best model: {best_overall['model_id']} -> saved to {best_path} ({best_path.stat().st_size/1024:.2f} KB)")
    print(pd.DataFrame(summary_rows)[["model_id", "val_macro_f1", "val_ece", "val_brier", "artifact_size_kb", "cpu_latency_mean_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
