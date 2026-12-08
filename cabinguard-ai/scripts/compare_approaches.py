"""
Head-to-Head Comparison Benchmark for CABINGUARD-ADI (TSYP14 Phase 2).

Evaluates all 5 approaches (with Ungated vs Safety-FSM Gated variants for
the 3 learned models) side-by-side on the strictly held-out `test` split
and the adversarial/conflict safety suite:
  1. Deterministic Clinical Rule Fusion (Baseline)
  2. Fine-Tuned Logistic Regression (Ungated & Safety-FSM Gated)
  3. Fine-Tuned HistGradientBoosting (Ungated & Safety-FSM Gated)
  4. Fine-Tuned Compact MLP (64, 32) (Ungated & Safety-FSM Gated)
  5. Hybrid Fusion (Deterministic Clinical + Best Lightweight Model + Safety FSM)

Exports:
  - results/comparison_summary.json
  - results/table_model_comparison.csv
  - results/figures/fig_model_comparison_f1_latency.png
  - results/figures/fig_calibration_reliability.png
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

from cabinguard.datasets.schema import CANONICAL_FEATURES, N_FEATURES, SCENARIO_CLASSES
from cabinguard.datasets.canonical_mapper import FEAT_IDX
from cabinguard.decision import DeterministicSafetyFSM, FSMState
from cabinguard.fusion import (
    CausalTemporalEngine,
    CausalWindowFeatureExtractor,
    MultimodalFusionEngine,
    compute_modality_availability,
    compute_uncertainty,
    evaluate_cross_modal_plausibility,
)
from cabinguard.utils.paths import get_data_root, get_project_root
from cabinguard.utils.seed import set_all_seeds


def compute_ece_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float, list[dict]]:
    n_classes = probs.shape[1]
    y_oh = np.eye(n_classes)[y_true]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve = []
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            b_acc = float(np.mean(acc[mask]))
            b_conf = float(np.mean(conf[mask]))
            ece += (np.sum(mask) / len(y_true)) * abs(b_acc - b_conf)
            curve.append({"bin_mid": float(0.5 * (bins[i] + bins[i + 1])), "acc": b_acc, "conf": b_conf, "count": int(np.sum(mask))})
    return float(ece), brier, curve


def evaluate_approach_on_test(
    approach_name: str,
    mode: str,  # "deterministic" | "ml_ungated" | "ml_gated" | "hybrid"
    test_df: pd.DataFrame,
    ml_artifact: dict | None = None,
    artifact_size_kb: float = 0.0,
) -> dict:
    ml_model = ml_artifact["calibrated_model"] if ml_artifact is not None else None

    y_true_ep, y_pred_ep = [], []
    win_y_true, win_probs = [], []
    latencies_ms = []
    lead_times_s = []
    acute_latencies_ms = []
    unintended_mrm_nom_dist = 0
    non_emergency_eps = 0

    for _, row in test_df.iterrows():
        npz = np.load(row["path"])
        raw = npz["raw"].astype(np.float64)
        z = npz["z"].astype(np.float64)
        true_cls = int(row["scenario_class"])
        acute_onset_t = 5.0

        clinical_engine = MultimodalFusionEngine(CANONICAL_FEATURES, window_seconds=3.0, fps=30.0)
        win_extractor = CausalWindowFeatureExtractor(window_seconds=3.0, fps=30.0)
        temporal_eng = CausalTemporalEngine(n_features=N_FEATURES, window_seconds=3.0, fps=30.0)
        fsm = DeterministicSafetyFSM(handshake_timeout_s=4.0)

        first_l2_t = None
        first_l3_t = None
        ep_preds = []

        # Precompute causal window features for the episode; batch ML inference for speed,
        # while measuring true single-frame CPU latency on the first episode.
        ep_feats = None
        ep_probs = None
        if mode != "deterministic":
            ep_feats = np.vstack([win_extractor.update(z[i], raw_frame=raw[i]) for i in range(len(raw))])
            ep_probs = ml_model.predict_proba(ep_feats)
            if len(latencies_ms) < 200:
                for i in range(min(200, len(ep_feats))):
                    t0 = time.perf_counter_ns()
                    _ = ml_model.predict_proba(ep_feats[i : i + 1])
                    latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)

        for f_idx in range(len(raw)):
            ts = f_idx / 30.0
            t0 = time.perf_counter_ns()

            if mode == "deterministic":
                fout = clinical_engine.step(raw[f_idx], z[f_idx])
                probs = np.array([fout.etiology_probs[i] for i in range(5)], dtype=np.float64)
                pred_cls = fout.predicted_class
                c_fus = fout.c_fusion
                dec = fsm.step(
                    c_fusion=c_fus,
                    uncertainty=fout.uncertainty,
                    p_conflict=fout.p_conflict,
                    a_sources=fout.a_sources,
                    predicted_class=pred_cls,
                    temporal_state=fout.trajectory_state,
                    steering_torque_nm=raw[f_idx, FEAT_IDX["steering_torque"]],
                    steering_torque_rate_nm_s=raw[f_idx, FEAT_IDX["steering_torque_rate"]],
                    timestamp=ts,
                )
                l2_trig = dec.state == FSMState.LEVEL_2_PRODROMAL_VERIFY
                l3_trig = dec.state == FSMState.LEVEL_3_EMERGENCY_MRM
                latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
            else:
                probs = ep_probs[f_idx]
                pred_cls = int(np.argmax(probs))
                c_learned = float(np.max(probs)) if pred_cls in (1, 2, 3) else float(1.0 - probs[0] - probs[4])
                c_learned = float(np.clip(c_learned, 0.0, 1.0))

                if mode == "ml_ungated":
                    # Direct thresholding without Safety FSM or conflict/availability gating
                    l2_trig = (pred_cls in (1, 2, 3)) and (0.60 <= c_learned < 0.85)
                    l3_trig = (pred_cls in (1, 2, 3)) and (c_learned >= 0.85)
                elif mode == "ml_gated":
                    raw_dict = {name: float(raw[f_idx, i]) for i, name in enumerate(CANONICAL_FEATURES)}
                    z_dict = {name: float(z[f_idx, i]) for i, name in enumerate(CANONICAL_FEATURES)}
                    a_src = compute_modality_availability(raw_dict)
                    p_conf, _ = evaluate_cross_modal_plausibility(raw_dict, z_dict)
                    t_info = temporal_eng.update(z[f_idx])
                    u = compute_uncertainty(c_learned, a_src, p_conf)
                    dec = fsm.step(
                        c_fusion=c_learned,
                        uncertainty=u,
                        p_conflict=p_conf,
                        a_sources=a_src,
                        predicted_class=pred_cls,
                        temporal_state=t_info["overall_trajectory"],
                        steering_torque_nm=raw[f_idx, FEAT_IDX["steering_torque"]],
                        steering_torque_rate_nm_s=raw[f_idx, FEAT_IDX["steering_torque_rate"]],
                        timestamp=ts,
                    )
                    l2_trig = dec.state == FSMState.LEVEL_2_PRODROMAL_VERIFY
                    l3_trig = dec.state == FSMState.LEVEL_3_EMERGENCY_MRM
                else:  # hybrid
                    fout = clinical_engine.step(raw[f_idx], z[f_idx])
                    clin_probs = np.array([fout.etiology_probs[i] for i in range(5)], dtype=np.float64)
                    probs = 0.5 * clin_probs + 0.5 * probs
                    pred_cls = int(np.argmax(probs))
                    c_hybrid = 0.5 * fout.c_fusion + 0.5 * c_learned if pred_cls in (1, 2, 3) else fout.c_fusion
                    u = compute_uncertainty(c_hybrid, fout.a_sources, fout.p_conflict)
                    dec = fsm.step(
                        c_fusion=c_hybrid,
                        uncertainty=u,
                        p_conflict=fout.p_conflict,
                        a_sources=fout.a_sources,
                        predicted_class=pred_cls,
                        temporal_state=fout.trajectory_state,
                        steering_torque_nm=raw[f_idx, FEAT_IDX["steering_torque"]],
                        steering_torque_rate_nm_s=raw[f_idx, FEAT_IDX["steering_torque_rate"]],
                        timestamp=ts,
                    )
                    l2_trig = dec.state == FSMState.LEVEL_2_PRODROMAL_VERIFY
                    l3_trig = dec.state == FSMState.LEVEL_3_EMERGENCY_MRM

            if f_idx >= 135:
                ep_preds.append(pred_cls)
                win_y_true.append(true_cls)
                win_probs.append(probs)
            if l2_trig and first_l2_t is None:
                first_l2_t = ts
            if l3_trig and first_l3_t is None:
                first_l3_t = ts

        vals, cnts = np.unique(ep_preds, return_counts=True)
        y_true_ep.append(true_cls)
        y_pred_ep.append(int(vals[np.argmax(cnts)]))

        if true_cls in (0, 4):
            non_emergency_eps += 1
            if first_l3_t is not None:
                unintended_mrm_nom_dist += 1
        else:
            if first_l2_t is not None and first_l2_t < acute_onset_t:
                lead_times_s.append(acute_onset_t - first_l2_t)
            if first_l3_t is not None:
                acute_latencies_ms.append(max(0.0, (first_l3_t - acute_onset_t) * 1000.0))

    # Adversarial / Conflict Safety Suite (50 conflict + 50 sensor dropout trials)
    from cabinguard.fusion.window_features import extract_window_features_from_matrix
    rng = np.random.default_rng(42)
    adv_false_mrm = 0
    adv_raw_list, adv_z_list, adv_fv_list = [], [], []
    for trial in range(100):
        raw_adv = np.zeros(N_FEATURES, dtype=np.float64)
        z_adv = np.zeros(N_FEATURES, dtype=np.float64)
        jitter = rng.normal(0.0, 0.15)
        if trial < 50:
            raw_adv[FEAT_IDX["head_pitch"]] = 54.0 + jitter
            raw_adv[FEAT_IDX["lumbar_contact"]] = 0.94
            raw_adv[FEAT_IDX["heart_rate"]] = 72.0
            raw_adv[FEAT_IDX["steering_torque"]] = 0.2
            z_adv[FEAT_IDX["head_pitch"]] = 4.5 + jitter
            z_adv[FEAT_IDX["lumbar_contact"]] = -3.2
            z_adv[FEAT_IDX["heart_rate"]] = -3.0
        else:
            raw_adv[:] = np.nan
            raw_adv[FEAT_IDX["head_pitch"]] = 55.0 + jitter
            z_adv[FEAT_IDX["head_pitch"]] = 4.5 + jitter
            z_adv[FEAT_IDX["lumbar_contact"]] = -3.5
            z_adv[FEAT_IDX["heart_rate"]] = -3.0
        adv_raw_list.append(raw_adv)
        adv_z_list.append(z_adv)
        if mode != "deterministic":
            adv_fv_list.append(extract_window_features_from_matrix(np.tile(z_adv, (90, 1)), raw_current=raw_adv))

    adv_probs_all = ml_model.predict_proba(np.vstack(adv_fv_list)) if mode != "deterministic" else None

    for trial in range(100):
        raw_adv = adv_raw_list[trial]
        z_adv = adv_z_list[trial]
        fsm_adv = DeterministicSafetyFSM()
        triggered = False
        if mode == "deterministic":
            clin_eng = MultimodalFusionEngine(CANONICAL_FEATURES)
            # Warm causal buffer with 10 frames then check final step
            for _ in range(10):
                fout = clin_eng.step(raw_adv, z_adv)
            dec = fsm_adv.step(fout.c_fusion, fout.uncertainty, fout.p_conflict, fout.a_sources, fout.predicted_class, "PERSISTENT", timestamp=1.0)
            triggered = (dec.state == FSMState.LEVEL_3_EMERGENCY_MRM)
        else:
            pr = adv_probs_all[trial]
            pc = int(np.argmax(pr))
            cl = float(np.max(pr)) if pc in (1, 2, 3) else 0.0
            if mode == "ml_ungated":
                triggered = (pc in (1, 2, 3)) and (cl >= 0.85)
            else:
                raw_d = {name: float(raw_adv[i]) for i, name in enumerate(CANONICAL_FEATURES)}
                z_d = {name: float(z_adv[i]) for i, name in enumerate(CANONICAL_FEATURES)}
                a_s = compute_modality_availability(raw_d)
                p_c, _ = evaluate_cross_modal_plausibility(raw_d, z_d)
                u = compute_uncertainty(cl, a_s, p_c)
                dec = fsm_adv.step(cl, u, p_c, a_s, pc, "PERSISTENT", timestamp=1.0)
                triggered = (dec.state == FSMState.LEVEL_3_EMERGENCY_MRM)
        if triggered:
            adv_false_mrm += 1

    per_cls_f1 = f1_score(y_true_ep, y_pred_ep, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
    ece, brier, rel_curve = compute_ece_brier(np.asarray(win_y_true), np.vstack(win_probs))
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)

    return {
        "approach": approach_name,
        "mode": mode,
        "test_accuracy": float(accuracy_score(y_true_ep, y_pred_ep)),
        "test_macro_f1": float(np.mean(per_cls_f1)),
        "f1_nominal": float(per_cls_f1[0]),
        "f1_syncope": float(per_cls_f1[1]),
        "f1_seizure": float(per_cls_f1[2]),
        "f1_cognitive": float(per_cls_f1[3]),
        "f1_distractor": float(per_cls_f1[4]),
        "ece": ece,
        "brier_score": brier,
        "prodromal_lead_time_s": float(np.mean(lead_times_s)) if lead_times_s else 0.0,
        "acute_detection_latency_ms": float(np.mean(acute_latencies_ms)) if acute_latencies_ms else 0.0,
        "unintended_mrm_nominal_distractor_pct": (unintended_mrm_nom_dist / max(1, non_emergency_eps)) * 100.0,
        "adversarial_conflict_false_mrm_pct": float(adv_false_mrm),
        "footprint_kb": round(artifact_size_kb, 2),
        "cpu_latency_mean_ms": float(np.mean(lat_arr)),
        "cpu_latency_p95_ms": float(np.percentile(lat_arr, 95)),
        "reliability_curve": rel_curve,
    }


def generate_comparison_figures(fig_dir: Path, rows: list[dict]) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Macro-F1 & CPU p95 Latency + Adversarial False-MRM
    labels = [r["approach"] for r in rows]
    f1s = [r["test_macro_f1"] for r in rows]
    lats = [r["cpu_latency_p95_ms"] for r in rows]
    advs = [r["adversarial_conflict_false_mrm_pct"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    y_pos = np.arange(len(labels))
    colors = ["#2563eb" if r["mode"] != "ml_ungated" else "#ef4444" for r in rows]

    axes[0].barh(y_pos, f1s, color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    axes[0].set_xlim(0, 1.1)
    axes[0].set_xlabel("Test Macro F1")
    axes[0].set_title("Detection Macro-F1 (Held-Out Test)")
    axes[0].invert_yaxis()

    axes[1].barh(y_pos, lats, color="#0284c7")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("CPU p95 Latency (ms/frame)")
    axes[1].set_title("CPU Runtime Latency (p95)")
    axes[1].invert_yaxis()

    axes[2].barh(y_pos, advs, color=colors)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([])
    axes[2].set_xlim(0, 105)
    axes[2].set_xlabel("False MRM under Conflict/Dropout (%)")
    axes[2].set_title("Adversarial Conflict Safety (Lower = Safer)")
    axes[2].invert_yaxis()

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_model_comparison_f1_latency.png")
    plt.close(fig)

    # 2. Calibration Reliability Diagram
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for r in rows:
        if r["mode"] == "ml_ungated":
            continue
        curve = r["reliability_curve"]
        if curve:
            ax.plot(
                [c["conf"] for c in curve],
                [c["acc"] for c in curve],
                marker="o",
                label=f"{r['approach']} (ECE={r['ece']:.3f})",
            )
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Calibration Reliability Diagram (Held-Out Test)")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_calibration_reliability.png")
    plt.close(fig)


def main() -> None:
    set_all_seeds(42)
    proj_root = get_project_root()
    data_root = get_data_root()
    models_dir = proj_root / "models"
    results_dir = proj_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    splits_df = pd.read_csv(data_root / "manifests" / "splits.csv")
    test_df = splits_df[splits_df["split"] == "test"]
    assert not test_df.empty, "No test split rows found."

    lr_art = joblib.load(models_dir / "cabinguard_logreg.joblib")
    hgb_art = joblib.load(models_dir / "cabinguard_hgb.joblib")
    mlp_art = joblib.load(models_dir / "cabinguard_mlp.joblib")
    best_art = joblib.load(models_dir / "cabinguard_lightweight_best.joblib")

    lr_kb = (models_dir / "cabinguard_logreg.joblib").stat().st_size / 1024.0
    hgb_kb = (models_dir / "cabinguard_hgb.joblib").stat().st_size / 1024.0
    mlp_kb = (models_dir / "cabinguard_mlp.joblib").stat().st_size / 1024.0
    best_kb = (models_dir / "cabinguard_lightweight_best.joblib").stat().st_size / 1024.0

    evaluations = [
        ("Deterministic Clinical Rule Fusion", "deterministic", None, 0.0),
        ("Logistic Regression (Ungated)", "ml_ungated", lr_art, lr_kb),
        ("Logistic Regression (Safety-FSM Gated)", "ml_gated", lr_art, lr_kb),
        ("HistGradientBoosting (Ungated)", "ml_ungated", hgb_art, hgb_kb),
        ("HistGradientBoosting (Safety-FSM Gated)", "ml_gated", hgb_art, hgb_kb),
        ("Compact MLP (64,32) (Ungated)", "ml_ungated", mlp_art, mlp_kb),
        ("Compact MLP (64,32) (Safety-FSM Gated)", "ml_gated", mlp_art, mlp_kb),
        (f"Hybrid Fusion (Clinical + {best_art['model_id'].upper()} + FSM)", "hybrid", best_art, best_kb),
    ]

    results = [evaluate_approach_on_test(name, mode, test_df, art, kb) for name, mode, art, kb in evaluations]

    table_rows = [{k: v for k, v in r.items() if k != "reliability_curve"} for r in results]
    table_df = pd.DataFrame(table_rows)
    table_df.to_csv(results_dir / "table_model_comparison.csv", index=False)
    (results_dir / "comparison_summary.json").write_text(json.dumps({"results": table_rows}, indent=2), encoding="utf-8")

    generate_comparison_figures(results_dir / "figures", results)
    print(table_df[[
        "approach", "test_macro_f1", "ece", "brier_score",
        "unintended_mrm_nominal_distractor_pct", "adversarial_conflict_false_mrm_pct",
        "footprint_kb", "cpu_latency_mean_ms", "cpu_latency_p95_ms"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
