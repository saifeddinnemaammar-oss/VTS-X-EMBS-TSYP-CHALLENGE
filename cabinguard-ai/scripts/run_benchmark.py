"""
Reproducible Benchmarking & Adversarial Test Suite for CABINGUARD-ADI.

Evaluates on real prepared episodes + controlled fault/attack injections:
1. Signal Conditioning: BCG/SCG SNR gain (dB) & Heart Rate MAE (BPM) before vs.
   after 4th-order Butterworth (0.3-15 Hz) + 32-tap NLMS vibration cancellation.
2. Calibration Impact: False-alarm reduction with 60s median/MAD empirical Bayes
   shrinkage (kappa=300) vs. uncalibrated population thresholds.
3. Detection & Latency: Per-class Precision, Recall, F1-Score, Prodromal Lead
   Time (s), Acute Detection Latency (ms), Unintended MRM Braking Rate (%),
   and end-to-end EPU frame runtime latency (ms: mean, median, p95, p99).
4. Safety & Cybersecurity Fault Injection: Seizure LockEPS lockout rate (%),
   Fail-Silent abstention rate on physical conflict & sensor dropout (A_sources < 0.50),
   and SecOC replay/tamper/unauthorized-ID rejection rate (%) + gateway latency (us).

Exports structured JSON/CSV tables and Matplotlib figures into results/.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from cabinguard.datasets.schema import CANONICAL_FEATURES, N_FEATURES, SCENARIO_CLASSES
from cabinguard.datasets.canonical_mapper import FEAT_IDX
from cabinguard.preprocessing.calibration import FeatureCalibrator
from cabinguard.preprocessing.filtering import butterworth_bandpass, compute_snr, nlms_adaptive_filter
from cabinguard.preprocessing.physiological import estimate_heart_rate_from_peaks
from cabinguard.fusion import MultimodalFusionEngine, TrajectoryState
from cabinguard.decision import DeterministicSafetyFSM, FSMState, check_valid_override
from cabinguard.security import ESCGatewayVerifier, SecOCCANFDFrame, VerificationStatus, VirtualHSM
from cabinguard.utils.hardware import detect_hardware
from cabinguard.utils.paths import get_data_root, get_project_root
from cabinguard.utils.seed import set_all_seeds


def benchmark_signal_conditioning(seed: int = 42) -> dict:
    """Measure SNR gain (dB) and Heart Rate MAE (BPM) before vs after NLMS + Butterworth."""
    rng = np.random.default_rng(seed)
    fs = 100.0
    t = np.arange(0, 15.0, 1.0 / fs)
    snr_before_list, snr_after_list = [], []
    hr_err_before, hr_err_after = [], []

    for trial in range(25):
        true_hr_bpm = float(rng.uniform(58.0, 96.0))
        f_hr = true_hr_bpm / 60.0
        # Clean cardiac BCG waveform (fundamental + 2nd harmonic)
        clean_bcg = 0.6 * np.sin(2 * np.pi * f_hr * t) + 0.25 * np.sin(2 * np.pi * 2 * f_hr * t)
        # Correlated chassis vibration (road + engine harmonics)
        vib_ref = (
            1.2 * np.sin(2 * np.pi * 11.5 * t + rng.uniform(0, 2 * np.pi))
            + 0.8 * np.sin(2 * np.pi * 18.0 * t)
            + rng.normal(0, 0.7, size=len(t))
        )
        noisy = clean_bcg + 0.85 * vib_ref

        snr_before = compute_snr(clean_bcg[300:], noisy[300:])
        s_hat, _ = nlms_adaptive_filter(noisy, vib_ref, M=32, mu=0.05, epsilon=1e-6)
        s_filt = butterworth_bandpass(s_hat, fs=fs, lowcut=0.3, highcut=15.0, order=4)
        snr_after = compute_snr(clean_bcg[300:], s_filt[300:])

        hr_raw = estimate_heart_rate_from_peaks(noisy[300:], fs=fs)
        hr_clean = estimate_heart_rate_from_peaks(s_filt[300:], fs=fs)

        snr_before_list.append(snr_before)
        snr_after_list.append(snr_after)
        if np.isfinite(hr_raw):
            hr_err_before.append(abs(hr_raw - true_hr_bpm))
        if np.isfinite(hr_clean):
            hr_err_after.append(abs(hr_clean - true_hr_bpm))

    return {
        "n_trials": 25,
        "snr_before_db_mean": float(np.mean(snr_before_list)),
        "snr_after_db_mean": float(np.mean(snr_after_list)),
        "snr_gain_db_mean": float(np.mean(np.array(snr_after_list) - np.array(snr_before_list))),
        "hr_mae_before_bpm": float(np.mean(hr_err_before)) if hr_err_before else float("nan"),
        "hr_mae_after_bpm": float(np.mean(hr_err_after)) if hr_err_after else float("nan"),
        "snr_before_samples": snr_before_list,
        "snr_after_samples": snr_after_list,
    }


def benchmark_calibration_impact(splits_df: pd.DataFrame) -> dict:
    """
    Compare false-alarm rate (|z| >= 2.0 on NOMINAL subject-shifted streams)
    with uncalibrated population thresholds vs 60s median/MAD empirical Bayes shrinkage.
    """
    nom_rows = splits_df[splits_df["scenario_class"] == 0]
    rng = np.random.default_rng(123)
    uncal_fa_rates, cal_fa_rates = [], []

    pop_c = {"head_pitch": 0.0, "heart_rate": 72.0, "gaze_stability": 0.20}
    pop_s = {"head_pitch": 6.0, "heart_rate": 6.0, "gaze_stability": 0.15}

    for _, row in nom_rows.iterrows():
        npz = np.load(row["path"])
        raw = npz["raw"].astype(np.float64).copy()
        # Simulate individual anatomical baseline offset (e.g. tall driver + resting HR 86 bpm)
        raw[:, FEAT_IDX["head_pitch"]] += float(rng.uniform(14.0, 20.0))
        raw[:, FEAT_IDX["heart_rate"]] += float(rng.uniform(12.0, 18.0))

        # Uncalibrated population z-score
        z_uncal_pitch = np.abs(raw[:, FEAT_IDX["head_pitch"]] - pop_c["head_pitch"]) / pop_s["head_pitch"]
        z_uncal_hr = np.abs(raw[:, FEAT_IDX["heart_rate"]] - pop_c["heart_rate"]) / pop_s["heart_rate"]
        uncal_fa = float(np.mean((z_uncal_pitch >= 2.0) | (z_uncal_hr >= 2.0)))

        # 60s median/MAD empirical Bayes calibration (kappa=300, 1800 frames @ 30Hz)
        cal_stream = np.tile(raw, (5, 1))[:1800]
        cal = FeatureCalibrator(CANONICAL_FEATURES, kappa=300, fs=30.0)
        cal.fit(cal_stream, population_centers=pop_c, population_scales=pop_s)
        z_cal = np.vstack([cal.transform(raw[i]) for i in range(len(raw))])
        cal_fa = float(
            np.mean(
                (np.abs(z_cal[:, FEAT_IDX["head_pitch"]]) >= 2.0)
                | (np.abs(z_cal[:, FEAT_IDX["heart_rate"]]) >= 2.0)
            )
        )
        uncal_fa_rates.append(uncal_fa)
        cal_fa_rates.append(cal_fa)

    mean_uncal = float(np.mean(uncal_fa_rates)) * 100.0
    mean_cal = float(np.mean(cal_fa_rates)) * 100.0
    rel_red = ((mean_uncal - mean_cal) / max(mean_uncal, 1e-6)) * 100.0
    return {
        "n_nominal_episodes": len(nom_rows),
        "uncalibrated_false_alarm_pct": mean_uncal,
        "calibrated_false_alarm_pct": mean_cal,
        "relative_false_alarm_reduction_pct": rel_red,
    }


def benchmark_detection_and_latency(splits_df: pd.DataFrame) -> dict:
    """
    Evaluate MultimodalFusionEngine + DeterministicSafetyFSM across test/val episodes.
    Measures per-class P/R/F1, Prodromal Lead Time, Acute Detection Latency,
    Unintended MRM Braking Rate, and per-frame EPU runtime latency.
    """
    eval_df = splits_df[splits_df["split"].isin(["test", "val"])]
    if eval_df.empty:
        eval_df = splits_df

    y_true, y_pred = [], []
    epu_latencies_ms = []
    prodromal_lead_times_s = []
    acute_latencies_ms = []
    unintended_mrm_count = 0
    non_emergency_episodes = 0

    for _, row in eval_df.iterrows():
        npz = np.load(row["path"])
        raw = npz["raw"].astype(np.float64)
        z = npz["z"].astype(np.float64)
        true_cls = int(row["scenario_class"])

        engine = MultimodalFusionEngine(CANONICAL_FEATURES, window_seconds=3.0, fps=30.0)
        fsm = DeterministicSafetyFSM(handshake_timeout_s=4.0)

        first_l2_t = None
        first_l3_t = None
        acute_onset_t = 5.0  # nominal onset of acute window in 12s episode
        episode_preds = []

        for f_idx in range(len(raw)):
            ts = f_idx / 30.0
            t0 = time.perf_counter_ns()
            fout = engine.step(raw[f_idx], z[f_idx])
            dec = fsm.step(
                c_fusion=fout.c_fusion,
                uncertainty=fout.uncertainty,
                p_conflict=fout.p_conflict,
                a_sources=fout.a_sources,
                predicted_class=fout.predicted_class,
                temporal_state=fout.trajectory_state,
                steering_torque_nm=raw[f_idx, FEAT_IDX["steering_torque"]],
                steering_torque_rate_nm_s=raw[f_idx, FEAT_IDX["steering_torque_rate"]],
                timestamp=ts,
            )
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            epu_latencies_ms.append(dt_ms)

            if f_idx >= 120:  # post-baseline window
                episode_preds.append(fout.predicted_class)
            if dec.state == FSMState.LEVEL_2_PRODROMAL_VERIFY and first_l2_t is None:
                first_l2_t = ts
            if dec.state == FSMState.LEVEL_3_EMERGENCY_MRM and first_l3_t is None:
                first_l3_t = ts

        # Episode-level predicted class (mode over post-baseline frames, preferring non-zero if emergency triggered)
        if episode_preds:
            vals, counts = np.unique(episode_preds, return_counts=True)
            pred_cls = int(vals[np.argmax(counts)])
        else:
            pred_cls = 0

        y_true.append(true_cls)
        y_pred.append(pred_cls)

        if true_cls in (0, 4):
            non_emergency_episodes += 1
            if first_l3_t is not None:
                unintended_mrm_count += 1
        else:
            if first_l2_t is not None and first_l2_t < acute_onset_t:
                prodromal_lead_times_s.append(acute_onset_t - first_l2_t)
            if first_l3_t is not None:
                acute_latencies_ms.append(max(0.0, (first_l3_t - acute_onset_t) * 1000.0))

    labels = [0, 1, 2, 3, 4]
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = []
    for i, cid in enumerate(labels):
        per_class.append({
            "class_id": cid,
            "class_name": SCENARIO_CLASSES[cid],
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1_score": float(f1[i]),
            "support": int(sup[i]),
        })

    lat_arr = np.asarray(epu_latencies_ms, dtype=np.float64)
    return {
        "n_episodes": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "prodromal_lead_time_s_mean": float(np.mean(prodromal_lead_times_s)) if prodromal_lead_times_s else 0.0,
        "acute_detection_latency_ms_mean": float(np.mean(acute_latencies_ms)) if acute_latencies_ms else 0.0,
        "unintended_mrm_braking_rate_pct": (unintended_mrm_count / max(1, non_emergency_episodes)) * 100.0,
        "epu_latency_ms": {
            "mean": float(np.mean(lat_arr)),
            "median": float(np.median(lat_arr)),
            "p95": float(np.percentile(lat_arr, 95)),
            "p99": float(np.percentile(lat_arr, 99)),
        },
        "epu_latency_samples_ms": epu_latencies_ms[:2000],
    }


def benchmark_safety_and_security(seed: int = 42) -> dict:
    """
    Fault-injection & cybersecurity benchmarks:
      - Seizure LockEPS override lockout rate (%)
      - Fail-Silent abstention rate on physical conflict & sensor dropout (A_sources < 0.50)
      - SecOC replay / tamper / unauthorized-ID rejection rate (%) & gateway latency (us)
    """
    rng = np.random.default_rng(seed)

    # 1. Seizure LockEPS override lockout rate (50 trials with strong steering torque > 3 Nm)
    seizure_lock_ok = 0
    for _ in range(50):
        fsm = DeterministicSafetyFSM()
        d = fsm.step(
            c_fusion=0.91, uncertainty=0.14, p_conflict=0.0, a_sources=1.0,
            predicted_class=2, temporal_state=TrajectoryState.PERSISTENT,
            steering_torque_nm=float(rng.uniform(3.5, 8.0)),
            steering_torque_rate_nm_s=float(rng.uniform(1.0, 10.0)),
            timestamp=1.0,
        )
        if d.state == FSMState.LEVEL_3_EMERGENCY_MRM and d.lock_eps and not d.valid_override:
            seizure_lock_ok += 1

    # 2. Fail-Silent abstention on contradictory inputs & sensor dropout (A_sources < 0.50)
    fail_silent_ok = 0
    total_fault_trials = 100
    for i in range(total_fault_trials):
        engine = MultimodalFusionEngine(CANONICAL_FEATURES)
        fsm = DeterministicSafetyFSM()
        raw = np.zeros(N_FEATURES)
        z = np.zeros(N_FEATURES)
        if i < 50:
            # Contradictory optical slump (> 45 deg) + full lumbar contact (> 85%)
            raw[FEAT_IDX["head_pitch"]] = 55.0
            raw[FEAT_IDX["lumbar_contact"]] = 0.94
            raw[FEAT_IDX["heart_rate"]] = 72.0
            raw[FEAT_IDX["steering_torque"]] = 0.2
            z[FEAT_IDX["head_pitch"]] = 4.0
        else:
            # Sensor dropout: only 1 of 4 modality groups available (A_sources = 0.25 < 0.50)
            raw[:] = np.nan
            raw[FEAT_IDX["head_pitch"]] = 50.0
            z[FEAT_IDX["head_pitch"]] = 3.8
        fout = engine.step(raw, z)
        dec = fsm.step(
            c_fusion=fout.c_fusion, uncertainty=fout.uncertainty,
            p_conflict=fout.p_conflict, a_sources=fout.a_sources,
            predicted_class=fout.predicted_class, temporal_state=fout.trajectory_state,
            timestamp=1.0,
        )
        if dec.state == FSMState.FAIL_SILENT and dec.a_req_mps2 == 0.0:
            fail_silent_ok += 1

    # 3. SecOC CAN-FD 0x1B4 gateway verification (valid + replay + tamper + unauthorized ID)
    hsm = VirtualHSM()
    esc = ESCGatewayVerifier(key=hsm.shared_key)
    valid_acc = 0
    replay_rej, tamper_rej, unauth_rej = 0, 0, 0
    latencies_us = []

    for _ in range(100):
        f = hsm.build_mrm_frame(a_req_mps2=-2.0, lock_eps=True)
        res_v = esc.verify(f)
        latencies_us.append(res_v.latency_us)
        if res_v.accepted:
            valid_acc += 1

        # Replay
        res_r = esc.verify(f)
        latencies_us.append(res_r.latency_us)
        if not res_r.accepted and res_r.status == VerificationStatus.REJECTED_REPLAY_OR_STALE_FV:
            replay_rej += 1

        # Bit-tampered payload
        f2 = hsm.build_mrm_frame(a_req_mps2=-2.0, lock_eps=False)
        tampered = SecOCCANFDFrame(
            can_id=f2.can_id, payload=b"\xff" * 8, fv_lsb=f2.fv_lsb,
            mac_28bit=f2.mac_28bit, full_fv=f2.full_fv, a_req_mps2=0.0, lock_eps=False,
        )
        res_t = esc.verify(tampered)
        latencies_us.append(res_t.latency_us)
        if not res_t.accepted and res_t.status == VerificationStatus.REJECTED_INVALID_MAC:
            tamper_rej += 1

        # Unauthorized CAN ID
        f_bad = hsm.build_mrm_frame(a_req_mps2=-2.0, lock_eps=False, can_id=0x3E1)
        res_u = esc.verify(f_bad)
        latencies_us.append(res_u.latency_us)
        if not res_u.accepted and res_u.status == VerificationStatus.REJECTED_UNAUTHORIZED_ID:
            unauth_rej += 1

    lat_u = np.asarray(latencies_us, dtype=np.float64)
    return {
        "seizure_lock_eps_rate_pct": (seizure_lock_ok / 50.0) * 100.0,
        "fail_silent_abstention_rate_pct": (fail_silent_ok / total_fault_trials) * 100.0,
        "secoc_valid_acceptance_pct": float(valid_acc),
        "secoc_replay_rejection_pct": float(replay_rej),
        "secoc_tamper_rejection_pct": float(tamper_rej),
        "secoc_unauthorized_id_rejection_pct": float(unauth_rej),
        "secoc_gateway_latency_us_mean": float(np.mean(lat_u)),
        "secoc_gateway_latency_us_p95": float(np.percentile(lat_u, 95)),
        "secoc_latency_samples_us": latencies_us,
    }


def generate_figures(fig_dir: Path, sig: dict, cal: dict, det: dict, sec: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Confusion Matrix
    cm = np.array(det["confusion_matrix"])
    names = [SCENARIO_CLASSES[i].replace("_", "\n") for i in range(5)]
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("CABINGUARD-ADI Multimodal Confusion Matrix")
    for r in range(5):
        for c in range(5):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    color="white" if cm[r, c] > cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png")
    plt.close(fig)

    # 2. Per-class F1
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    cls_names = [x["class_name"] for x in det["per_class"]]
    f1s = [x["f1_score"] for x in det["per_class"]]
    bars = ax.bar(cls_names, f1s, color=["#2563eb", "#dc2626", "#9333ea", "#ea580c", "#16a34a"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1-Score")
    ax.set_title("Per-Class Detection F1-Score")
    plt.xticks(rotation=15, ha="right", fontsize=8)
    for b, v in zip(bars, f1s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_class_f1.png")
    plt.close(fig)

    # 3. BCG SNR Conditioning
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.boxplot([sig["snr_before_samples"], sig["snr_after_samples"]],
               tick_labels=["Raw EMFi/BCG", "Butterworth + 32-tap NLMS"])
    ax.set_ylabel("SNR (dB)")
    ax.set_title(f"BCG Signal Conditioning (Mean Gain: +{sig['snr_gain_db_mean']:.2f} dB)")
    fig.tight_layout()
    fig.savefig(fig_dir / "bcg_snr_conditioning.png")
    plt.close(fig)

    # 4. Calibration False-Alarm Impact
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    vals = [cal["uncalibrated_false_alarm_pct"], cal["calibrated_false_alarm_pct"]]
    bars = ax.bar(["Uncalibrated\nPopulation", "60s Median/MAD\nShrinkage (k=300)"], vals, color=["#ef4444", "#10b981"])
    ax.set_ylabel("False-Alarm Rate (%)")
    ax.set_title("Personalized Calibration Impact on Nominal False Alarms")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration_false_alarm.png")
    plt.close(fig)

    # 5. EPU Runtime Latency Distribution
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.hist(det["epu_latency_samples_ms"], bins=40, color="#0284c7", edgecolor="white")
    ax.axvline(det["epu_latency_ms"]["p95"], color="#dc2626", linestyle="--",
               label=f"p95 = {det['epu_latency_ms']['p95']:.3f} ms")
    ax.set_xlabel("Frame Processing Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title("EPU End-to-End Frame Latency Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "epu_latency_distribution.png")
    plt.close(fig)

    # 6. SecOC Verification Latency
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.hist(sec["secoc_latency_samples_us"], bins=40, color="#7c3aed", edgecolor="white")
    ax.axvline(sec["secoc_gateway_latency_us_p95"], color="#dc2626", linestyle="--",
               label=f"p95 = {sec['secoc_gateway_latency_us_p95']:.1f} us")
    ax.set_xlabel("ESC Gateway Verification Latency (us)")
    ax.set_ylabel("Count")
    ax.set_title("AUTOSAR SecOC CAN-FD 0x1B4 Verification Latency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "secoc_verification_latency.png")
    plt.close(fig)


def main() -> None:
    set_all_seeds(42)
    proj_root = get_project_root()
    data_root = get_data_root()
    results_dir = proj_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    splits_csv = data_root / "manifests" / "splits.csv"
    if not splits_csv.exists():
        raise FileNotFoundError(f"Missing {splits_csv}. Run scripts/fetch_and_prepare_data.py first.")
    splits_df = pd.read_csv(splits_csv)

    sig = benchmark_signal_conditioning(seed=42)
    cal = benchmark_calibration_impact(splits_df)
    det = benchmark_detection_and_latency(splits_df)
    sec = benchmark_safety_and_security(seed=42)
    hw = detect_hardware()

    # Export CSV tables
    pd.DataFrame(det["per_class"]).to_csv(results_dir / "classification_per_class.csv", index=False)
    pd.DataFrame([{k: v for k, v in sig.items() if not isinstance(v, list)}]).to_csv(
        results_dir / "signal_conditioning.csv", index=False
    )
    pd.DataFrame([cal]).to_csv(results_dir / "calibration_impact.csv", index=False)
    pd.DataFrame([{k: v for k, v in sec.items() if not isinstance(v, list)}]).to_csv(
        results_dir / "safety_and_security.csv", index=False
    )
    pd.DataFrame([{
        "epu_mean_ms": det["epu_latency_ms"]["mean"],
        "epu_median_ms": det["epu_latency_ms"]["median"],
        "epu_p95_ms": det["epu_latency_ms"]["p95"],
        "epu_p99_ms": det["epu_latency_ms"]["p99"],
        "secoc_mean_us": sec["secoc_gateway_latency_us_mean"],
        "secoc_p95_us": sec["secoc_gateway_latency_us_p95"],
    }]).to_csv(results_dir / "latency_summary.csv", index=False)

    generate_figures(results_dir / "figures", sig, cal, det, sec)

    summary = {
        "hardware": hw,
        "signal_conditioning": {k: v for k, v in sig.items() if not isinstance(v, list)},
        "calibration_impact": cal,
        "detection": {k: v for k, v in det.items() if k != "epu_latency_samples_ms"},
        "safety_and_security": {k: v for k, v in sec.items() if k != "secoc_latency_samples_us"},
    }
    (results_dir / "benchmark_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "snr_gain_db": round(sig["snr_gain_db_mean"], 2),
        "hr_mae_after_bpm": round(sig["hr_mae_after_bpm"], 2),
        "cal_fa_reduction_pct": round(cal["relative_false_alarm_reduction_pct"], 2),
        "macro_f1": round(det["macro_f1"], 4),
        "epu_p95_ms": round(det["epu_latency_ms"]["p95"], 3),
        "seizure_lock_eps_pct": sec["seizure_lock_eps_rate_pct"],
        "fail_silent_pct": sec["fail_silent_abstention_rate_pct"],
        "secoc_replay_rej_pct": sec["secoc_replay_rejection_pct"],
        "secoc_tamper_rej_pct": sec["secoc_tamper_rejection_pct"],
    }, indent=2))


if __name__ == "__main__":
    main()
