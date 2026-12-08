import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from cabinguard.datasets.schema import CANONICAL_FEATURES, N_FEATURES
from cabinguard.datasets.canonical_mapper import FEAT_IDX
from cabinguard.decision import DeterministicSafetyFSM, FSMState
from cabinguard.fusion import (
    CausalWindowFeatureExtractor,
    N_WINDOW_FEATURES,
    compute_modality_availability,
    compute_uncertainty,
    evaluate_cross_modal_plausibility,
)
from cabinguard.utils.paths import get_data_root, get_project_root


def test_zero_overlap_across_train_val_test():
    splits_csv = get_data_root() / "manifests" / "splits.csv"
    assert splits_csv.exists()
    df = pd.read_csv(splits_csv)
    df["group_key"] = (
        df["source_dataset"].astype(str)
        + "|"
        + df["source_subject_id"].astype(str)
        + "|"
        + df["source_session_id"].astype(str)
    )
    train_groups = set(df[df["split"] == "train"]["group_key"])
    val_groups = set(df[df["split"] == "val"]["group_key"])
    test_groups = set(df[df["split"] == "test"]["group_key"])
    assert len(train_groups & val_groups) == 0
    assert len(train_groups & test_groups) == 0
    assert len(val_groups & test_groups) == 0


def test_saved_joblib_model_loads_and_runs_under_5ms():
    best_path = get_project_root() / "models" / "cabinguard_lightweight_best.joblib"
    assert best_path.exists(), f"Missing {best_path}"
    art = joblib.load(best_path)
    model = art["calibrated_model"]

    x = np.zeros((1, N_WINDOW_FEATURES), dtype=np.float64)
    # Warmup
    _ = model.predict_proba(x)

    latencies = []
    for _ in range(50):
        t0 = time.perf_counter_ns()
        probs = model.predict_proba(x)
        latencies.append((time.perf_counter_ns() - t0) / 1e6)
    assert probs.shape == (1, 5)
    assert float(np.mean(latencies)) < 5.0


def test_safety_fsm_prevents_mrm_under_conflict_even_with_high_ml_confidence():
    best_path = get_project_root() / "models" / "cabinguard_lightweight_best.joblib"
    art = joblib.load(best_path)
    model = art["calibrated_model"]

    # Contradictory sensor state: optical slump (>45 deg) + full lumbar contact (>85%)
    raw = np.zeros(N_FEATURES, dtype=np.float64)
    raw[FEAT_IDX["head_pitch"]] = 55.0
    raw[FEAT_IDX["lumbar_contact"]] = 0.95
    raw[FEAT_IDX["heart_rate"]] = 72.0
    raw[FEAT_IDX["steering_torque"]] = 0.2

    z = np.zeros(N_FEATURES, dtype=np.float64)
    z[FEAT_IDX["head_pitch"]] = 4.5
    z[FEAT_IDX["lumbar_contact"]] = -3.2
    z[FEAT_IDX["heart_rate"]] = -3.0

    ext = CausalWindowFeatureExtractor()
    for _ in range(90):
        fv = ext.update(z, raw_frame=raw)
    probs = model.predict_proba(fv.reshape(1, -1))[0]
    pred_cls = int(np.argmax(probs))
    c_learned = float(np.max(probs))

    raw_d = {name: float(raw[i]) for i, name in enumerate(CANONICAL_FEATURES)}
    z_d = {name: float(z[i]) for i, name in enumerate(CANONICAL_FEATURES)}
    a_src = compute_modality_availability(raw_d)
    p_conf, _ = evaluate_cross_modal_plausibility(raw_d, z_d)
    assert p_conf == 1.0

    u = compute_uncertainty(c_learned, a_src, p_conf)
    fsm = DeterministicSafetyFSM()
    dec = fsm.step(c_learned, u, p_conf, a_src, pred_cls, "PERSISTENT", timestamp=1.0)
    assert dec.state == FSMState.FAIL_SILENT
    assert dec.a_req_mps2 == 0.0
