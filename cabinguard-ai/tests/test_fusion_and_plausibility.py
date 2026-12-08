import numpy as np
from cabinguard.datasets.schema import CANONICAL_FEATURES, N_FEATURES
from cabinguard.fusion import (
    CausalTemporalEngine,
    MultimodalFusionEngine,
    TrajectoryState,
    compute_uncertainty,
    evaluate_cross_modal_plausibility,
    WF,
    WA,
)


def test_uncertainty_equation():
    assert abs(WF - 0.65) < 1e-9
    assert abs(WA - 0.35) < 1e-9
    u = compute_uncertainty(c_fusion=0.8, a_sources=1.0, p_conflict=0.0)
    expected = 1.0 - (0.65 * 0.8 + 0.35 * 1.0 * 1.0)
    assert abs(u - expected) < 1e-9

    # Conflict forces A_sources term to 0
    u_conf = compute_uncertainty(c_fusion=0.8, a_sources=1.0, p_conflict=1.0)
    assert abs(u_conf - (1.0 - 0.65 * 0.8)) < 1e-9


def test_cross_modal_plausibility_conflict():
    # Optical slump (> 45 deg) + full lumbar contact (> 0.85) -> P_conflict = 1.0
    feats = {"head_pitch": 52.0, "lumbar_contact": 0.92}
    p_conf, reasons = evaluate_cross_modal_plausibility(feats)
    assert p_conf == 1.0
    assert "optical_slump_vs_lumbar_contact" in reasons

    # Genuine slump (lumbar contact drops to 0.15) -> no conflict
    feats_ok = {"head_pitch": 52.0, "lumbar_contact": 0.15}
    p_conf_ok, _ = evaluate_cross_modal_plausibility(feats_ok)
    assert p_conf_ok == 0.0


def test_causal_temporal_engine_states():
    engine = CausalTemporalEngine(n_features=N_FEATURES, window_seconds=3.0, fps=30.0)
    assert engine.window_frames == 90

    # Push 90 frames of persistent elevated z on feature 0 (> 80% above 2.0)
    for _ in range(90):
        z = np.zeros(N_FEATURES)
        z[0] = 2.8
        res = engine.update(z)
    assert res["overall_trajectory"] == TrajectoryState.PERSISTENT

    # Reset and test worsening ramp
    engine.reset()
    for i in range(60):
        z = np.zeros(N_FEATURES)
        z[0] = 0.05 * i  # ramps 0 -> 2.95
        res = engine.update(z)
    assert res["overall_trajectory"] in (TrajectoryState.WORSENING, TrajectoryState.PERSISTENT)


def test_fusion_engine_syncope_vs_nominal():
    engine = MultimodalFusionEngine(CANONICAL_FEATURES, window_seconds=3.0, fps=30.0)
    raw = np.zeros(N_FEATURES)
    raw[0] = 5.0    # head_pitch
    raw[9] = 0.9    # lumbar_contact
    raw[11] = 72.0  # heart_rate
    raw[15] = 0.2   # steering_torque
    z = np.zeros(N_FEATURES)
    out = engine.step(raw, z)
    assert out.predicted_class == 0
    assert out.c_fusion < 0.60
    assert out.p_conflict == 0.0
    assert out.a_sources == 1.0

    # Syncope acute pattern
    engine.reset()
    raw_syn = raw.copy()
    raw_syn[0] = 55.0   # slump
    raw_syn[9] = 0.15   # low lumbar contact (consistent with slump)
    z_syn = np.zeros(N_FEATURES)
    z_syn[0] = 4.0      # head_pitch z
    z_syn[9] = -3.8     # lumbar_contact z
    z_syn[11] = -3.0    # heart_rate drop z
    for _ in range(85):
        out_syn = engine.step(raw_syn, z_syn)
    assert out_syn.predicted_class == 1  # SYNCOPE
    assert out_syn.c_fusion >= 0.85
    assert out_syn.p_conflict == 0.0
