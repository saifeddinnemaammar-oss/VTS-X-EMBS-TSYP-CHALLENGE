from cabinguard.decision import (
    DeterministicSafetyFSM,
    FSMState,
    MRMAction,
    MRMSimulator,
    check_valid_override,
    HANDSHAKE_TIMEOUT_S,
)
from cabinguard.fusion.temporal import TrajectoryState


def test_handshake_timeout_is_4_seconds():
    assert HANDSHAKE_TIMEOUT_S == 4.0


def test_fsm_fail_silent_conditions():
    fsm = DeterministicSafetyFSM()
    # Conflict == 1.0 -> FAIL_SILENT
    d = fsm.step(0.9, 0.2, p_conflict=1.0, a_sources=1.0, predicted_class=1, timestamp=1.0)
    assert d.state == FSMState.FAIL_SILENT
    assert d.action == MRMAction.FAIL_SILENT_YIELD
    assert d.a_req_mps2 == 0.0

    # Low availability < 0.50 -> FAIL_SILENT
    d = fsm.step(0.9, 0.2, p_conflict=0.0, a_sources=0.25, predicted_class=1, timestamp=2.0)
    assert d.state == FSMState.FAIL_SILENT

    # High uncertainty >= 0.60 -> FAIL_SILENT
    d = fsm.step(0.9, 0.65, p_conflict=0.0, a_sources=1.0, predicted_class=1, timestamp=3.0)
    assert d.state == FSMState.FAIL_SILENT


def test_fsm_cognitive_handshake_4s_escalation_and_override():
    fsm = DeterministicSafetyFSM()
    # Enter LEVEL 2 at t=10.0
    d1 = fsm.step(0.72, 0.35, 0.0, 1.0, predicted_class=1, temporal_state=TrajectoryState.WORSENING, timestamp=10.0)
    assert d1.state == FSMState.LEVEL_2_PRODROMAL_VERIFY
    assert d1.action == MRMAction.COGNITIVE_HANDSHAKE

    # At t=12.0 (2.0s elapsed), still in LEVEL 2
    d2 = fsm.step(0.72, 0.35, 0.0, 1.0, predicted_class=1, temporal_state=TrajectoryState.WORSENING, timestamp=12.0)
    assert d2.state == FSMState.LEVEL_2_PRODROMAL_VERIFY
    assert abs(d2.handshake_remaining_s - 2.0) < 1e-6

    # Valid steering override (|torque| > 3 Nm, |rate| < 15 Nm/s, not seizure) resets to LEVEL 1
    d_ov = fsm.step(
        0.72, 0.35, 0.0, 1.0, predicted_class=1,
        steering_torque_nm=4.2, steering_torque_rate_nm_s=5.0, timestamp=12.5,
    )
    assert d_ov.state == FSMState.LEVEL_1_NOMINAL
    assert d_ov.valid_override is True

    # Re-enter LEVEL 2 at t=20.0 and let 4.0s expire -> escalate C_fusion <- 0.96 -> LEVEL 3
    fsm.step(0.72, 0.35, 0.0, 1.0, predicted_class=1, timestamp=20.0)
    d_exp = fsm.step(0.72, 0.35, 0.0, 1.0, predicted_class=1, timestamp=24.0)
    assert d_exp.state == FSMState.LEVEL_3_EMERGENCY_MRM
    assert d_exp.escalated_from_handshake is True
    assert abs(d_exp.c_fusion - 0.96) < 1e-6
    assert d_exp.a_req_mps2 == -2.0
    assert d_exp.lock_eps is False


def test_fsm_seizure_lock_eps_and_no_steering_override():
    assert check_valid_override(5.0, 2.0, predicted_class=2, button_ack=False) is False
    assert check_valid_override(5.0, 2.0, predicted_class=1, button_ack=False) is True

    fsm = DeterministicSafetyFSM()
    d = fsm.step(
        c_fusion=0.90, uncertainty=0.15, p_conflict=0.0, a_sources=1.0,
        predicted_class=2, temporal_state=TrajectoryState.PERSISTENT,
        steering_torque_nm=6.0, steering_torque_rate_nm_s=2.0, timestamp=1.0,
    )
    assert d.state == FSMState.LEVEL_3_EMERGENCY_MRM
    assert d.lock_eps is True


def test_mrm_simulator_4_steps():
    sim = MRMSimulator(initial_speed_kmh=72.0, a_req_mps2=-2.0)  # 20 m/s
    for _ in range(350):  # 35s at 10 Hz
        st = sim.step(dt=0.1, mrm_triggered=True, lock_eps=False)
    assert st.step_phase == "PARKED_SAFE"
    assert st.speed_kmh == 0.0
    assert st.park_engaged is True
    assert st.epb_engaged is True
    assert st.doors_unlocked is True
    assert st.y_lateral_m > 3.0
