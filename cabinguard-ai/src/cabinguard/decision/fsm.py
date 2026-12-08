"""
Deterministic Safety Finite State Machine (FSM) for CABINGUARD-ADI.

Exact implementation of Algorithm 1:
  - FAIL_SILENT: P_conflict == 1.0 OR A_sources < 0.50 OR U_t >= 0.60
  - ValidOverride: (|tau_steer| > 3.0 Nm AND |tau_dot| < 15.0 Nm/s AND y_hat != SEIZURE) OR ButtonAck
  - LEVEL_1_NOMINAL: C_fusion < 0.60
  - LEVEL_2_PRODROMAL_VERIFY: 0.60 <= C_fusion < 0.85 AND U_t < 0.60
      Starts 4.0-second Cognitive Handshake timer (Timer_hs == 4.0 s).
      If Timer_hs >= 4.0 s without ValidOverride -> escalate C_fusion <- 0.96
      and transition to LEVEL_3_EMERGENCY_MRM.
  - LEVEL_3_EMERGENCY_MRM:
      (C_fusion >= 0.85 AND U_t < 0.30 AND Temporal in {PERSISTENT, WORSENING})
      OR expired 4.0 s Cognitive Handshake.
      Asserts LockEPS = True iff y_hat == SEIZURE (class 2).

SIMULATION LOGIC ONLY — does NOT interface with real vehicle hardware.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import time
from ..fusion.temporal import TrajectoryState

SEIZURE_CLASS = 2
HANDSHAKE_TIMEOUT_S = 4.0
C_LEVEL2_MIN = 0.60
C_LEVEL3_MIN = 0.85
C_ESCALATED = 0.96
U_FAIL_SILENT_MIN = 0.60
U_LEVEL3_MAX = 0.30
A_SOURCES_MIN = 0.50
STEER_TORQUE_OVERRIDE_NM = 3.0
STEER_RATE_OVERRIDE_NM_S = 15.0


class FSMState(str, Enum):
    LEVEL_1_NOMINAL = "LEVEL_1_NOMINAL"
    LEVEL_2_PRODROMAL_VERIFY = "LEVEL_2_PRODROMAL_VERIFY"
    LEVEL_3_EMERGENCY_MRM = "LEVEL_3_EMERGENCY_MRM"
    FAIL_SILENT = "FAIL_SILENT"


class MRMAction(str, Enum):
    NONE = "NONE"
    COGNITIVE_HANDSHAKE = "COGNITIVE_HANDSHAKE"
    EMERGENCY_MRM = "EMERGENCY_MRM"
    FAIL_SILENT_YIELD = "FAIL_SILENT_YIELD"


@dataclass
class FSMDecision:
    state: FSMState
    action: MRMAction
    c_fusion: float
    uncertainty: float
    p_conflict: float
    a_sources: float
    predicted_class: int
    timer_hs_s: float
    handshake_remaining_s: float
    valid_override: bool
    lock_eps: bool
    a_req_mps2: float
    escalated_from_handshake: bool
    timestamp: float


def check_valid_override(
    steering_torque_nm: float,
    steering_torque_rate_nm_s: float,
    predicted_class: int,
    button_ack: bool = False,
) -> bool:
    """
    ValidOverride iff:
      (|tau_steer| > 3.0 Nm AND |tau_dot| < 15.0 Nm/s AND y_hat != SEIZURE)
      OR ButtonAck == True
    """
    if button_ack:
        return True
    if predicted_class == SEIZURE_CLASS:
        return False
    return (
        abs(float(steering_torque_nm)) > STEER_TORQUE_OVERRIDE_NM
        and abs(float(steering_torque_rate_nm_s)) < STEER_RATE_OVERRIDE_NM_S
    )


class DeterministicSafetyFSM:
    """Algorithm 1: Deterministic Safety FSM for CABINGUARD-ADI."""

    def __init__(self, handshake_timeout_s: float = HANDSHAKE_TIMEOUT_S):
        self.handshake_timeout_s = float(handshake_timeout_s)
        self.state: FSMState = FSMState.LEVEL_1_NOMINAL
        self.handshake_start_time: float | None = None
        self.timer_hs_s: float = 0.0
        self.lock_eps: bool = False
        self.history: list[FSMDecision] = []

    def reset(self) -> None:
        self.state = FSMState.LEVEL_1_NOMINAL
        self.handshake_start_time = None
        self.timer_hs_s = 0.0
        self.lock_eps = False
        self.history.clear()

    def step(
        self,
        c_fusion: float,
        uncertainty: float,
        p_conflict: float,
        a_sources: float,
        predicted_class: int,
        temporal_state: TrajectoryState | str = TrajectoryState.NORMAL,
        steering_torque_nm: float = 0.0,
        steering_torque_rate_nm_s: float = 0.0,
        button_ack: bool = False,
        timestamp: float | None = None,
    ) -> FSMDecision:
        ts = float(time.monotonic() if timestamp is None else timestamp)
        traj = temporal_state if isinstance(temporal_state, TrajectoryState) else TrajectoryState(temporal_state)

        c_eff = float(c_fusion)
        u = float(uncertainty)
        p_conf = float(p_conflict)
        a_src = float(a_sources)
        pred_cls = int(predicted_class)

        valid_override = check_valid_override(
            steering_torque_nm=steering_torque_nm,
            steering_torque_rate_nm_s=steering_torque_rate_nm_s,
            predicted_class=pred_cls,
            button_ack=button_ack,
        )

        escalated_from_handshake = False

        # 1. Immediate FAIL_SILENT check
        if p_conf >= 1.0 or a_src < A_SOURCES_MIN or u >= U_FAIL_SILENT_MIN:
            self.state = FSMState.FAIL_SILENT
            self.handshake_start_time = None
            self.timer_hs_s = 0.0
            self.lock_eps = False
            decision = FSMDecision(
                state=self.state,
                action=MRMAction.FAIL_SILENT_YIELD,
                c_fusion=c_eff,
                uncertainty=u,
                p_conflict=p_conf,
                a_sources=a_src,
                predicted_class=pred_cls,
                timer_hs_s=0.0,
                handshake_remaining_s=self.handshake_timeout_s,
                valid_override=valid_override,
                lock_eps=False,
                a_req_mps2=0.0,
                escalated_from_handshake=False,
                timestamp=ts,
            )
            self.history.append(decision)
            return decision

        # 2. Valid driver override resets timer and returns to LEVEL_1_NOMINAL
        #    (unless already in LEVEL_3_EMERGENCY_MRM with seizure LockEPS)
        if valid_override and self.state != FSMState.LEVEL_3_EMERGENCY_MRM:
            self.state = FSMState.LEVEL_1_NOMINAL
            self.handshake_start_time = None
            self.timer_hs_s = 0.0
            self.lock_eps = False
            decision = FSMDecision(
                state=self.state,
                action=MRMAction.NONE,
                c_fusion=c_eff,
                uncertainty=u,
                p_conflict=p_conf,
                a_sources=a_src,
                predicted_class=pred_cls,
                timer_hs_s=0.0,
                handshake_remaining_s=self.handshake_timeout_s,
                valid_override=True,
                lock_eps=False,
                a_req_mps2=0.0,
                escalated_from_handshake=False,
                timestamp=ts,
            )
            self.history.append(decision)
            return decision

        # 3. Direct LEVEL_3_EMERGENCY_MRM condition
        direct_l3 = (
            c_eff >= C_LEVEL3_MIN
            and u < U_LEVEL3_MAX
            and traj in (TrajectoryState.PERSISTENT, TrajectoryState.WORSENING)
        )

        # 4. Check active Cognitive Handshake escalation if currently in LEVEL_2
        if self.state == FSMState.LEVEL_2_PRODROMAL_VERIFY and not direct_l3:
            if self.handshake_start_time is None:
                self.handshake_start_time = ts
            self.timer_hs_s = max(0.0, ts - self.handshake_start_time)
            if self.timer_hs_s >= self.handshake_timeout_s:
                c_eff = C_ESCALATED
                escalated_from_handshake = True

        # 5. State transitions
        if direct_l3 or escalated_from_handshake or self.state == FSMState.LEVEL_3_EMERGENCY_MRM:
            # Stay in LEVEL_3_EMERGENCY_MRM once entered unless FAIL_SILENT or explicit reset
            self.state = FSMState.LEVEL_3_EMERGENCY_MRM
            self.lock_eps = (pred_cls == SEIZURE_CLASS)
            action = MRMAction.EMERGENCY_MRM
            a_req = -2.0
            remaining = 0.0
        elif C_LEVEL2_MIN <= c_eff < C_LEVEL3_MIN and u < U_FAIL_SILENT_MIN:
            if self.state != FSMState.LEVEL_2_PRODROMAL_VERIFY:
                self.handshake_start_time = ts
                self.timer_hs_s = 0.0
            else:
                self.timer_hs_s = max(0.0, ts - (self.handshake_start_time or ts))
            self.state = FSMState.LEVEL_2_PRODROMAL_VERIFY
            self.lock_eps = False
            action = MRMAction.COGNITIVE_HANDSHAKE
            a_req = 0.0
            remaining = max(0.0, self.handshake_timeout_s - self.timer_hs_s)
        else:
            # C_fusion < 0.60 -> LEVEL_1_NOMINAL
            self.state = FSMState.LEVEL_1_NOMINAL
            self.handshake_start_time = None
            self.timer_hs_s = 0.0
            self.lock_eps = False
            action = MRMAction.NONE
            a_req = 0.0
            remaining = self.handshake_timeout_s

        decision = FSMDecision(
            state=self.state,
            action=action,
            c_fusion=c_eff,
            uncertainty=u,
            p_conflict=p_conf,
            a_sources=a_src,
            predicted_class=pred_cls,
            timer_hs_s=self.timer_hs_s,
            handshake_remaining_s=remaining,
            valid_override=valid_override,
            lock_eps=self.lock_eps,
            a_req_mps2=a_req,
            escalated_from_handshake=escalated_from_handshake,
            timestamp=ts,
        )
        self.history.append(decision)
        return decision
