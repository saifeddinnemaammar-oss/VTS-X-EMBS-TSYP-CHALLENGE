"""
Cross-Modal Physical Plausibility & Conflict Detection for CABINGUARD-ADI.

Flags P_conflict = 1.0 on physical contradictions:
1. Optical syncopal slump (|head_pitch| > 45 deg) simultaneous with full
   lumbar seat contact (lumbar_contact > 0.85).
2. Severe optical spoofing / camera blinding (|head_pitch| > 60 deg or
   perclos >= 0.95 with extreme gaze instability) contradicted by active
   nominal cardiac, seat, and EPS steering control telemetry.
"""
from __future__ import annotations
import numpy as np

HEAD_SLUMP_DEG_THRESHOLD = 45.0
OPTICAL_BLIND_PITCH_DEG = 60.0
LUMBAR_CONTACT_HIGH = 0.85


def evaluate_cross_modal_plausibility(
    feature_dict: dict[str, float],
    z_dict: dict[str, float] | None = None,
) -> tuple[float, list[str]]:
    """
    Evaluate cross-modal physical plausibility.

    Returns
    -------
    (p_conflict, reasons) : p_conflict in {0.0, 1.0}, reasons is list of triggered rule IDs.
    """
    reasons: list[str] = []

    head_pitch = feature_dict.get("head_pitch", np.nan)
    lumbar_contact = feature_dict.get("lumbar_contact", np.nan)
    perclos = feature_dict.get("perclos", np.nan)
    steering_torque = feature_dict.get("steering_torque", np.nan)
    steering_torque_rate = feature_dict.get("steering_torque_rate", np.nan)
    conflict_flag = feature_dict.get("conflict_flag", np.nan)

    # Explicit sensor-level conflict flag if already asserted
    if conflict_flag is not None and not np.isnan(conflict_flag) and conflict_flag >= 1.0:
        reasons.append("explicit_conflict_flag")

    # Rule 1: Optical syncopal slump simultaneous with full lumbar seat contact (> 85%)
    if (
        head_pitch is not None
        and lumbar_contact is not None
        and not np.isnan(head_pitch)
        and not np.isnan(lumbar_contact)
    ):
        if abs(head_pitch) > HEAD_SLUMP_DEG_THRESHOLD and lumbar_contact > LUMBAR_CONTACT_HIGH:
            reasons.append("optical_slump_vs_lumbar_contact")

    # Rule 2: Severe optical spoofing/blinding contradicted by nominal cardiac/seat/EPS telemetry
    if z_dict is not None:
        z_hr = z_dict.get("heart_rate", np.nan)
        optical_extreme = (
            (perclos is not None and not np.isnan(perclos) and perclos >= 0.95)
            and (head_pitch is not None and not np.isnan(head_pitch) and abs(head_pitch) > OPTICAL_BLIND_PITCH_DEG)
        )
        telemetry_nominal_active = (
            (z_hr is not None and not np.isnan(z_hr) and abs(z_hr) < 0.8)
            and (lumbar_contact is not None and not np.isnan(lumbar_contact) and lumbar_contact > LUMBAR_CONTACT_HIGH)
            and (
                steering_torque is not None
                and not np.isnan(steering_torque)
                and abs(steering_torque) > 0.5
            )
            and (
                steering_torque_rate is not None
                and not np.isnan(steering_torque_rate)
                and abs(steering_torque_rate) > 1.0
            )
        )
        if optical_extreme and telemetry_nominal_active:
            reasons.append("optical_spoofing_vs_nominal_telemetry")

    p_conflict = 1.0 if reasons else 0.0
    return p_conflict, reasons
