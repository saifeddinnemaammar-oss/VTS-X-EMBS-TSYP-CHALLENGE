"""
Multimodal Fusion, Uncertainty & Etiology Classifier Engine for CABINGUARD-ADI.

Computes:
  - Directional deviations z_{i,s,t} = O_s * (x_{i,s,t} - c_tilde) / sigma_tilde
  - Severity bands: NORMAL (<2), ELEVATED (2..3), LARGE (3..4.5), EXTREME (>=4.5)
  - Etiology class probabilities (NOMINAL, SYNCOPE, SEIZURE, COGNITIVE_AUTONOMIC, DISTRACTOR)
  - Multimodal confidence C_{fusion,t} in [0, 1]
  - Valid sensor fraction A_{sources,t} in [0, 1]
  - Cross-modal conflict P_{conflict,t} in {0, 1}
  - Total uncertainty:
      U_t = 1 - (w_f * C_{fusion,t} + w_a * A_{sources,t} * (1 - P_{conflict,t}))
      with w_f = 0.65, w_a = 0.35
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from ..datasets.schema import CANONICAL_FEATURES, SCENARIO_CLASSES
from ..preprocessing.normalization import SeverityBand, classify_severity_array
from .temporal import CausalTemporalEngine, TrajectoryState
from .plausibility import evaluate_cross_modal_plausibility

WF: float = 0.65
WA: float = 0.35

# Modality groups mapped into CANONICAL_FEATURES for sensor availability A_sources
MODALITY_GROUPS: dict[str, list[str]] = {
    "optical": ["head_pitch", "head_roll", "head_velocity", "eye_closure", "perclos", "gaze_stability", "yawn_probability"],
    "seat_tactile": ["cop_y", "lumbar_contact", "quadrant_entropy"],
    "cardiorespiratory": ["heart_rate", "respiratory_rate", "ibi_variability", "bcg_quality"],
    "eps_steering": ["steering_torque", "steering_torque_rate"],
}


def compute_uncertainty(
    c_fusion: float,
    a_sources: float,
    p_conflict: float,
    wf: float = WF,
    wa: float = WA,
) -> float:
    """U_t = 1 - (wf * C_fusion_t + wa * A_sources_t * (1 - P_conflict_t))."""
    u = 1.0 - (wf * float(c_fusion) + wa * float(a_sources) * (1.0 - float(p_conflict)))
    return float(np.clip(u, 0.0, 1.0))


def compute_modality_availability(feature_dict: dict[str, float]) -> float:
    """
    Compute valid sensor fraction A_{sources,t} in [0, 1] across the 4 physical
    modality groups (optical, seat_tactile, cardiorespiratory, eps_steering).
    A modality group is valid if at least one of its channels is finite and non-NaN.
    """
    available_groups = 0
    for cols in MODALITY_GROUPS.values():
        if any(
            (c in feature_dict) and (feature_dict[c] is not None) and np.isfinite(feature_dict[c])
            for c in cols
        ):
            available_groups += 1
    return float(available_groups / len(MODALITY_GROUPS))


@dataclass
class FusionOutput:
    z_vector: np.ndarray
    severity_bands: np.ndarray
    trajectory_state: TrajectoryState
    etiology_probs: dict[int, float]
    predicted_class: int
    predicted_label: str
    c_fusion: float
    a_sources: float
    p_conflict: float
    conflict_reasons: list[str]
    uncertainty: float


class MultimodalFusionEngine:
    """
    Causal multimodal fusion & etiology classifier.
    Combines calibrated z-scores, 3.0 s causal temporal dynamics,
    cross-modal physical plausibility, and uncertainty quantification.
    """

    def __init__(
        self,
        feature_names: list[str] | None = None,
        window_seconds: float = 3.0,
        fps: float = 30.0,
        wf: float = WF,
        wa: float = WA,
    ):
        self.feature_names = feature_names or list(CANONICAL_FEATURES)
        self.feat_idx = {name: i for i, name in enumerate(self.feature_names)}
        self.temporal = CausalTemporalEngine(
            n_features=len(self.feature_names),
            window_seconds=window_seconds,
            fps=fps,
        )
        self.wf = wf
        self.wa = wa

    def reset(self) -> None:
        self.temporal.reset()

    def _get_z(self, z_vec: np.ndarray, name: str) -> float:
        idx = self.feat_idx.get(name)
        if idx is None or idx >= len(z_vec):
            return 0.0
        val = float(z_vec[idx])
        return val if np.isfinite(val) else 0.0

    def _get_raw(self, raw_vec: np.ndarray, name: str) -> float:
        idx = self.feat_idx.get(name)
        if idx is None or idx >= len(raw_vec):
            return float("nan")
        return float(raw_vec[idx])

    def step(
        self,
        raw_features: np.ndarray,
        z_vector: np.ndarray,
        availability_mask: np.ndarray | None = None,
    ) -> FusionOutput:
        """
        Process one causal frame (at 30 Hz) and produce multimodal fusion output.
        """
        raw_arr = np.asarray(raw_features, dtype=np.float64)
        z_arr = np.asarray(z_vector, dtype=np.float64)

        if availability_mask is not None:
            mask_bool = np.asarray(availability_mask, dtype=bool)
            z_masked = np.where(mask_bool, z_arr, np.nan)
        else:
            z_masked = z_arr

        # 1. Severity bands
        z_clean = np.where(np.isfinite(z_masked), z_masked, 0.0)
        severity_bands = classify_severity_array(z_clean)

        # 2. Causal temporal trajectory (W = 3.0 s)
        temp_info = self.temporal.update(z_masked)
        overall_traj: TrajectoryState = temp_info["overall_trajectory"]
        slopes: np.ndarray = temp_info["slopes"]

        # 3. Build dicts for plausibility & availability
        raw_dict = {name: self._get_raw(raw_arr, name) for name in self.feature_names}
        z_dict = {name: float(z_masked[i]) if i < len(z_masked) else np.nan for i, name in enumerate(self.feature_names)}

        a_sources = compute_modality_availability(raw_dict)
        p_conflict, conflict_reasons = evaluate_cross_modal_plausibility(raw_dict, z_dict)

        # 4. Etiology scoring (0=NOMINAL, 1=SYNCOPE, 2=SEIZURE, 3=COGNITIVE_AUTONOMIC, 4=DISTRACTOR)
        z_pitch = abs(self._get_z(z_clean, "head_pitch"))
        z_roll = abs(self._get_z(z_clean, "head_roll"))
        z_hvel = abs(self._get_z(z_clean, "head_velocity"))
        z_wvel = abs(self._get_z(z_clean, "wrist_velocity"))
        z_eye = abs(self._get_z(z_clean, "eye_closure"))
        z_perclos = abs(self._get_z(z_clean, "perclos"))
        z_gaze = abs(self._get_z(z_clean, "gaze_stability"))
        z_yawn = abs(self._get_z(z_clean, "yawn_probability"))
        z_lumbar = abs(self._get_z(z_clean, "lumbar_contact"))
        z_cop = abs(self._get_z(z_clean, "cop_y"))
        z_hr = abs(self._get_z(z_clean, "heart_rate"))
        z_ibi = abs(self._get_z(z_clean, "ibi_variability"))
        z_torque = abs(self._get_z(z_clean, "steering_torque"))

        # Syncope evidence: slump/head pitch + lumbar/CoP drop + HR deviation
        score_syncope = (
            0.35 * min(z_pitch / 3.5, 1.5)
            + 0.30 * min(max(z_lumbar, z_cop) / 3.0, 1.5)
            + 0.25 * min(z_hr / 2.5, 1.5)
            + 0.10 * min(z_gaze / 3.0, 1.5)
        )

        # Seizure evidence: high-frequency head_roll / head_velocity / wrist_velocity + torque spikes
        score_seizure = (
            0.35 * min(max(z_roll, z_hvel) / 3.0, 1.5)
            + 0.35 * min(z_wvel / 3.0, 1.5)
            + 0.20 * min(z_torque / 3.0, 1.5)
            + 0.10 * min(z_pitch / 3.5, 1.5)
        )

        # Cognitive-autonomic evidence: gaze instability + IBI variability + PERCLOS + steering drift
        score_cog = (
            0.30 * min(z_gaze / 3.0, 1.5)
            + 0.25 * min(z_ibi / 2.5, 1.5)
            + 0.25 * min(z_torque / 2.5, 1.5)
            + 0.20 * min(z_perclos / 3.0, 1.5)
        )

        # Distractor evidence: yawn / eye_closure / localized head look without autonomic/lumbar collapse
        distractor_raw = 0.45 * min(z_yawn / 2.5, 1.5) + 0.35 * min(max(z_eye, z_perclos) / 2.5, 1.5) + 0.20 * min(z_pitch / 3.0, 1.0)
        autonomic_quiet = 1.0 if (z_hr < 1.5 and z_lumbar < 1.5 and z_wvel < 1.5) else 0.3
        score_distractor = distractor_raw * autonomic_quiet

        # Nominal evidence: low overall z-deviations
        max_elev = max(z_pitch, z_roll, z_hvel, z_wvel, z_gaze, z_hr, z_lumbar, z_ibi, z_yawn, z_perclos)
        score_nominal = max(0.0, 1.5 - 0.5 * max_elev)

        raw_scores = np.array([
            score_nominal,
            score_syncope,
            score_seizure,
            score_cog,
            score_distractor,
        ], dtype=np.float64)

        # Softmax with temperature
        scaled = raw_scores * 3.0
        exp_s = np.exp(scaled - np.max(scaled))
        probs = exp_s / np.sum(exp_s)
        etiology_probs = {i: float(probs[i]) for i in range(5)}

        predicted_class = int(np.argmax(probs))
        predicted_label = SCENARIO_CLASSES[predicted_class]

        # Multimodal fusion confidence C_{fusion,t}:
        # Reflects evidence strength for acute/prodromal pathology when pathological,
        # or nominal confidence when nominal/distractor.
        if predicted_class in (1, 2, 3):
            traj_boost = {
                TrajectoryState.NORMAL: 0.0,
                TrajectoryState.TRANSIENT: 0.05,
                TrajectoryState.WORSENING: 0.15,
                TrajectoryState.PERSISTENT: 0.22,
            }[overall_traj]
            base_conf = min(0.95, float(raw_scores[predicted_class]) * 0.72 + traj_boost)
            c_fusion = float(np.clip(base_conf, 0.0, 1.0))
        else:
            # Nominal or Distractor keeps C_fusion below Level 2 threshold (0.60)
            c_fusion = float(np.clip(0.15 + 0.15 * min(max_elev / 3.0, 1.0), 0.0, 0.55))

        uncertainty = compute_uncertainty(
            c_fusion=c_fusion,
            a_sources=a_sources,
            p_conflict=p_conflict,
            wf=self.wf,
            wa=self.wa,
        )

        return FusionOutput(
            z_vector=z_clean,
            severity_bands=severity_bands,
            trajectory_state=overall_traj,
            etiology_probs=etiology_probs,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            c_fusion=c_fusion,
            a_sources=a_sources,
            p_conflict=p_conflict,
            conflict_reasons=conflict_reasons,
            uncertainty=uncertainty,
        )
