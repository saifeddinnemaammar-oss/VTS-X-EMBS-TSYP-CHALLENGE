"""
Deterministic Causal Window Feature Extractor for Lightweight ML Models.

Converts a 3.0 s causal window (W = 90 frames at 30 Hz) of calibrated
directional deviations z_{i,s,t} into a compact, interpretable 101-dim
feature vector for low-latency CPU inference (< 2 ms on Raspberry Pi 4):
  - Instantaneous standardized deviations z_{i,s,t} (16 core channels)
  - Rolling 3.0 s statistics per channel: mean, 90th-pct |z|, std,
    linear slope dz/dt, fraction of frames with |z| >= 2.0 (80 features)
  - Signal availability A_{sources,t} (1 feature)
  - Pairwise cross-modal interaction terms (4 features)
"""
from __future__ import annotations
from collections import deque
import numpy as np

from ..datasets.schema import CANONICAL_FEATURES
from .engine import compute_modality_availability

FEAT_IDX: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_FEATURES)}

CORE_CHANNELS: list[str] = [
    "head_pitch",
    "head_roll",
    "head_velocity",
    "wrist_velocity",
    "eye_closure",
    "perclos",
    "gaze_stability",
    "yawn_probability",
    "cop_y",
    "lumbar_contact",
    "quadrant_entropy",
    "heart_rate",
    "respiratory_rate",
    "ibi_variability",
    "steering_torque",
    "steering_torque_rate",
]
CORE_INDICES: list[int] = [FEAT_IDX[c] for c in CORE_CHANNELS]


def get_window_feature_names() -> list[str]:
    names: list[str] = []
    for ch in CORE_CHANNELS:
        names.append(f"inst_{ch}")
    for ch in CORE_CHANNELS:
        names.extend([
            f"w_mean_{ch}",
            f"w_p90abs_{ch}",
            f"w_std_{ch}",
            f"w_slope_{ch}",
            f"w_frac_elev_{ch}",
        ])
    names.append("a_sources")
    names.extend([
        "xmodal_syncope_pitch_lumbar",
        "xmodal_seizure_wrist_torque_std",
        "xmodal_seizure_entropy_torque_rate",
        "xmodal_cog_gaze_ibi",
    ])
    return names


WINDOW_FEATURE_NAMES: list[str] = get_window_feature_names()
N_WINDOW_FEATURES: int = len(WINDOW_FEATURE_NAMES)


def extract_window_features_from_matrix(
    z_window: np.ndarray,
    raw_current: np.ndarray | None = None,
    fps: float = 30.0,
) -> np.ndarray:
    """
    Extract 101-dim feature vector from a causal z-score matrix of shape (L, 19),
    where L <= 90 and the last row is the current frame t.
    """
    mat = np.asarray(z_window, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[np.newaxis, :]
    L = mat.shape[0]
    core = np.nan_to_num(mat[:, CORE_INDICES], nan=0.0)  # (L, 16)
    cur = core[-1]  # (16,)

    # Rolling statistics (vectorized across all 16 core channels)
    w_mean = np.mean(core, axis=0)
    abs_core = np.abs(core)
    w_p90 = np.percentile(abs_core, 90, axis=0)
    w_std = np.std(core, axis=0)
    w_frac_elev = np.mean(abs_core >= 2.0, axis=0)

    if L >= 2:
        t = np.arange(L, dtype=np.float64) / fps
        t_c = t - t.mean()
        denom = float(np.dot(t_c, t_c))
        if denom > 1e-12:
            w_slope = (t_c @ (core - w_mean)) / denom
        else:
            w_slope = np.zeros(len(CORE_INDICES), dtype=np.float64)
    else:
        w_slope = np.zeros(len(CORE_INDICES), dtype=np.float64)

    stats = np.column_stack([w_mean, w_p90, w_std, w_slope, w_frac_elev]).ravel()

    # Signal availability A_{sources,t}
    if raw_current is not None:
        raw_dict = {name: float(raw_current[i]) for i, name in enumerate(CANONICAL_FEATURES)}
        a_sources = compute_modality_availability(raw_dict)
    else:
        avail_idx = FEAT_IDX["source_availability"]
        val = float(mat[-1, avail_idx])
        a_sources = float(np.clip(val, 0.0, 1.0)) if np.isfinite(val) else 1.0

    # Pairwise cross-modal interaction terms
    c_map = {ch: i for i, ch in enumerate(CORE_CHANNELS)}
    z_pitch = cur[c_map["head_pitch"]]
    z_lumbar = cur[c_map["lumbar_contact"]]
    syncope_term = max(0.0, z_pitch) * max(0.0, -z_lumbar)

    seizure_wrist_torque_std = w_std[c_map["wrist_velocity"]] * w_std[c_map["steering_torque"]]
    seizure_entropy_rate = abs(cur[c_map["quadrant_entropy"]]) * abs(cur[c_map["steering_torque_rate"]])
    cog_gaze_ibi = abs(cur[c_map["gaze_stability"]]) * abs(cur[c_map["ibi_variability"]])

    xmodal = np.array([
        syncope_term,
        seizure_wrist_torque_std,
        seizure_entropy_rate,
        cog_gaze_ibi,
    ], dtype=np.float64)

    return np.concatenate([cur, stats, [a_sources], xmodal]).astype(np.float64)


class CausalWindowFeatureExtractor:
    """Streaming 3.0 s (W = 90 frames @ 30 Hz) causal feature extractor."""

    def __init__(self, window_seconds: float = 3.0, fps: float = 30.0):
        self.fps = float(fps)
        self.window_frames = max(3, int(round(window_seconds * fps)))
        self._z_buf: deque[np.ndarray] = deque(maxlen=self.window_frames)

    def reset(self) -> None:
        self._z_buf.clear()

    def update(self, z_frame: np.ndarray, raw_frame: np.ndarray | None = None) -> np.ndarray:
        self._z_buf.append(np.asarray(z_frame, dtype=np.float64).copy())
        mat = np.vstack(list(self._z_buf))
        return extract_window_features_from_matrix(mat, raw_current=raw_frame, fps=self.fps)
